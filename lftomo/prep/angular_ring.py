"""Angular-median radial residual correction on a native CUDA reconstruction."""
import numpy as np


def _polar_coordinates(shape, params, xp):
    center = (np.asarray(shape)-1)/2
    radius = xp.arange(min(shape)//2, dtype=xp.float32)
    theta = xp.linspace(0, 2*xp.pi, params.angular_samples, endpoint=False, dtype=xp.float32)
    return xp.stack((center[0]+xp.sin(theta[:,None])*radius, center[1]+xp.cos(theta[:,None])*radius))


def _polar_estimate(coarse,params,coordinates,ndi):
    polar = ndi.map_coordinates(coarse,coordinates,order=1,mode='nearest')
    residual = polar-ndi.gaussian_filter1d(polar,params.radial_sigma,axis=1,mode='reflect')
    width = 2*int(params.angular_span_deg/360*params.angular_samples/2)+1
    estimate = _angular_median(residual,width,ndi)
    estimate = ndi.gaussian_filter1d(estimate,width/6,axis=0,mode='wrap')
    return ndi.gaussian_filter1d(estimate,1.,axis=1,mode='nearest')


# The kernels give the values of the CuPy steps they replace: the same float32 and float64 operations in the same
# order, with CuPy's own order-1 grid-wrap map_coordinates arithmetic for the field.
_SOURCE = r'''
// The factor x factor block mean, added in CuPy's order (x offset outer, y offset inner) from a shared tile of
// `tile` coarse columns.
extern "C" __global__ void lftomo_ring_bin(const float* __restrict__ plane, float* __restrict__ coarse,
        const int w, const int factor, const int tile, const float scale) {
    extern __shared__ float rows[];
    const int y = blockIdx.y, x0 = blockIdx.x * tile, n = min(tile, w - x0), span = n * factor;
    const long long pitch = (long long)w * factor;
    const float* source = plane + (long long)y * factor * pitch + (long long)x0 * factor;
    for (int i = threadIdx.x; i < factor * span; i += blockDim.x) {
        const int r = i / span, c = i - r * span;
        rows[r * tile * factor + c] = source[r * pitch + c];
    }
    __syncthreads();
    for (int x = threadIdx.x; x < n; x += blockDim.x) {
        const float* p = rows + x * factor;
        float s = p[0];
        for (int xo = 0; xo < factor; xo++)
            for (int yo = 0; yo < factor; yo++)
                if (xo || yo) s = __fadd_rn(s, p[yo * tile * factor + xo]);
        coarse[(long long)y * w + x0 + x] = __fmul_rn(s, scale);
    }
}

__device__ __forceinline__ int wrapped(int c, const int n) {
    if (c >= 0 && c < n) return c;
    c %= n; while (c < 0) c += n; return c;
}

// cupyx.scipy.ndimage.map_coordinates(estimate, (c_0, c_1), order=1, mode='grid-wrap') at one point, as its kernel
// computes it (float64 coordinates and weights, the cell from the coordinate rounded to float32).
__device__ __forceinline__ float sample(const float* __restrict__ estimate, const int angles, const int radii,
        const double c_0, const double c_1) {
    const int cf_0 = (int)floor((float)c_0), cc_0 = cf_0 + 1, n_0 = (c_0 == cf_0) ? 1 : 2;
    const int cf_1 = (int)floor((float)c_1), cc_1 = cf_1 + 1, n_1 = (c_1 == cf_1) ? 1 : 2;
    const int cfb_0 = wrapped(cf_0, angles), ccb_0 = wrapped(cc_0, angles);
    const int cfb_1 = wrapped(cf_1, radii), ccb_1 = wrapped(cc_1, radii);
    float out = 0.0f;
    for (int s_0 = 0; s_0 < n_0; s_0++) {
        const double w_0 = s_0 == 0 ? (double)cc_0 - c_0 : c_0 - (double)cf_0;
        const int ic_0 = (s_0 == 0 ? cfb_0 : ccb_0) * radii;
        for (int s_1 = 0; s_1 < n_1; s_1++) {
            const double w_1 = s_1 == 0 ? (double)cc_1 - c_1 : c_1 - (double)cf_1;
            const float val = estimate[ic_0 + (s_1 == 0 ? cfb_1 : ccb_1)];
            out += val * (float)(w_0 * w_1);
        }
    }
    return out;
}

// Each pixel's angle in samples before wrapping, atan2(dy, dx) * samples / (2 pi) as CuPy computes it in float64,
// for rows y <= h-1-y: row h-1-y has the exact negative, as its row offset is the exact negative and atan2 is odd.
extern "C" __global__ void lftomo_ring_angles(double* __restrict__ angles, const int h, const int w, const double c0,
        const double c1, const double samples) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= w || y > h - 1 - y) return;
    angles[(long long)y * w + x] = __ddiv_rn(__dmul_rn(atan2((double)y - c0, (double)x - c1), samples),
        2 * 3.141592653589793);
}

__device__ __forceinline__ float taper_at(const float rr, const float stop, const float span, const float pi) {
    float t = __fdiv_rn(__fsub_rn(stop, rr), span);
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    return __fsub_rn(.5f, __fmul_rn(.5f, cosf(__fmul_rn(pi, t))));
}

// The tapered field at each coarse pixel, stored, or at binning 1 subtracted from the plane, with CuPy's float64
// radius and the angles above. The angle in samples is d - floor(d / samples) * samples, which for
// |d| <= samples / 2 is d + samples below zero.
extern "C" __global__ void lftomo_ring_field(const float* __restrict__ estimate, const double* __restrict__ angles,
        const int samples_i, const int radii, float* __restrict__ out, const int h, const int w, const double c0,
        const double c1, const float last, const float stop, const float span, const float pi, const int subtract) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, ym = h - 1 - y;
    if (x >= w || y > ym) return;
    const double dy = (double)y - c0, dx = (double)x - c1, samples = (double)samples_i;
    const float rr = (float)__dsqrt_rn(__dadd_rn(__dmul_rn(dy, dy), __dmul_rn(dx, dx)));
    const double d = angles[(long long)y * w + x], c_1 = (double)fminf(rr, last);
    const float t = taper_at(rr, stop, span, pi);
    for (int k = 0; k < (ym == y ? 1 : 2); k++) {
        const double e = k ? -d : d, c_0 = e < 0. ? __dsub_rn(e, -samples) : e;
        const float field = __fmul_rn(sample(estimate, samples_i, radii, c_0, c_1), t);
        const long long o = (long long)(k ? ym : y) * w + x;
        out[o] = subtract ? __fsub_rn(out[o], field) : field;
    }
}

// The same field with every coordinate and weight in float32: radius and angle from the float32 offsets, the
// bilinear weights from the float32 coordinates, no angles held.
extern "C" __global__ void lftomo_ring_field_float32(const float* __restrict__ estimate, const int samples,
        const int radii, float* __restrict__ out, const int w, const float c0, const float c1, const float last,
        const float stop, const float span, const float pi, const int subtract) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= w) return;
    const float dy = (float)y - c0, dx = (float)x - c1, rr = sqrtf(dy * dy + dx * dx);
    float a = atan2f(dy, dx) * ((float)samples / (2.f * pi));
    if (a < 0.f) a += (float)samples;
    const float r = fminf(rr, last);
    const int a0 = (int)floorf(a), r0 = (int)floorf(r);
    const float u = a - (float)a0, v = r - (float)r0;
    const int ia0 = wrapped(a0, samples) * radii, ia1 = wrapped(a0 + 1, samples) * radii;
    const int ir0 = wrapped(r0, radii), ir1 = wrapped(r0 + 1, radii);
    const float value = (1.f - u) * ((1.f - v) * estimate[ia0 + ir0] + v * estimate[ia0 + ir1])
        + u * ((1.f - v) * estimate[ia1 + ir0] + v * estimate[ia1 + ir1]);
    const float field = value * taper_at(rr, stop, span, pi);
    const long long o = (long long)y * w + x;
    out[o] = subtract ? out[o] - field : field;
}

// Each column's median of its k wrapped neighbours along the angles: the column sorted once in shared memory, then
// a bit mask of the window's ranks slid along it, the median its (k / 2)th set bit. One block a column.
#define SORTED 1024
#define SWEEPERS 64
extern "C" __global__ void lftomo_ring_angular_median(const float* __restrict__ in, float* __restrict__ out,
        const int angles, const int columns, const int k) {
    __shared__ float key[SORTED];
    __shared__ short row[SORTED];
    __shared__ short rank[SORTED];
    __shared__ unsigned int mask[SWEEPERS][SORTED / 32];
    const int c = blockIdx.x;
    for (int a = threadIdx.x; a < SORTED; a += blockDim.x) {
        key[a] = a < angles ? in[(long long)a * columns + c] : __int_as_float(0x7f800000);
        row[a] = (short)a;
    }
    __syncthreads();
    for (int size = 2; size <= SORTED; size <<= 1)
        for (int j = size >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < SORTED; i += blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const float ki = key[i], kl = key[l];
                    const bool greater = ki > kl || (ki == kl && row[i] > row[l]);
                    if (((i & size) == 0) == greater) {
                        key[i] = kl; key[l] = ki;
                        const short r = row[i]; row[i] = row[l]; row[l] = r;
                    }
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < angles; i += blockDim.x) rank[row[i]] = (short)i;
    __syncthreads();
    if (threadIdx.x >= SWEEPERS) return;
    const int per = (angles + SWEEPERS - 1) / SWEEPERS, a0 = threadIdx.x * per, a1 = min(angles, a0 + per);
    const int half = k / 2;
    if (a0 >= a1) return;
    unsigned int* m = mask[threadIdx.x];
    for (int i = 0; i < (angles + 31) / 32; i++) m[i] = 0u;
    for (int o = -half; o < k - half; o++) {
        const int r = rank[((a0 + o) % angles + angles) % angles];
        m[r >> 5] |= 1u << (r & 31);
    }
    for (int a = a0; a < a1; a++) {
        if (a > a0) {
            const int gone = rank[((a - half - 1) % angles + angles) % angles];
            const int come = rank[((a + k - half - 1) % angles + angles) % angles];
            m[gone >> 5] &= ~(1u << (gone & 31));
            m[come >> 5] |= 1u << (come & 31);
        }
        int need = half, i = 0;
        for (;; i++) { const int p = __popc(m[i]); if (need < p) break; need -= p; }
        unsigned int bits = m[i];
        for (int q = 0; q < need; q++) bits &= bits - 1;
        out[(long long)a * columns + c] = key[i * 32 + __ffs(bits) - 1];
    }
}
'''
_SORTED = 1024
_BIN_TILE_FLOATS = 12 * 1024  # 48 KiB of static shared memory
_kernels = {}


def _kernel(name):
    import cupy as cp

    if not _kernels:
        module = cp.RawModule(code=_SOURCE)
        for kernel in ('lftomo_ring_bin', 'lftomo_ring_angles', 'lftomo_ring_field', 'lftomo_ring_field_float32',
                'lftomo_ring_angular_median'):
            _kernels[kernel] = module.get_function(kernel)
        _kernels['subtract'] = cp.ElementwiseKernel(
            'raw float32 field, int32 h, int32 w, int32 binning, float32 value', 'float32 result',
            """
            float fy = fminf(fmaxf(((i / (w*binning))+.5f) / binning-.5f, 0.f), h-1.f);
            float fx = fminf(fmaxf(((i % (w*binning))+.5f) / binning-.5f, 0.f), w-1.f);
            int y=(int)fy, x=(int)fx, yn=min(y+1,h-1), xn=min(x+1,w-1);
            float u=fx-x, v=fy-y;
            float a=field[y*w+x]+u*(field[y*w+xn]-field[y*w+x]);
            float b=field[yn*w+x]+u*(field[yn*w+xn]-field[yn*w+x]);
            result=value-(a+v*(b-a));
            """, 'lftomo_subtract_linear_ring_field')
    return _kernels[name]


def _angular_median(residual, width, ndi):
    """median_filter(residual, size=(width, 1), mode='wrap'), by rank for up to 1024 angles."""
    import cupy as cp

    angles, columns = residual.shape
    if angles > _SORTED or width > angles or residual.dtype != cp.float32 or not residual.flags.c_contiguous:
        return ndi.median_filter(residual,size=(width,1),mode='wrap')
    out = cp.empty_like(residual)
    _kernel('lftomo_ring_angular_median')((columns,), (256,), (residual, out, np.int32(angles), np.int32(columns),
        np.int32(width)))
    return out


def _binned(plane, factor):
    import cupy as cp

    h, w = plane.shape[0]//factor, plane.shape[1]//factor
    tile = max(1, min(128, _BIN_TILE_FLOATS//(factor*factor)))
    coarse = cp.empty((h, w), cp.float32)
    _kernel('lftomo_ring_bin')(((w+tile-1)//tile, h), (256,), (plane, coarse, np.int32(w), np.int32(factor),
        np.int32(tile), np.float32(1/(factor*factor))), shared_mem=4*tile*factor*factor)
    return coarse


def _ring_angles(shape, params):
    """The float64 angles ``correct_angular_cuda`` samples for planes of ``shape`` at ``params``' binning: one per
    coarse pixel of the upper half rows, the lower half's being their negatives. A run keeps them on the device."""
    import cupy as cp

    h, w = shape[0]//params.binning, shape[1]//params.binning
    center = (np.asarray((h, w))-1)/2
    angles = cp.empty(((h+1)//2, w), cp.float64)
    _kernel('lftomo_ring_angles')(((w+255)//256, (h+1)//2), (256,), (angles, np.int32(h), np.int32(w),
        np.float64(center[0]), np.float64(center[1]), np.float64(params.angular_samples)))
    return angles


def correct_angular_cuda(plane, params, angles=None):
    """Subtract the angular-median field on a native CUDA reconstruction.

    At ``precision: float64`` the field samples the estimate with CuPy's float64 coordinates, from ``angles``
    (``_ring_angles`` for this plane shape and binning), built here when not given. At ``float32`` it needs none.
    """
    import cupy as cp
    from cupyx.scipy import ndimage as ndi

    factor = params.binning
    if plane.ndim != 2 or any(n % factor for n in plane.shape):
        raise ValueError('angular correction requires a 2D plane divisible by the estimator binning')
    if plane.dtype != cp.float32 or not plane.flags.c_contiguous:
        raise ValueError('angular correction requires a C-contiguous float32 plane')
    # At binning 1 the estimate reads the plane itself and the field is subtracted from it where it is made.
    coarse = plane if factor == 1 else _binned(plane, factor)
    estimate = _polar_estimate(coarse,params,_polar_coordinates(coarse.shape,params,cp),ndi)
    h, w = coarse.shape
    center = (np.asarray(coarse.shape)-1)/2
    last = np.float32(min(coarse.shape)//2-1)
    start, stop = params.edge_taper_start*last, params.edge_taper_stop*last
    taper = (last, np.float32(stop), np.float32(stop-start), np.float32(np.pi), np.int32(factor == 1))
    if params.precision == 'float32':
        _kernel('lftomo_ring_field_float32')(((w+255)//256, h), (256,), (estimate, np.int32(estimate.shape[0]),
            np.int32(estimate.shape[1]), coarse, np.int32(w), np.float32(center[0]), np.float32(center[1]), *taper))
    else:
        if angles is None:
            angles = _ring_angles(plane.shape, params)
        if angles.shape != ((h+1)//2, w) or angles.dtype != cp.float64:
            raise ValueError('angular correction angles do not match the plane and binning')
        _kernel('lftomo_ring_field')(((w+255)//256, (h+1)//2), (256,), (estimate, angles,
            np.int32(estimate.shape[0]), np.int32(estimate.shape[1]), coarse, np.int32(h), np.int32(w),
            np.float64(center[0]), np.float64(center[1]), *taper))
    if factor > 1:
        # OpenCV's half-pixel linear resize, subtracting straight into the original plane.
        _kernel('subtract')(coarse,*coarse.shape,factor,plane,plane)
    return plane
