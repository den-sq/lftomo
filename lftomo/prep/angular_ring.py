"""Angular-median radial residual correction on a native CUDA reconstruction."""
import numpy as np


def _polar_coordinates(shape, params, xp):
    center = (np.asarray(shape)-1)/2
    radius = xp.arange(min(shape)//2, dtype=xp.float32)
    theta = xp.linspace(0, 2*xp.pi, params.angular_samples, endpoint=False, dtype=xp.float32)
    return xp.stack((center[0]+xp.sin(theta[:,None])*radius, center[1]+xp.cos(theta[:,None])*radius))


def _cartesian_coordinates(shape, params, rows, xp):
    center = (np.asarray(shape)-1)/2
    yy = xp.arange(rows.start, rows.stop)[:,None]
    xx = xp.arange(shape[1])[None,:]
    rr = xp.sqrt((yy-center[0])**2 + (xx-center[1])**2).astype(xp.float32)
    tt = (xp.arctan2(yy-center[0],xx-center[1])*params.angular_samples/(2*xp.pi)) % params.angular_samples
    last = np.float32(min(shape)//2-1)
    start, stop = params.edge_taper_start*last, params.edge_taper_stop*last
    taper = xp.clip((stop-rr)/(stop-start),0,1)
    taper = (.5-.5*xp.cos(xp.pi*taper)).astype(xp.float32)
    return xp.stack((tt,xp.minimum(rr,last))), taper


def _polar_estimate(coarse,params,coordinates,ndi):
    polar = ndi.map_coordinates(coarse,coordinates,order=1,mode='nearest')
    residual = polar-ndi.gaussian_filter1d(polar,params.radial_sigma,axis=1,mode='reflect')
    width = 2*int(params.angular_span_deg/360*params.angular_samples/2)+1
    estimate = ndi.median_filter(residual,size=(width,1),mode='wrap')
    estimate = ndi.gaussian_filter1d(estimate,width/6,axis=0,mode='wrap')
    return ndi.gaussian_filter1d(estimate,1.,axis=1,mode='nearest')


def correct_angular_cuda(plane, params):
    """Subtract the angular-median field on a native CUDA reconstruction."""
    import cupy as cp
    from cupyx.scipy import ndimage as ndi

    factor = params.binning
    if plane.ndim != 2 or any(n % factor for n in plane.shape):
        raise ValueError('angular correction requires a 2D plane divisible by the estimator binning')
    coarse = plane[::factor,::factor].copy()
    for xoffset in range(factor):
        for yoffset in range(factor):
            if xoffset or yoffset:
                coarse += plane[yoffset::factor,xoffset::factor]
    coarse *= np.float32(1/(factor*factor))
    estimate = _polar_estimate(coarse,params,_polar_coordinates(coarse.shape,params,cp),ndi)
    for start in range(0,coarse.shape[0],128):
        rows = slice(start,min(start+128,coarse.shape[0]))
        coords,taper = _cartesian_coordinates(coarse.shape,params,rows,cp)
        coarse[rows] = ndi.map_coordinates(estimate,coords,order=1,mode='grid-wrap')*taper
    # OpenCV's half-pixel linear resize, subtracting straight into the original plane.
    subtract = cp.ElementwiseKernel(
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
    subtract(coarse,*coarse.shape,factor,plane,plane)
    return plane


