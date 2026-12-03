"""Apply the host OpenCV cubic interpolant to detector planes on CUDA."""

import numpy as np


def bind_cubic_warp(matrix, shape):
	"""Prepare separable weights once for all angles in a padded detector window."""
	import cv2
	import cupy as cp

	height, width = shape.Y, shape.X
	inverse = cv2.invertAffineTransform(matrix)
	# Separable cubic interpolation reads at most four distinct detector
	# samples per axis. OpenCV itself binds the weight for each residue
	# modulo four, including any contributions merged by border replication.
	# This also honors the host's compiled HAL interpolation precision.
	weights = cp.empty((8, height, width), np.float32)
	for axis in (0, 1):
		coordinate = np.arange(width)[None, :] if axis == 0 else np.arange(height)[:, None]
		for residue in range(4):
			source = np.broadcast_to(coordinate % 4 == residue, (height, width)).astype(np.float32)
			weights[4 * axis + residue].set(cv2.warpAffine(source, matrix, (width, height),
				flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
	warp = cp.ElementwiseKernel(
		"raw float32 pixels, raw float32 weights, float64 xx, float64 xy, float64 xoff, float64 yx, float64 yy, float64 yoff, int32 h, int32 w",
		"float32 value",
		"""
		int row=i/w, col=i%w;
		int x0=(int)floor(xx*col+xy*row+xoff)-1, y0=(int)floor(yx*col+yy*row+yoff)-1;
		float sum=0;
		int last_y=-1;
		for (int j=0; j<4; ++j) {
			int rr=min(h-1,max(0,y0+j));
			if (rr==last_y) continue;
			last_y=rr;
			float sy=weights[((rr&3)+4)*h*w+i], row_sum=0;
			int last_x=-1;
			for (int k=0; k<4; ++k) {
				int cc=min(w-1,max(0,x0+k));
				if (cc==last_x) continue;
				last_x=cc;
				row_sum+=pixels[rr*w+cc]*weights[(cc&3)*h*w+i];
			}
			sum+=sy*row_sum;
		}
		value=sum;
		""", "lftomo_detector_native_cubic",
	)
	def apply(image):
		return warp(image, weights, *inverse.ravel(), height, width, size=height * width).reshape(height, width)
	return apply
