"""OpenCV pixel-coordinate camera intrinsics for a cropped/resized MoGe input."""
import numpy as np


def parse_intrinsics(value):
    """Accept a 3x3 K or {fx, fy, cx, cy}; coordinates refer to the full image."""
    if isinstance(value, dict):
        value = [[value['fx'], 0, value['cx']],
                 [0, value['fy'], value['cy']], [0, 0, 1]]
    k = np.asarray(value, dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError('camera intrinsics must be a finite 3x3 K or fx/fy/cx/cy')
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) > 1e-9 or abs(k[1, 0]) > 1e-9:
        raise ValueError('only positive focal lengths, zero skew and K[2]=[0,0,1] are supported')
    return k


def normalized_for_crop(value, roi, inference_size):
    """Return K for MoGe's [0,1] pixel-centre UV coordinates.

    roi=(x0,y0,x1,y1) in the original image; inference_size=(width,height).
    OpenCV's pixel centre (0,0) corresponds to MoGe UV=(.5/W,.5/H).
    """
    k = parse_intrinsics(value)
    x0, y0, x1, y1 = map(float, roi)
    width, height = map(int, inference_size)
    if x1 <= x0 or y1 <= y0 or width < 1 or height < 1:
        raise ValueError('invalid ROI or inference size')
    out = np.array([[k[0, 0] / (x1-x0), 0, (k[0, 2]+.5-x0)/(x1-x0)],
                    [0, k[1, 1] / (y1-y0), (k[1, 2]+.5-y0)/(y1-y0)],
                    [0, 0, 1]], dtype=np.float64)
    return out


def backproject_depth(depth, normalized_k):
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError('depth must be HxW')
    h, w = depth.shape
    yy, xx = np.mgrid[:h, :w]
    u, v = (xx+.5)/w, (yy+.5)/h
    k = parse_intrinsics(normalized_k)
    return np.stack(((u-k[0, 2])/k[0, 0]*depth,
                     (v-k[1, 2])/k[1, 1]*depth, depth), -1).astype(np.float32)
