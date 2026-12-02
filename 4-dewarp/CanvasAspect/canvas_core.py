"""Core geometry and model adapters for the pre-dewarping canvas."""
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.interpolate import BSpline

from camera_intrinsics import normalized_for_crop, backproject_depth

ROOT = Path(__file__).resolve().parent


def load_uvdoc(model_source, weight):
    spec = importlib.util.spec_from_file_location('canvas_uvdoc', str(model_source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.UVDocnet(num_filter=32, kernel_size=5)
    checkpoint = torch.load(weight, map_location='cpu', weights_only=True)
    net.load_state_dict(checkpoint['model_state'])
    return net.eval()


@torch.inference_mode()
def predict_uv(net, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(cv2.resize(rgb, (488, 712)).transpose(2, 0, 1).copy()).float()/255
    grid2, _ = net(x[None])
    return grid2[0].permute(1, 2, 0).numpy()


def sample_field(field, uv):
    h, w = field.shape[:2]
    return cv2.remap(field, (uv[..., 0]*(w-1)).astype(np.float32),
                     (uv[..., 1]*(h-1)).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def arc_ratio(grid):
    widths = np.linalg.norm(np.diff(grid, axis=1), axis=-1).sum(1)
    heights = np.linalg.norm(np.diff(grid, axis=0), axis=-1).sum(0)
    return dict(ratio=float(np.median(widths)/max(np.median(heights), 1e-9)),
                row_cv=float(np.std(widths)/max(np.mean(widths), 1e-9)),
                column_cv=float(np.std(heights)/max(np.mean(heights), 1e-9)))


@lru_cache(None)
def basis(n, k):
    knots = np.r_[np.zeros(4), np.linspace(0, 1, k-2)[1:-1], np.ones(4)]
    b = BSpline(knots, np.eye(k), 3)(np.linspace(0, 1, n))
    return np.einsum('ia,jb->ijab', b, b).reshape(n*n, k*k)


def fit_surface(points, k=7):
    n = points.shape[0]
    if points.shape != (n, n, 3): raise ValueError('expected NxNx3 points')
    y = points.reshape(-1, 3).astype(float)
    valid = np.isfinite(y).all(1)
    if valid.mean() < .95: raise ValueError('insufficient valid 3D points')
    center = np.median(y[valid], axis=0)
    scale = np.linalg.norm(np.ptp(y[valid], axis=0))
    if scale < 1e-8: raise ValueError('degenerate 3D shape')
    y = (y-center)/scale
    y[~valid] = 0
    A = basis(n, k)
    d = np.diff(np.eye(k), n=2, axis=0)
    penalty = np.vstack([np.kron(d, np.eye(k)), np.kron(np.eye(k), d)])
    weight = valid.astype(float)
    for _ in range(4):
        coef = np.linalg.solve(A.T@(weight[:, None]*A)+.01*penalty.T@penalty+1e-9*np.eye(k*k),
                               A.T@(weight[:, None]*y))
        error = np.linalg.norm(A@coef-y, axis=1)
        cutoff = max(2.5*np.median(error[valid]), 1e-5)
        weight = np.minimum(1, cutoff/np.maximum(error, 1e-10))*valid
    fitted = (basis(129, k)@coef*scale+center).reshape(129, 129, 3)
    stats = arc_ratio(fitted)
    stats['residual_rms_extent_fraction'] = float(np.sqrt(np.mean(error[valid]**2)))
    return stats


def load_moge(weight):
    sys.path[:0] = [str(ROOT/'vendor'/p) for p in ('MoGe', 'utils3d-moge', 'moge_dependencies')]
    from moge.model.v2 import MoGeModel
    checkpoint = torch.load(weight, map_location='cpu', weights_only=True)
    model = MoGeModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.eval()


@torch.inference_mode()
def moge_paths(model, crop, paths, intrinsics=None, roi_origin=(0, 0)):
    h, w = crop.shape[:2]
    scale = min(1, 768/max(h, w))
    small = cv2.resize(crop, (round(w*scale), round(h*scale)))
    x = torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float()/255
    k = None
    if intrinsics is not None:
        x0, y0 = roi_origin
        k = normalized_for_crop(intrinsics, (x0, y0, x0+w, y0+h), (small.shape[1], small.shape[0]))
        fov_x = float(np.degrees(2*np.arctan(.5/k[0, 0])))
    else:
        fov_x = None
    prediction = model.infer(x, num_tokens=1200, use_fp16=False, fov_x=fov_x, apply_mask=False)
    points = (backproject_depth(prediction['depth'].numpy(), k) if k is not None else
              prediction['points'].numpy().astype(np.float32))
    mask = prediction['mask'].numpy().astype(np.float32)
    sampled = sample_field(points, paths)
    valid = sample_field(mask, paths) > .99
    metadata = dict(valid_fraction=float(valid.mean()),
                    intrinsics_estimated=prediction['intrinsics'].tolist(),
                    intrinsics_source='provided' if k is not None else 'moge_estimated',
                    intrinsics_used_normalized=k.tolist() if k is not None else None,
                    inference_shape=list(small.shape[:2]), num_tokens=1200)
    return sampled, metadata


def homography(image, corners, ratio):
    quad = np.asarray(corners, np.float32)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad)) < 64:
        raise ValueError('invalid corner polygon')
    w, h = np.rint([1050*min(1, ratio), 1050*min(1, 1/ratio)]).astype(int)
    target = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    H = cv2.getPerspectiveTransform(quad, target)
    projected = cv2.perspectiveTransform(quad[None], H)[0]
    error = float(np.max(np.linalg.norm(projected-target, axis=1)))
    inv = np.linalg.inv(H)
    den = np.c_[target, np.ones(4)]@inv[2]
    if not np.isfinite(H).all() or error > .05 or den.min() <= 0 <= den.max():
        raise ValueError('unsafe homography')
    output = cv2.warpPerspective(image, H, (int(w), int(h)), borderValue=(230, 230, 230))
    valid = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8), H, (int(w), int(h)),
                                flags=cv2.INTER_NEAREST)
    metadata = dict(matrix_source_to_output=H.tolist(), output_size=[int(w), int(h)],
                    reprojection_error_px=error, outside_source_fraction=float(np.mean(valid == 0)))
    return output, metadata
