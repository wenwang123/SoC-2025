"""YOLO corners + UVDoc material paths + MoGe arc ratio -> frontal canvas.

Public API: restore_canvas(bgr, corners, uvdoc_model, moge_model,
                           camera_intrinsics=None).
Corners and optional OpenCV K are always expressed in the original image.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from camera_intrinsics import parse_intrinsics
from canvas_core import load_uvdoc, load_moge, moge_paths, fit_surface, arc_ratio, sample_field, predict_uv, homography


def restore_canvas(bgr, corners, uvdoc_model, moge_model, camera_intrinsics=None):
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('bgr must be a HxWx3 image')
    h, w = bgr.shape[:2]
    quad = np.asarray(corners, np.float32)
    if quad.shape != (4, 2) or not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        raise ValueError('corners must be convex [TL, TR, BR, BL] in original image pixels')
    if camera_intrinsics is not None:
        camera_intrinsics = parse_intrinsics(camera_intrinsics)
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    pad = .12 * (hi-lo)
    x0, y0 = np.maximum(0, np.floor(lo-pad)).astype(int)
    x1, y1 = np.minimum([w, h], np.ceil(hi+pad)).astype(int)
    if x1-x0 < 16 or y1-y0 < 16:
        raise ValueError('page ROI too small')
    crop = bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    grid = predict_uv(uvdoc_model, crop)
    field = (grid*.5+.5) * [cw-1, ch-1]
    uv_corners = np.ascontiguousarray(field[[0, 0, -1, -1], [0, -1, -1, 0]].astype(np.float32))
    aligned_to = np.ascontiguousarray((quad-[x0, y0]).astype(np.float32))
    align = cv2.getPerspectiveTransform(uv_corners, aligned_to)
    field = cv2.perspectiveTransform(field.reshape(1, -1, 2).astype(np.float32), align)[0].reshape(field.shape)
    t = np.linspace(.1, .9, 33, dtype=np.float32)
    paths = sample_field(field, np.stack(np.meshgrid(t, t), -1)) / [cw-1, ch-1]
    if not np.isfinite(paths).all():
        raise ValueError('UVDoc paths contain non-finite coordinates')
    points, camera_meta = moge_paths(moge_model, crop, paths, camera_intrinsics, (x0, y0))
    raw = arc_ratio(points)
    fitted = fit_surface(points)
    ratio = fitted['ratio']
    if not np.isfinite(ratio) or not .2 < ratio < 5:
        raise ValueError('estimated aspect ratio outside usable range')
    canvas, perspective = homography(bgr, quad, ratio)
    flags = []
    if camera_meta['valid_fraction'] < .99: flags.append('invalid_3d_points')
    if np.any((paths < 0) | (paths > 1)): flags.append('paths_outside_roi')
    if max(raw['row_cv'], raw['column_cv']) > .2: flags.append('inconsistent_arc_lengths')
    if abs(ratio/raw['ratio']-1) > .1: flags.append('smoothing_changes_ratio_over10pct')
    result = dict(status='review' if flags else 'candidate', flags=flags,
                  aspect_ratio=float(ratio), roi=[int(x0), int(y0), int(x1), int(y1)],
                  corners=quad.tolist(), raw_arc=raw, fitted_arc=fitted,
                  camera=camera_meta, perspective=perspective)
    return canvas, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--corners-json', type=Path, required=True,
                        help='JSON array [[TLx,TLy],[TRx,TRy],[BRx,BRy],[BLx,BLy]]')
    parser.add_argument('--intrinsics-json', type=Path,
                        help='optional OpenCV K or {fx,fy,cx,cy}, full-image pixels')
    parser.add_argument('--uvdoc-root', type=Path, default=Path(__file__).resolve().parent/'UVDoc',
                        help='UVDoc source with model.py; default is ./UVDoc')
    parser.add_argument('--uvdoc-weight', type=Path,
                        help='separately delivered UVDoc checkpoint; defaults to UVDoc/model/best_model.pkl')
    parser.add_argument('--moge-weight', type=Path,
                        help='separately delivered MoGe checkpoint; defaults to weights/moge-2-vits-normal.pt')
    parser.add_argument('--output', type=Path, required=True, help='output JPEG canvas')
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None: raise ValueError(f'cannot read {args.image}')
    torch.set_num_threads(4)
    uvdoc = load_uvdoc(args.uvdoc_root/'model.py',
                       args.uvdoc_weight or args.uvdoc_root/'model/best_model.pkl')
    moge = load_moge(args.moge_weight or Path(__file__).resolve().parent/'weights/moge-2-vits-normal.pt')
    corners = json.loads(args.corners_json.read_text())
    intrinsics = json.loads(args.intrinsics_json.read_text()) if args.intrinsics_json else None
    canvas, result = restore_canvas(image, corners, uvdoc, moge, intrinsics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas): raise OSError(args.output)
    args.output.with_suffix('.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({'aspect_ratio': result['aspect_ratio'], 'status': result['status'],
                      'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__': main()
