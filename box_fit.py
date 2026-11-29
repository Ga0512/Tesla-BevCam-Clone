"""Ajusta cuboides 3D às detecções 2D e ao depth observado."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from pointcloud import CameraIntrinsics


@dataclass(frozen=True)
class BoxFit:
    center: np.ndarray
    half_sizes: np.ndarray
    yaw: float
    projected_xyxy: np.ndarray
    iou: float
    coverage: float
    near_depth_m: float


def project_box(center: np.ndarray, half_sizes: np.ndarray, yaw: float,
                intr: CameraIntrinsics) -> np.ndarray:
    sx, sy, sz = np.meshgrid((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0),
                             indexing="ij")
    local = np.column_stack((sx.ravel(), sy.ravel(), sz.ravel())) * half_sizes
    cs, sn = np.cos(yaw), np.sin(yaw)
    xyz = np.column_stack((
        center[0] + local[:, 0] * cs - local[:, 1] * sn,
        center[1] + local[:, 0] * sn + local[:, 1] * cs,
        center[2] + local[:, 2],
    ))
    forward = np.maximum(xyz[:, 1], 0.5)
    u = intr.cx + intr.fx * xyz[:, 0] / forward
    v = intr.cy + intr.fy * (intr.height_m - xyz[:, 2]) / forward
    return np.array([u.min(), v.min(), u.max(), v.max()], np.float64)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(overlap / max(area_a + area_b - overlap, 1e-6))


def _observed_points(box: np.ndarray, depth: np.ndarray,
                     intr: CameraIntrinsics) -> tuple[np.ndarray, float]:
    h, w = depth.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    xa = max(0, int(x1 + bw * 0.16))
    xb = min(w, int(x2 - bw * 0.16))
    ya = max(0, int(y1 + bh * 0.20))
    yb = min(h, int(y2 - bh * 0.12))
    if xa >= xb or ya >= yb:
        return np.empty((0, 3), np.float32), np.nan
    patch = depth[ya:yb, xa:xb]
    valid = np.isfinite(patch) & (patch > 1.0) & (patch < 78.0)
    if np.count_nonzero(valid) < 30:
        return np.empty((0, 3), np.float32), np.nan
    yy, xx = np.nonzero(valid)
    d = patch[yy, xx]
    near = float(np.percentile(d, 25))
    keep = (d >= near * 0.82) & (d <= near * 1.22)
    yy, xx, d = yy[keep] + ya, xx[keep] + xa, d[keep]
    if len(d) > 128:
        chosen = np.linspace(0, len(d) - 1, 128, dtype=np.int32)
        yy, xx, d = yy[chosen], xx[chosen], d[chosen]
    points = np.column_stack(((xx - intr.cx) * d / intr.fx,
                              d,
                              intr.height_m - (yy - intr.cy) * d / intr.fy))
    return points.astype(np.float32), near


def _coverage(points: np.ndarray, center: np.ndarray,
              half_sizes: np.ndarray, yaw: float) -> float:
    delta = points - center
    cs, sn = np.cos(yaw), np.sin(yaw)
    local_x = delta[:, 0] * cs + delta[:, 1] * sn
    local_y = -delta[:, 0] * sn + delta[:, 1] * cs
    inside = ((np.abs(local_x) <= half_sizes[0] + 0.35)
              & (np.abs(local_y) <= half_sizes[1] + 0.50)
              & (np.abs(delta[:, 2]) <= half_sizes[2] + 0.35))
    return float(np.mean(inside)) if len(points) else 0.0


def fit_box(box_xyxy: np.ndarray, depth: np.ndarray, intr: CameraIntrinsics,
            dimensions: tuple[float, float, float],
            source_size: tuple[int, int]) -> BoxFit | None:
    source_w, source_h = source_size
    h, w = depth.shape
    scale = np.array([w / source_w, h / source_h,
                      w / source_w, h / source_h], np.float64)
    target = np.asarray(box_xyxy, np.float64) * scale
    bw, bh = target[2] - target[0], target[3] - target[1]
    if bw < 8 or bh < 8:
        return None
    points, near = _observed_points(target, depth, intr)
    if len(points) < 24 or not np.isfinite(near):
        return None
    width, height, length = dimensions
    half = np.array([width / 2, length / 2, height / 2], np.float64)
    image_center = (target[0] + target[2]) / 2
    best: BoxFit | None = None
    best_score = -np.inf
    for yaw_seed in np.deg2rad((-60, -30, 0, 30, 60)):
        axial = abs(np.sin(yaw_seed)) * half[0] + abs(np.cos(yaw_seed)) * half[1]
        forward = np.clip(near + axial, 2.01 + half[1], 77.0)
        lateral = np.clip((image_center - intr.cx) * forward / intr.fx,
                          -34.9, 34.9)
        start = np.array([lateral, forward,
                          float(np.clip(np.median(points[:, 2]), -1.99, 4.99)),
                          yaw_seed], np.float64)

        def residual(params: np.ndarray) -> np.ndarray:
            center, yaw = params[:3], params[3]
            projected = project_box(center, half, yaw, intr)
            front = center[1] - abs(np.sin(yaw)) * half[0] - abs(np.cos(yaw)) * half[1]
            image_error = (projected - target) / np.array([bw, bh, bw, bh])
            delta = points - center
            cs, sn = np.cos(yaw), np.sin(yaw)
            lx = delta[:, 0] * cs + delta[:, 1] * sn
            ly = -delta[:, 0] * sn + delta[:, 1] * cs
            excess = np.column_stack((
                np.maximum(0, np.abs(lx) - half[0] - 0.25),
                np.maximum(0, np.abs(ly) - half[1] - 0.35),
                np.maximum(0, np.abs(delta[:, 2]) - half[2] - 0.25),
            ))
            return np.r_[2.0 * image_error,
                         (front - near) / max(1.0, 0.2 * near),
                         0.25 * excess.ravel(),
                         0.15 * (center[2] - np.median(points[:, 2]))]

        solved = least_squares(residual, start,
                               bounds=([-35, 2.0 + half[1], -2.0, -1.57],
                                       [35, 78.0, 5.0, 1.57]),
                               max_nfev=35)
        center, yaw = solved.x[:3], float(solved.x[3])
        projected = project_box(center, half, yaw, intr)
        iou = box_iou(projected, target)
        coverage = _coverage(points, center, half, yaw)
        front = center[1] - abs(np.sin(yaw)) * half[0] - abs(np.cos(yaw)) * half[1]
        depth_error = abs(front - near) / max(near, 1)
        score = iou + 0.3 * coverage - 0.25 * depth_error - 0.015 * abs(yaw)
        if score > best_score:
            best_score = score
            best = BoxFit(center.astype(np.float32), half.astype(np.float32),
                          yaw, projected.astype(np.float32), iou, coverage, near)
    if best is None or best.iou < 0.45 or best.coverage < 0.45:
        return None
    return best
