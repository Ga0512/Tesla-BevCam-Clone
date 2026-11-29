"""Preenchimento local e fusão temporal conservadora da dashcam."""

from __future__ import annotations

import cv2
import numpy as np

from pointcloud import CameraIntrinsics
from preprocess import sky_mask


def fill_small_depth_holes(depth: np.ndarray, max_depth_m: float = 78.0) -> np.ndarray:
    """Interpola apenas lacunas de um pixel com vizinhos de profundidade compatível."""
    result = depth.astype(np.float32, copy=True)
    valid = np.isfinite(result) & (result >= 0.5) & (result < max_depth_m)
    if result.shape[0] < 3 or result.shape[1] < 3:
        return result
    center = result[1:-1, 1:-1]
    neighbors = np.stack((result[:-2, 1:-1], result[2:, 1:-1],
                          result[1:-1, :-2], result[1:-1, 2:]), axis=0)
    valid_neighbors = (valid[:-2, 1:-1] & valid[2:, 1:-1]
                       & valid[1:-1, :-2] & valid[1:-1, 2:])
    mean = neighbors.mean(axis=0)
    spread = neighbors.max(axis=0) - neighbors.min(axis=0)
    fill = (~valid[1:-1, 1:-1] & valid_neighbors
            & (spread < np.maximum(0.6, mean * 0.06)))
    center[fill] = mean[fill]
    return result


def splat_scales(points: np.ndarray, intr: CameraIntrinsics,
                 pixel_stride: int, multiplier: float = 1.4) -> np.ndarray:
    """Escala Gaussiana pelo tamanho angular do pixel na distância medida."""
    footprint = points[:, 1] * pixel_stride / intr.fx
    radius = np.clip(footprint * multiplier, 0.05, 0.75).astype(np.float32)
    return np.column_stack((radius, radius, radius * 0.55)).astype(np.float32)


def edge_aware_splat_scales(points: np.ndarray, depth: np.ndarray,
                            intr: CameraIntrinsics, pixel_stride: int,
                            multiplier: float = 1.25) -> np.ndarray:
    """Reduz o tamanho dos splats nas descontinuidades de profundidade."""
    scales = splat_scales(points, intr, pixel_stride, multiplier)
    if not len(points):
        return scales
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > 0.5) & (depth < 78.0)
    edges = np.zeros((h, w), np.uint8)
    for a, b, va, vb, ea, eb in (
        (depth[:, 1:], depth[:, :-1], valid[:, 1:], valid[:, :-1],
         edges[:, 1:], edges[:, :-1]),
        (depth[1:, :], depth[:-1, :], valid[1:, :], valid[:-1, :],
         edges[1:, :], edges[:-1, :]),
    ):
        discontinuity = (va & vb &
                         (np.abs(a - b) > np.maximum(0.65, 0.10 * np.minimum(a, b))))
        boundary = (va & ~vb) | (vb & ~va)
        ea[discontinuity | boundary] = 1
        eb[discontinuity | boundary] = 1
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    forward = np.maximum(points[:, 1], 0.5)
    u = np.clip(np.rint(intr.fx * points[:, 0] / forward + intr.cx).astype(int), 0, w - 1)
    v = np.clip(np.rint(intr.fy * (intr.height_m - points[:, 2]) / forward
                       + intr.cy).astype(int), 0, h - 1)
    scales[edges[v, u] != 0] *= 0.75
    scales[:, :2] = np.minimum(scales[:, :2], 0.60)
    scales[:, 2] = np.minimum(scales[:, 2], 0.32)
    return scales


def select_history_points(
    history: list[tuple[np.ndarray, np.ndarray]], depth: np.ndarray,
    intr: CameraIntrinsics, fill_region: np.ndarray,
    object_region: np.ndarray, max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Seleciona superfícies antigas visíveis nas falhas ou atrás de objetos atuais."""
    h, w = depth.shape
    candidate_points, candidate_colors, candidate_pixels = [], [], []
    current_valid = np.isfinite(depth) & (depth > 0.5) & (depth < 78.0)
    nearby_count = cv2.boxFilter(current_valid.astype(np.float32), -1, (7, 7),
                                 normalize=False)
    nearby_sum = cv2.boxFilter(np.where(current_valid, depth, 0).astype(np.float32),
                               -1, (7, 7), normalize=False)
    nearby_depth = nearby_sum / np.maximum(nearby_count, 1)
    for old, color in reversed(history):
        z = old[:, 2]
        valid = np.isfinite(old).all(axis=1) & (z > 0.5) & (z < 78.0)
        idx = np.flatnonzero(valid)
        if not len(idx):
            continue
        u = np.rint(intr.fx * old[idx, 0] / z[idx] + intr.cx).astype(np.int32)
        v = np.rint(intr.fy * old[idx, 1] / z[idx] + intr.cy).astype(np.int32)
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx, u, v = idx[inside], u[inside], v[inside]
        if not len(idx):
            continue
        observed = depth[v, u]
        missing = (fill_region[v, u] & ~current_valid[v, u]
                   & (nearby_count[v, u] >= 8)
                   & (np.abs(z[idx] - nearby_depth[v, u])
                      < np.maximum(0.8, 0.10 * nearby_depth[v, u])))
        behind_object = (object_region[v, u] & current_valid[v, u]
                         & (z[idx] > observed + np.maximum(0.6, 0.08 * observed)))
        keep = missing | behind_object
        if not np.any(keep):
            continue
        idx, u, v = idx[keep], u[keep], v[keep]
        candidate_points.append(old[idx])
        candidate_colors.append(color[idx])
        candidate_pixels.append(v * w + u)
    if not candidate_points:
        return (np.empty((0, 3), np.float32),
                np.empty((0, 3), np.uint8))

    old_points = np.concatenate(candidate_points)
    old_colors = np.concatenate(candidate_colors)
    pixels = np.concatenate(candidate_pixels)
    # Um ponto por pixel projetado: o mais próximo vence o z-buffer.
    order = np.lexsort((old_points[:, 2], pixels))
    _, first = np.unique(pixels[order], return_index=True)
    chosen = order[first]
    if len(chosen) > max_points:
        chosen = chosen[np.linspace(0, len(chosen) - 1, max_points, dtype=np.int32)]
    ego = np.column_stack((old_points[chosen, 0], old_points[chosen, 2],
                           intr.height_m - old_points[chosen, 1])).astype(np.float32)
    return ego, old_colors[chosen]


class TemporalFusion:
    """Reprojeta observações passadas usando movimento RGB-D estimado."""

    def __init__(self, max_history: int = 10, max_old_points: int = 20000,
                 hood_fraction: float = 0.92):
        self.max_history = max_history
        self.max_old_points = max_old_points
        self.prev_gray: np.ndarray | None = None
        self.prev_depth: np.ndarray | None = None
        self.prev_mask: np.ndarray | None = None
        self.history: list[tuple[np.ndarray, np.ndarray]] = []
        self.failed_motion = 0
        self.hood_fraction = hood_fraction

    def _static_mask(self, shape: tuple[int, int], boxes: list[list[float]],
                     source_size: tuple[int, int], intr: CameraIntrinsics) -> np.ndarray:
        h, w = shape
        source_w, source_h = source_size
        mask = np.full((h, w), 255, np.uint8)
        mask[:max(0, int(intr.cy - 0.25 * h)), :] = 0
        mask[int(h * self.hood_fraction):, :] = 0
        for x1, y1, x2, y2 in boxes:
            a = (max(0, int(x1 * w / source_w) - 3),
                 max(0, int(y1 * h / source_h) - 3))
            b = (min(w - 1, int(x2 * w / source_w) + 3),
                 min(h - 1, int(y2 * h / source_h) + 3))
            cv2.rectangle(mask, a, b, 0, -1)
        return mask

    def _motion(self, gray: np.ndarray, mask: np.ndarray,
                intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray] | None:
        if self.prev_gray is None or self.prev_depth is None or self.prev_mask is None:
            return None
        features = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=700,
                                            qualityLevel=0.008, minDistance=7,
                                            mask=self.prev_mask)
        if features is None or len(features) < 40:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, features,
                                                     None, winSize=(21, 21),
                                                     maxLevel=3)
        if moved is None or status is None:
            return None
        old = features.reshape(-1, 2)
        new = moved.reshape(-1, 2)
        h, w = gray.shape
        ix = np.rint(old[:, 0]).astype(int)
        iy = np.rint(old[:, 1]).astype(int)
        jx = np.rint(new[:, 0]).astype(int)
        jy = np.rint(new[:, 1]).astype(int)
        inside = ((status.ravel() != 0) & (ix >= 0) & (ix < w)
                  & (iy >= 0) & (iy < h) & (jx >= 0) & (jx < w)
                  & (jy >= 0) & (jy < h))
        indices = np.flatnonzero(inside)
        if len(indices) < 40:
            return None
        indices = indices[(mask[jy[indices], jx[indices]] > 0)]
        d = self.prev_depth[iy[indices], ix[indices]]
        indices = indices[np.isfinite(d) & (d > 0.5) & (d < 78.0)]
        if len(indices) < 40:
            return None
        d = self.prev_depth[iy[indices], ix[indices]].astype(np.float64)
        obj = np.column_stack(((old[indices, 0] - intr.cx) * d / intr.fx,
                               (old[indices, 1] - intr.cy) * d / intr.fy, d))
        pixels = new[indices].astype(np.float64)
        k = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy],
                      [0, 0, 1]], np.float64)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj, pixels, k, None, iterationsCount=100,
                reprojectionError=2.5, confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return None
        if not ok or inliers is None or len(inliers) < 25:
            return None
        if np.linalg.norm(tvec) > 3.0 or np.linalg.norm(rvec) > 0.18:
            return None
        rotation, _ = cv2.Rodrigues(rvec)
        return rotation, tvec.ravel()

    def update(self, frame_bgr: np.ndarray, depth: np.ndarray,
               boxes: list[list[float]], source_size: tuple[int, int],
               points: np.ndarray, colors: np.ndarray,
               intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        mask = self._static_mask(depth.shape, boxes, source_size, intr)
        motion = self._motion(gray, mask, intr)
        if self.prev_gray is not None and motion is None:
            self.failed_motion += 1
            if self.failed_motion == 1 and self.history:
                # Mantém a âncora anterior para tentar alinhar o próximo frame.
                return (np.empty((0, 3), np.float32),
                        np.empty((0, 3), np.uint8))
            self.history.clear()
            self.failed_motion = 0
        if motion is not None:
            self.failed_motion = 0
            rotation, translation = motion
            self.history = [((old @ rotation.T + translation).astype(np.float32), color)
                            for old, color in self.history]
        h, w = depth.shape
        object_region = mask == 0
        object_region[:max(0, int(intr.cy - 0.25 * h)), :] = False
        object_region[int(h * self.hood_fraction):, :] = False
        fill_region = ~sky_mask(frame_bgr)
        fill_region[:max(0, int(intr.cy - 0.25 * h)), :] = False
        fill_region[int(h * self.hood_fraction):, :] = False
        valid_depth = np.isfinite(depth) & (depth > 0.5) & (depth < 78.0)
        near_surface = cv2.dilate(valid_depth.astype(np.uint8),
                                  np.ones((7, 7), np.uint8)) > 0
        fill_region &= near_surface
        fused, old_colors = select_history_points(
            self.history, depth, intr, fill_region, object_region,
            self.max_old_points)
        sample = points[::8]
        sample_colors = colors[::8]
        z = sample[:, 1]
        u = np.clip(np.rint(intr.fx * sample[:, 0] / z + intr.cx).astype(int), 0, w - 1)
        v = np.clip(np.rint(intr.fy * (intr.height_m - sample[:, 2]) / z
                             + intr.cy).astype(int), 0, h - 1)
        keep = mask[v, u] > 0
        cv_points = np.column_stack((sample[keep, 0],
                                     intr.height_m - sample[keep, 2],
                                     sample[keep, 1])).astype(np.float32)
        self.history.append((cv_points, sample_colors[keep]))
        self.history = self.history[-self.max_history:]
        self.prev_gray, self.prev_depth, self.prev_mask = gray, depth.copy(), mask
        return fused, old_colors
