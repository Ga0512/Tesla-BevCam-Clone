"""Superfície contínua da estrada visível na dashcam."""

from __future__ import annotations

import cv2
import numpy as np

from pointcloud import CameraIntrinsics


class RoadSurface:
    """Projeta a textura RGB sobre um piso 3D alinhado ao depth atual."""

    def __init__(self, hood_fraction: float = 0.92,
                 segment_drivable: bool = False) -> None:
        self.forward = np.linspace(8.5, 46.0, 39, dtype=np.float32)
        self.height: np.ndarray | None = None
        self.hood_fraction = hood_fraction
        self.segment_drivable = segment_drivable
        self.left: np.ndarray | None = None
        self.right: np.ndarray | None = None

    def update(self, frame_bgr: np.ndarray, depth: np.ndarray,
               intr: CameraIntrinsics, boxes: list[list[float]],
               original_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = depth.shape
        yy, xx = np.mgrid[0:h, 0:w]
        valid = np.isfinite(depth) & (depth > 4.0) & (depth < 55.0)
        valid &= yy > intr.cy + 5
        lateral = (xx - intr.cx) * depth / intr.fx
        height = intr.height_m - (yy - intr.cy) * depth / intr.fy
        valid &= (np.abs(lateral) < 3.0) & (height > -1.5) & (height < 1.5)
        mask = np.zeros((h, w), np.uint8)
        original_w, original_h = original_size
        for x1, y1, x2, y2 in boxes:
            pad = 3
            cv2.rectangle(mask,
                          (max(0, round(x1 * w / original_w) - pad),
                           max(0, round(y1 * h / original_h) - pad)),
                          (min(w - 1, round(x2 * w / original_w) + pad),
                           min(h - 1, round(y2 * h / original_h) + pad)), 255, -1)
        valid &= mask == 0
        forward_values = depth[valid]
        height_values = height[valid]
        sampled = np.full(len(self.forward), np.nan, np.float32)
        for i, distance in enumerate(self.forward):
            region = np.abs(forward_values - distance) < 1.2
            if np.count_nonzero(region) >= 25:
                sampled[i] = np.percentile(height_values[region], 35)
        known = np.flatnonzero(np.isfinite(sampled))
        if len(known):
            sampled = np.interp(np.arange(len(sampled)), known, sampled[known]).astype(np.float32)
            padded = np.pad(sampled, (2, 2), mode="edge")
            sampled = np.convolve(padded, [1, 2, 3, 2, 1], mode="valid").astype(np.float32) / 9
            sampled = np.clip(sampled, -1.3, 1.2)
            if self.height is None:
                self.height = sampled
            else:
                self.height = (0.65 * self.height + 0.35 * sampled).astype(np.float32)
        elif self.height is None:
            self.height = np.full(len(self.forward), -0.5, np.float32)

        if self.segment_drivable:
            ground = (np.isfinite(depth) & (depth > 3.0) & (depth < 50.0)
                      & (yy > intr.cy + 5) & (mask == 0)
                      & (yy < h * self.hood_fraction)
                      & (np.abs(lateral) < 6.2))
            ground &= np.abs(height - self.road_height(depth)) < 0.45
            ground_depth = depth[ground]
            ground_x = lateral[ground]
            left = np.full(len(self.forward), np.nan, np.float32)
            right = left.copy()
            for i, distance in enumerate(self.forward):
                region = np.abs(ground_depth - distance) < max(1.5, 0.09 * distance)
                if np.count_nonzero(region) < 30:
                    continue
                values = ground_x[region]
                lo, hi = np.percentile(values, [5, 95])
                if lo < -0.6 and hi > 0.6 and hi - lo > 2.8:
                    left[i], right[i] = max(-6.2, lo), min(6.2, hi)
            known = np.flatnonzero(np.isfinite(left))
            if len(known) >= 3:
                locations = np.arange(len(left))
                left = np.interp(locations, known, left[known]).astype(np.float32)
                right = np.interp(locations, known, right[known]).astype(np.float32)
                left = np.convolve(np.pad(left, (2, 2), mode="edge"),
                                   [1, 2, 3, 2, 1], mode="valid").astype(np.float32) / 9
                right = np.convolve(np.pad(right, (2, 2), mode="edge"),
                                    [1, 2, 3, 2, 1], mode="valid").astype(np.float32) / 9
                if self.left is None:
                    self.left, self.right = left, right
                else:
                    self.left = 0.65 * self.left + 0.35 * left
                    self.right = 0.65 * self.right + 0.35 * right
            elif self.left is None:
                self.left = np.full(len(self.forward), -3.5, np.float32)
                self.right = np.full(len(self.forward), 3.5, np.float32)

        columns = 25
        mesh_forward = np.concatenate((np.linspace(2.0, 8.5, 8, dtype=np.float32)[:-1],
                                       self.forward))
        mesh_height = np.interp(mesh_forward, self.forward, self.height).astype(np.float32)
        fractions = np.linspace(0.0, 1.0, columns, dtype=np.float32)
        if self.segment_drivable:
            left_edge = np.interp(mesh_forward, self.forward, self.left)
            right_edge = np.interp(mesh_forward, self.forward, self.right)
        else:
            half_width = np.minimum(6.2, mesh_forward * 0.59)
            left_edge, right_edge = -half_width, half_width
        x = (left_edge[:, None] * (1.0 - fractions[None, :])
             + right_edge[:, None] * fractions[None, :])
        y = np.broadcast_to(mesh_forward[:, None], x.shape)
        z = np.broadcast_to(mesh_height[:, None], x.shape)
        vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3).astype(np.float32)
        u = (intr.cx + intr.fx * x / y) / w
        v = (intr.cy + intr.fy * (intr.height_m - z) / y) / h
        texcoords = np.stack((np.clip(u, 0.002, 0.998),
                              np.clip(v, 0.002, self.hood_fraction - 0.01)),
                             axis=-1).reshape(-1, 2).astype(np.float32)
        indices = np.arange(len(mesh_forward) * columns, dtype=np.uint32).reshape(-1, columns)
        a = indices[:-1, :-1].ravel()
        b = indices[:-1, 1:].ravel()
        c = indices[1:, :-1].ravel()
        d = indices[1:, 1:].ravel()
        triangles = np.stack((np.stack((a, b, c), axis=1),
                              np.stack((b, d, c), axis=1)), axis=1).reshape(-1, 3)
        texture_mask = mask.copy()
        texture_mask[round(h * self.hood_fraction):, :] = 255
        texture_bgr = cv2.inpaint(frame_bgr, texture_mask, 3, cv2.INPAINT_TELEA)
        texture_rgb = cv2.cvtColor(texture_bgr, cv2.COLOR_BGR2RGB)
        return vertices, texcoords, triangles, texture_rgb

    def road_height(self, forward: np.ndarray) -> np.ndarray:
        if self.height is None:
            return np.full_like(forward, -0.5)
        return np.interp(forward, self.forward, self.height).astype(np.float32)

    def covers_road_points(self, points: np.ndarray) -> np.ndarray:
        """Remove da visualização os splats do piso coberto pela malha."""
        if not len(points):
            return np.zeros(0, dtype=bool)
        forward = points[:, 1]
        if self.segment_drivable and self.left is not None:
            left_edge = np.interp(forward, self.forward, self.left)
            right_edge = np.interp(forward, self.forward, self.right)
        else:
            half_width = np.minimum(6.2, forward * 0.59)
            left_edge, right_edge = -half_width, half_width
        return ((forward >= 2.0) & (forward <= 46.0)
                & (points[:, 0] > left_edge + 0.12)
                & (points[:, 0] < right_edge - 0.12)
                & (np.abs(points[:, 2] - self.road_height(forward)) < 0.35))
