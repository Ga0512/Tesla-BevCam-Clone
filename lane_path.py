"""Estima uma faixa de direção no chão a partir da dashcam frontal."""

from __future__ import annotations

import cv2
import numpy as np

from pointcloud import CameraIntrinsics


class LanePath:
    """Segue as marcas próximas da faixa e estabiliza a curva entre frames."""

    def __init__(self, camera_profile: str = "dash") -> None:
        self.previous: np.ndarray | None = None
        self.missed = 0
        self.started = False
        self.rng = np.random.default_rng(17)
        self.camera_profile = camera_profile

    def _boundary(self, forward: np.ndarray, lateral: np.ndarray,
                  side: int) -> tuple[np.ndarray, int] | None:
        lo, hi = (-2.9, -0.75) if side < 0 else (0.75, 2.9)
        keep = (lateral >= lo) & (lateral <= hi)
        y, x = forward[keep], lateral[keep]
        if len(x) < 45:
            return None
        if len(x) > 3500:
            chosen = self.rng.choice(len(x), 3500, replace=False)
            y, x = y[chosen], x[chosen]
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for _ in range(100):
            ids = self.rng.choice(len(x), 2, replace=False)
            if np.ptp(y[ids]) < 3.0:
                continue
            slope = (x[ids[1]] - x[ids[0]]) / (y[ids[1]] - y[ids[0]])
            if abs(slope) > 0.14:
                continue
            coeff = np.array([0.0, slope, x[ids[0]] - slope * (y[ids[0]] - 10.0)])
            near = np.polyval(coeff, 0.0)
            far = np.polyval(coeff, 22.0)
            if not (lo <= near <= hi and lo - 1 <= far <= hi + 1):
                continue
            inliers = np.abs(x - np.polyval(coeff, y - 10.0)) < 0.17
            coverage = len(np.unique(np.floor(y[inliers] / 2)))
            score = float(np.count_nonzero(inliers)) * min(coverage / 5.0, 1.0)
            if coverage >= 2 and np.count_nonzero(inliers) >= 18 and (best is None or score > best[0]):
                best = score, coeff, inliers
        if best is None:
            return None
        _, _, inliers = best
        degree = 2 if np.ptp(y[inliers]) > 12.0 else 1
        fitted = np.polyfit(y[inliers] - 10.0, x[inliers], degree)
        coeff = fitted if degree == 2 else np.r_[0.0, fitted]
        return coeff, int(np.count_nonzero(inliers))

    def update(self, frame_bgr: np.ndarray,
               boxes: list[list[float]] | None = None) -> np.ndarray | None:
        h0, w0 = frame_bgr.shape[:2]
        w = min(w0, 960)
        h = round(h0 * w / w0)
        frame = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        intr = CameraIntrinsics.for_size(w, h, self.camera_profile)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        local = cv2.GaussianBlur(gray, (0, 0), 9)
        contrast = gray.astype(np.int16) - local.astype(np.int16)
        white = ((hsv[:, :, 2] > 110) & (hsv[:, :, 1] < 105)
                 & (contrast > 15)).astype(np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN,
                                 np.ones((2, 2), np.uint8))
        for box in boxes or []:
            x1, y1, x2, y2 = box
            pad = 7
            cv2.rectangle(white,
                          (max(0, round(x1 * w / w0) - pad),
                           max(0, round(y1 * h / h0) - pad)),
                          (min(w - 1, round(x2 * w / w0) + pad),
                           min(h - 1, round(y2 * h / h0) + pad)), 0, -1)
        min_row = max(0, int(intr.cy + intr.fy * intr.height_m / 36.0))
        max_row = min(h, int(intr.cy + intr.fy * intr.height_m / 7.0) + 1)
        rows, cols = np.nonzero(white[min_row:max_row])
        if len(rows):
            pixels_v = rows + min_row
            forward = intr.fy * intr.height_m / (pixels_v - intr.cy)
            lateral = (cols - intr.cx) * forward / intr.fx
            left = self._boundary(forward, lateral, -1)
            right = self._boundary(forward, lateral, 1)
        else:
            left = right = None
        distances = np.linspace(7.0, 32.0, 31, dtype=np.float32)
        if left and right:
            center = (np.polyval(left[0], distances - 10.0)
                      + np.polyval(right[0], distances - 10.0)) / 2.0
            width = np.polyval(right[0], distances - 10.0) - np.polyval(left[0], distances - 10.0)
            if not (2.5 <= width[4] <= 4.5):
                left = right = None
        if left and not right:
            center = np.polyval(left[0], distances - 10.0) + 1.75
        elif right and not left:
            center = np.polyval(right[0], distances - 10.0) - 1.75
        if left or right:
            center = np.clip(center, -3.0, 3.0)
            if self.previous is None:
                self.previous = center.astype(np.float32)
            else:
                delta = np.clip(center - self.previous, -0.55, 0.55)
                self.previous = (self.previous + 0.28 * delta).astype(np.float32)
            self.missed = 0
            self.started = True
        else:
            self.missed += 1
            if self.previous is None and not self.started and self.missed <= 8:
                self.previous = np.zeros_like(distances)
            if self.previous is None or self.missed > 8:
                self.previous = None
                return None
        near_y = np.linspace(2.0, 7.0, 7, dtype=np.float32)[:-1]
        near_x = self.previous[0] * (near_y - 2.0) / 5.0
        lateral_path = np.concatenate((near_x, self.previous))
        forward_path = np.concatenate((near_y, distances))
        return np.column_stack((lateral_path, forward_path,
                                np.full(len(forward_path), 0.16, np.float32)))


def ribbon_mesh(path: np.ndarray, width_m: float = 1.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cria uma faixa azul plana, com bordas mais escuras."""
    offsets = np.array([-0.5, -0.32, 0.32, 0.5], np.float32) * width_m
    vertices = np.repeat(path, len(offsets), axis=0).copy()
    vertices[:, 0] += np.tile(offsets, len(path))
    colors = np.tile(np.array([[8, 72, 150], [15, 145, 245],
                               [15, 145, 245], [8, 72, 150]],
                              np.uint8), (len(path), 1))
    triangles = []
    for row in range(len(path) - 1):
        for col in range(len(offsets) - 1):
            a = row * len(offsets) + col
            triangles.extend(((a, a + 1, a + 4), (a + 1, a + 5, a + 4)))
    return vertices, np.asarray(triangles, np.uint32), colors


class LeadVehicleStop:
    """Encurta a faixa antes do veículo que ocupa sua direção."""

    def __init__(self) -> None:
        self.distance: float | None = None
        self.missed = 0

    def update(self, path: np.ndarray | None, boxes: list[list[float]],
               classes: list[str], intr: CameraIntrinsics,
               original_size: tuple[int, int], ground_height: float) -> np.ndarray | None:
        if path is None:
            return None
        original_w, _ = original_size
        scale = 2.0 * intr.cx / original_w
        nearest = None
        for box, cls in zip(boxes, classes):
            if cls not in {"car", "truck", "bus", "motorcycle"}:
                continue
            x1, _, x2, y2 = box
            image_bottom = y2 * scale
            below_horizon = image_bottom - intr.cy
            if below_horizon <= 4:
                continue
            distance = (intr.height_m - ground_height) * intr.fy / below_horizon
            if not (2.0 < distance < path[-1, 1] + 4.0):
                continue
            lateral = np.interp(distance, path[:, 1], path[:, 0])
            projected_u = (intr.cx + intr.fx * lateral / distance) / scale
            margin = 0.14 * (x2 - x1)
            if not (x1 + margin <= projected_u <= x2 - margin):
                continue
            stop = max(2.0, distance - 1.4)
            nearest = stop if nearest is None else min(nearest, stop)
        if nearest is not None:
            self.distance = (nearest if self.distance is None
                             else min(nearest, self.distance + 0.6))
            self.missed = 0
        elif self.distance is not None:
            self.missed += 1
            if self.missed > 5:
                self.distance += 0.6
                if self.distance >= path[-1, 1]:
                    self.distance = None
        if self.distance is None or self.distance >= path[-1, 1]:
            return path
        if self.distance <= path[0, 1] + 0.6:
            return None
        before = path[path[:, 1] < self.distance]
        end = np.array([[np.interp(self.distance, path[:, 1], path[:, 0]),
                         self.distance,
                         np.interp(self.distance, path[:, 1], path[:, 2])]], np.float32)
        return np.vstack((before, end))
