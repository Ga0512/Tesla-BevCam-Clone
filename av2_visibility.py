"""Compara pontos 3D com a profundidade observada pelas câmeras AV2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from multicam_av2 import Av2Calibration


@dataclass
class DepthView:
    rotation: np.ndarray
    translation: np.ndarray
    intrinsics: dict
    depth: np.ndarray
    divisor: int = 4

    @classmethod
    def from_points(cls, points: np.ndarray, rotation: np.ndarray,
                    translation: np.ndarray, intrinsics: dict,
                    divisor: int = 4) -> "DepthView":
        height = (intrinsics["height_px"] + divisor - 1) // divisor
        width = (intrinsics["width_px"] + divisor - 1) // divisor
        view = cls(rotation, translation, intrinsics,
                   np.full((height, width), np.inf, np.float32), divisor)
        ix, iy, z, inside = view.project(points)
        np.minimum.at(view.depth, (iy[inside], ix[inside]), z[inside])
        return view

    def project(self, points: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        local = (points - self.translation) @ self.rotation
        z = local[:, 2]
        forward = np.maximum(z, 0.1)
        u = (self.intrinsics["fx_px"] * local[:, 0] / forward
             + self.intrinsics["cx_px"]) / self.divisor
        v = (self.intrinsics["fy_px"] * local[:, 1] / forward
             + self.intrinsics["cy_px"]) / self.divisor
        inside = ((z > 0.7) & (z < 60.0) & np.isfinite(u) & np.isfinite(v)
                  & (u >= 0) & (v >= 0)
                  & (u < self.depth.shape[1]) & (v < self.depth.shape[0]))
        ix = np.clip(u.astype(np.int32), 0, self.depth.shape[1] - 1)
        iy = np.clip(v.astype(np.int32), 0, self.depth.shape[0] - 1)
        return ix, iy, z, inside

    def conflicts(self, points: np.ndarray) -> np.ndarray:
        ix, iy, z, inside = self.project(points)
        observed = self.depth[iy, ix]
        tolerance = np.maximum(0.55, 0.10 * np.where(
            np.isfinite(observed), observed, 0.0))
        return inside & np.isfinite(observed) & (z < observed - tolerance)


NEIGHBORS = {
    "ring_front_center": ("ring_front_left", "ring_front_right", "stereo_front_left"),
    "stereo_front_left": ("ring_front_center",),
    "ring_front_left": ("ring_front_center", "ring_side_left"),
    "ring_front_right": ("ring_front_center", "ring_side_right"),
    "ring_side_left": ("ring_front_left", "ring_rear_left"),
    "ring_side_right": ("ring_front_right", "ring_rear_right"),
    "ring_rear_left": ("ring_side_left", "ring_rear_right"),
    "ring_rear_right": ("ring_side_right", "ring_rear_left"),
}


def make_depth_views(item: dict, clouds: dict[str, dict],
                     calibration: Av2Calibration) -> dict[str, DepthView]:
    views = {}
    for camera, cloud in clouds.items():
        info = item["images"][camera]
        rotation, translation = calibration.camera_transform(
            camera, info["timestamp_ns"], item["timestamp_ns"])
        views[camera] = DepthView.from_points(
            cloud["points"], rotation, translation,
            calibration.intrinsics[camera])
    return views


def cross_camera_conflicts(clouds: dict[str, dict],
                           views: dict[str, DepthView]) -> dict[str, np.ndarray]:
    conflicts = {}
    for camera, cloud in clouds.items():
        bad = np.zeros(len(cloud["points"]), bool)
        for neighbor in NEIGHBORS.get(camera, ()):
            if neighbor in views:
                bad |= views[neighbor].conflicts(cloud["points"])
        conflicts[camera] = bad
    return conflicts
