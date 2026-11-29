"""Estabiliza apenas a estrada observada pelas câmeras AV2."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from multicam_av2 import AV2_TO_WORLD, Av2Calibration


def _road_pixels(points: np.ndarray, quats: np.ndarray,
                 rotation: np.ndarray, translation: np.ndarray,
                 intrinsics: dict) -> tuple[np.ndarray, np.ndarray]:
    """Ajusta o plano com piso próximo e aplica também ao piso distante."""
    local = (points - translation) @ rotation
    forward = local[:, 2]
    valid = np.isfinite(forward) & (forward > 2.5) & (forward < 52.0)
    safe = np.maximum(forward, 0.1)
    u = (intrinsics["fx_px"] * local[:, 0] / safe
         + intrinsics["cx_px"]) / intrinsics["width_px"]
    v = (intrinsics["fy_px"] * local[:, 1] / safe
         + intrinsics["cy_px"]) / intrinsics["height_px"]
    near = (valid & (forward < 28.0)
            & (u > 0.20) & (u < 0.80) & (v > 0.53) & (v < 0.86)
            & (np.abs(points[:, 0]) < 8.0)
            & (np.abs(points[:, 1]) < 28.0)
            & (np.abs(points[:, 2]) < 0.65))
    # A normal evita que postes e paredes distantes sejam projetados no piso.
    normal_z = 1.0 - 2.0 * (quats[:, 0] ** 2 + quats[:, 1] ** 2)
    far = (valid & (u > 0.20) & (u < 0.80)
           & (v > 0.44) & (v < 0.86)
           & (np.abs(points[:, 0]) < 10.0)
           & (np.abs(points[:, 1]) < 52.0)
           & (np.abs(points[:, 2]) < 1.15)
           & (np.abs(normal_z) > 0.45))
    return near, near | far


def _without_boxes(points: np.ndarray, candidate: np.ndarray,
                   boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    keep = candidate.copy()
    if not boxes or not np.any(keep):
        return keep
    indices = np.flatnonzero(keep)
    av2 = points[indices] @ AV2_TO_WORLD
    for center, half, orientation in boxes:
        close = np.all(np.abs(av2 - center) <= np.max(half) + 0.8, axis=1)
        if not np.any(close):
            continue
        local = (av2[close] - center) @ orientation
        inside = np.all(np.abs(local) < half + [0.4, 0.4, 0.25], axis=1)
        keep[indices[np.flatnonzero(close)[inside]]] = False
    return keep


def _fit_plane(samples: np.ndarray) -> np.ndarray | None:
    if len(samples) < 1000:
        return None
    design = np.column_stack((samples[:, 0], samples[:, 1],
                              np.ones(len(samples))))
    heights = samples[:, 2]
    usable = np.ones(len(samples), bool)
    for _ in range(3):
        if np.count_nonzero(usable) < 600:
            return None
        plane = np.linalg.lstsq(design[usable], heights[usable], rcond=None)[0]
        residual = heights - design @ plane
        center = np.median(residual[usable])
        usable = np.abs(residual - center) < 0.22
    if np.any(np.abs(plane[:2]) > 0.08):
        return None
    return plane.astype(np.float32)


def stabilize_road(clouds: dict[str, dict], item: dict,
                   calibration: Av2Calibration,
                   boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                   previous_plane: np.ndarray | None,
                   ) -> tuple[np.ndarray | None, int]:
    """Reprojeta splats de pista num plano local, preservando seus pixels RGB."""
    masks = {}
    poses = {}
    samples = []
    for camera, cloud in clouds.items():
        info = item["images"][camera]
        rotation, translation = calibration.camera_transform(
            camera, info["timestamp_ns"], item["timestamp_ns"])
        poses[camera] = (rotation, translation)
        points = cloud["points"]
        near, apply = _road_pixels(points, cloud["quats"],
                                   rotation, translation,
                                   calibration.intrinsics[camera])
        if camera in ("ring_side_left", "ring_side_right"):
            apply = near
        apply = _without_boxes(points, apply, boxes)
        near &= apply
        masks[camera] = apply
        if camera not in ("ring_side_left", "ring_side_right"):
            samples.append(points[near][::6])
    if not samples:
        return previous_plane, 0
    plane = _fit_plane(np.concatenate(samples))
    if plane is None:
        return previous_plane, 0
    if previous_plane is not None:
        plane = (0.55 * previous_plane + 0.45 * plane).astype(np.float32)
    a, b, c = plane
    normal = np.array([-a, -b, 1.0], np.float64)
    normal /= np.linalg.norm(normal)
    tangent = np.array([1.0, 0.0, a], np.float64)
    tangent /= np.linalg.norm(tangent)
    side = np.cross(normal, tangent)
    quat = Rotation.from_matrix(np.column_stack((tangent, side, normal))).as_quat()
    corrected = 0
    for camera, cloud in clouds.items():
        points = cloud["points"]
        mask = masks[camera]
        if not np.any(mask):
            continue
        rotation, origin = poses[camera]
        indices = np.flatnonzero(mask)
        selected = points[indices]
        residual = selected[:, 2] - (a * selected[:, 0] + b * selected[:, 1] + c)
        direction = selected - origin
        denominator = direction[:, 2] - a * direction[:, 0] - b * direction[:, 1]
        numerator = a * origin[0] + b * origin[1] + c - origin[2]
        ratio = np.divide(numerator, denominator,
                          out=np.full(len(indices), np.nan),
                          where=np.abs(denominator) > 1e-5)
        distance = np.linalg.norm(direction, axis=1)
        far = distance > 28.0
        tolerance = np.where(far, 0.85, 0.48)
        ratio_low = np.where(far, 0.58, 0.72)
        ratio_high = np.where(far, 1.42, 1.28)
        good = ((np.abs(residual) < tolerance) & np.isfinite(ratio)
                & (ratio > ratio_low) & (ratio < ratio_high))
        indices = indices[good]
        if not len(indices):
            continue
        cloud["points"][indices] = (origin + ratio[good, None]
                                     * direction[good]).astype(np.float32)
        cloud["quats"][indices] = quat.astype(np.float32)
        corrected += len(indices)
    return plane, corrected
