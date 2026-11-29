"""Estima a escala métrica do DA2 pela estrada observada em cada câmera."""

from __future__ import annotations

import numpy as np


def ground_scale(points: np.ndarray, rotation: np.ndarray,
                 translation: np.ndarray, intrinsics: dict,
                 source_size: tuple[int, int],
                 ) -> tuple[float, int, float]:
    width, height = source_size
    local = (points.astype(np.float64) - translation) @ rotation
    forward = local[:, 2]
    valid = forward > 2.5
    u = (intrinsics["fx_px"] * local[:, 0] / np.maximum(forward, 0.1)
         + intrinsics["cx_px"]) / width
    v = (intrinsics["fy_px"] * local[:, 1] / np.maximum(forward, 0.1)
         + intrinsics["cy_px"]) / height
    # A faixa inferior central contém pista ou calçada, longe do capô.
    candidate = (valid & (forward < 25.0) & (u > 0.26) & (u < 0.74)
                 & (v > 0.58) & (v < 0.84) & (points[:, 2] < 0.8)
                 & (points[:, 2] > -8.0))
    if np.count_nonzero(candidate) < 250:
        return 1.0, 0, float("nan")
    z = points[candidate, 2]
    # Paredes e veículos são outliers; o percentil inferior representa o piso.
    road_z = float(np.percentile(z, 30))
    sample = z[np.abs(z - road_z) < 0.45]
    if len(sample) < 100:
        return 1.0, len(sample), road_z
    road_z = float(np.median(sample))
    scale = float(np.clip(translation[2] / (translation[2] - road_z), 0.25, 1.8))
    return scale, len(sample), road_z


def rescale_points(points: np.ndarray, translation: np.ndarray,
                   scale: float) -> np.ndarray:
    return (translation + scale * (points - translation)).astype(np.float32)
