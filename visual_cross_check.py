"""Rejeita splats altos contraditos por outra câmera somente no render.

As vistas de profundidade e as caixas são calculadas da geometria original.
Este módulo devolve novos arrays para o Rerun, sem modificar os de entrada.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from av2_visibility import cross_camera_conflicts
from multicam_av2 import AV2_TO_WORLD


def filter_high_cross_camera(
    clouds: Mapping[str, Mapping[str, np.ndarray]],
    views: Mapping[str, object],
    boxes_av2: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] = (),
    *,
    min_height_m: float = 3.5,
) -> tuple[dict[str, dict[str, np.ndarray]], int]:
    """Remove só pontos altos em conflito, preservando caixas detectadas.

    Uma câmera vizinha precisa observar uma superfície mais distante do que o
    splat candidato, além da tolerância métrica de ``DepthView.conflicts``.
    Pontos baixos não são filtrados para proteger estrada e objetos próximos.
    """
    conflicts = cross_camera_conflicts(dict(clouds), dict(views))
    visual: dict[str, dict[str, np.ndarray]] = {}
    removed = 0
    box_margin = np.array([0.60, 0.60, 0.40], np.float32)
    for name, cloud in clouds.items():
        points = cloud["points"]
        candidate = (conflicts[name]
                     & np.isfinite(points).all(axis=1)
                     & (points[:, 2] > min_height_m))
        indices = np.flatnonzero(candidate)
        if len(indices) and boxes_av2:
            av2_points = points[indices] @ AV2_TO_WORLD
            protected = np.zeros(len(indices), bool)
            for center, half_sizes, orientation in boxes_av2:
                local = ((av2_points - np.asarray(center, np.float32))
                         @ np.asarray(orientation, np.float32))
                protected |= np.all(
                    np.abs(local) <= np.asarray(half_sizes, np.float32)
                    + box_margin, axis=1)
            candidate[indices[protected]] = False
        keep = ~candidate
        size = len(points)
        if any(len(value) != size for value in cloud.values()):
            raise ValueError(f"Arrays de splats desalinhados: {name}")
        visual[name] = {key: value[keep] for key, value in cloud.items()}
        removed += int(candidate.sum())
    return visual, removed
