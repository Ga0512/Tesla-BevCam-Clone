"""Histórico curto de splats estáticos observados para preencher lacunas visíveis.

As amostras ficam no referencial da primeira pose. O frame atual continua intacto;
o histórico só acrescenta superfícies antigas que não contradizem o depth atual.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation


SplatArrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
EMPTY: SplatArrays = (
    np.empty((0, 3), np.float32), np.empty((0, 4), np.uint8),
    np.empty((0, 3), np.float32), np.empty((0, 4), np.float32),
)
AV2_TO_WORLD = np.array([[0.0, -1.0, 0.0],
                         [1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class _Snapshot:
    stamp_ns: int
    points: np.ndarray
    colors: np.ndarray
    scales: np.ndarray
    quats: np.ndarray


def _relative_pose(calibration: object, old_stamp: int,
                   current_stamp: int) -> tuple[np.ndarray, np.ndarray]:
    """Transforma coordenadas do ego antigo para o ego atual."""
    old_rotation, old_translation = calibration.pose_at(old_stamp)
    new_rotation, new_translation = calibration.pose_at(current_stamp)
    rotation = (AV2_TO_WORLD @ new_rotation.T @ old_rotation
                @ AV2_TO_WORLD.T)
    translation = (AV2_TO_WORLD @ new_rotation.T
                   @ (old_translation - new_translation))
    return rotation, translation


def _voxel_keys(points: np.ndarray, voxel_m: float) -> np.ndarray:
    cells = np.floor(points / voxel_m).astype(np.int64)
    # A seleção local abaixo restringe cada eixo a menos de 32 mil células.
    cells += 32768
    return (cells[:, 0] << 32) | (cells[:, 1] << 16) | cells[:, 2]


def _exclude_dynamic(points: np.ndarray,
                     boxes_av2: Sequence[tuple[np.ndarray, np.ndarray,
                                               np.ndarray]]) -> np.ndarray:
    keep = np.ones(len(points), dtype=bool)
    if not boxes_av2 or not len(points):
        return keep
    av2 = points @ AV2_TO_WORLD
    for center, half_sizes, orientation in boxes_av2:
        center = np.asarray(center, np.float32)
        half_sizes = np.asarray(half_sizes, np.float32)
        orientation = np.asarray(orientation, np.float32)
        nearby = keep & (np.linalg.norm(av2 - center, axis=1)
                         < np.linalg.norm(half_sizes) + 0.8)
        if not np.any(nearby):
            continue
        local = (av2[nearby] - center) @ orientation
        inside = np.all(np.abs(local) <= half_sizes + [0.55, 0.55, 0.35],
                        axis=1)
        keep[np.flatnonzero(nearby)[inside]] = False
    return keep


class SparseHistory:
    """Guarda poucos quadros-chave estáticos e retorna só lacunas observadas.

    A calibração precisa oferecer ``pose_at(timestamp_ns) -> (R, t)`` no
    referencial AV2. As vistas de depth usam ``DepthView`` de av2_visibility.
    """

    def __init__(self, calibration: object, *, max_keyframes: int = 8,
                 interval_s: float = 0.35,
                 max_points_per_keyframe: int = 20_000,
                 max_render_points: int = 50_000,
                 max_age_s: float = 4.0,
                 radius_m: float = 48.0,
                 voxel_m: float = 0.30) -> None:
        if (max_keyframes < 1 or interval_s <= 0 or
                max_points_per_keyframe < 1 or max_render_points < 1 or
                max_age_s <= 0 or radius_m <= 0 or voxel_m <= 0):
            raise ValueError("Limites do histórico devem ser positivos")
        self.calibration = calibration
        self.max_keyframes = max_keyframes
        self.interval_ns = round(interval_s * 1e9)
        self.max_points_per_keyframe = max_points_per_keyframe
        self.max_render_points = max_render_points
        self.max_age_ns = round(max_age_s * 1e9)
        self.radius_m = radius_m
        self.voxel_m = voxel_m
        self.anchor_stamp: int | None = None
        self.last_added: int | None = None
        self.frames: deque[_Snapshot] = deque(maxlen=max_keyframes)

    @property
    def stored_count(self) -> int:
        return sum(len(frame.points) for frame in self.frames)

    def _prune(self, stamp_ns: int) -> None:
        while (self.frames and
               stamp_ns - self.frames[0].stamp_ns > self.max_age_ns):
            self.frames.popleft()

    def add(self, stamp_ns: int, samples: SplatArrays,
            dynamic_boxes_av2: Sequence[tuple[np.ndarray, np.ndarray,
                                              np.ndarray]] = ()) -> None:
        """Insere amostra estática esparsa; caixas móveis são excluídas."""
        stamp_ns = int(stamp_ns)
        if self.last_added is not None and stamp_ns < self.last_added:
            raise ValueError("Timestamps do histórico devem ser crescentes")
        self._prune(stamp_ns)
        if (self.last_added is not None and
                stamp_ns - self.last_added < self.interval_ns):
            return
        points, colors, scales, quats = samples
        points = np.asarray(points, np.float32).reshape(-1, 3)
        colors = np.asarray(colors, np.uint8).reshape(-1, 4)
        scales = np.asarray(scales, np.float32).reshape(-1, 3)
        quats = np.asarray(quats, np.float32).reshape(-1, 4)
        if not (len(points) == len(colors) == len(scales) == len(quats)):
            raise ValueError("Arrays de splats com comprimentos diferentes")
        self.last_added = stamp_ns
        if self.anchor_stamp is None:
            self.anchor_stamp = stamp_ns
        if not len(points):
            return
        # O alcance de saída do depth não garante precisão para a memória.
        nearby = (np.isfinite(points).all(axis=1)
                  & (np.linalg.norm(points[:, :2], axis=1)
                     < self.radius_m + 4.0))
        if not np.any(nearby):
            return
        points, colors, scales, quats = (
            array[nearby] for array in (points, colors, scales, quats))
        if len(points) > self.max_points_per_keyframe:
            selected = np.linspace(0, len(points) - 1,
                                   self.max_points_per_keyframe,
                                   dtype=np.int64)
            points, colors, scales, quats = (
                array[selected] for array in (points, colors, scales, quats))
        keep = _exclude_dynamic(points, dynamic_boxes_av2)
        if not np.any(keep):
            return
        points, colors, scales, quats = (
            array[keep] for array in (points, colors, scales, quats))
        rotation, translation = _relative_pose(
            self.calibration, stamp_ns, self.anchor_stamp)
        anchored = (points @ rotation.T + translation).astype(np.float32)
        anchored_quats = (Rotation.from_matrix(rotation)
                          * Rotation.from_quat(quats)).as_quat().astype(np.float32)
        self.frames.append(_Snapshot(stamp_ns, anchored.copy(), colors.copy(),
                                     scales.copy(), anchored_quats))

    def visible_gaps(self, stamp_ns: int, current_clouds: Mapping[str, dict],
                     views: Mapping[str, object]) -> SplatArrays:
        """Devolve superfícies passadas que faltam no frame atual.

        ``current_clouds`` preserva a interface do processamento AV2; a
        cobertura vem dos mapas de profundidade de ``views`` para evitar busca
        de vizinhos entre centenas de milhares de pontos.
        """
        stamp_ns = int(stamp_ns)
        self._prune(stamp_ns)
        if not self.frames or self.anchor_stamp is None:
            return tuple(array.copy() for array in EMPTY)  # type: ignore[return-value]
        rotation, translation = _relative_pose(
            self.calibration, self.anchor_stamp, stamp_ns)
        pieces = list(reversed(self.frames))
        points = np.concatenate([piece.points for piece in pieces])
        colors = np.concatenate([piece.colors for piece in pieces])
        scales = np.concatenate([piece.scales for piece in pieces])
        quats = np.concatenate([piece.quats for piece in pieces])
        ages_s = np.concatenate([
            np.full(len(piece.points),
                    max(0.0, (stamp_ns - piece.stamp_ns) * 1e-9),
                    np.float32) for piece in pieces])
        transformed = (points @ rotation.T + translation).astype(np.float32)
        keep = (np.isfinite(transformed).all(axis=1)
                & (np.linalg.norm(transformed[:, :2], axis=1) < self.radius_m)
                & (transformed[:, 2] > -4.0)
                & (transformed[:, 2] < 28.0))
        if not np.any(keep):
            return tuple(array.copy() for array in EMPTY)  # type: ignore[return-value]
        transformed, colors, scales, quats, ages_s = (
            array[keep] for array in
            (transformed, colors, scales, quats, ages_s))
        covered = np.zeros(len(transformed), bool)
        contradiction = np.zeros(len(transformed), bool)
        for view in views.values():
            ix, iy, z, inside = view.project(transformed)
            observed = view.depth[iy, ix]
            finite = inside & np.isfinite(observed)
            if not np.any(finite):
                continue
            tolerance = np.maximum(0.55, 0.10 * observed[finite])
            difference = z[finite] - observed[finite]
            covered[finite] |= np.abs(difference) <= tolerance
            contradiction[finite] |= difference < -tolerance
        keep = ~(covered | contradiction)
        if not np.any(keep):
            return tuple(array.copy() for array in EMPTY)  # type: ignore[return-value]
        transformed, colors, scales, quats, ages_s = (
            array[keep] for array in
            (transformed, colors, scales, quats, ages_s))
        # Mais recentes primeiro: uma célula guarda a observação menos antiga.
        _, first = np.unique(_voxel_keys(transformed, self.voxel_m),
                             return_index=True)
        selected = np.sort(first)
        if len(selected) > self.max_render_points:
            priority = (ages_s[selected] * 0.30 +
                        np.linalg.norm(transformed[selected, :2], axis=1) * 0.01)
            selected = np.sort(selected[
                np.argpartition(priority, self.max_render_points - 1)
                [:self.max_render_points]])
        out_colors = colors[selected].copy()
        opacity = np.clip(205.0 - ages_s[selected] * 17.0,
                          135.0, 205.0).astype(np.uint8)
        out_colors[:, 3] = np.minimum(out_colors[:, 3], opacity)
        out_quats = (Rotation.from_matrix(rotation)
                     * Rotation.from_quat(quats[selected])).as_quat().astype(np.float32)
        return (transformed[selected], out_colors,
                scales[selected] * 0.90, out_quats)
