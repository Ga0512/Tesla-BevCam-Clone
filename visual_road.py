"""Acabamento visual conservador dos splats da estrada observada.

Opera sobre cópias para o Rerun. O depth, os PLYs e os splats usados como
geometria de entrada permanecem intactos. Não cria uma malha nem colore uma
superfície sintética: cada splat continua usando o RGB do pixel observado.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from av2_road import _fit_plane, _road_pixels, _without_boxes
from multicam_av2 import Av2Calibration


def _plane_quat(plane: np.ndarray) -> np.ndarray:
    a, b = (float(value) for value in plane[:2])
    normal = np.array([-a, -b, 1.0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    tangent = np.array([1.0, 0.0, a], dtype=np.float64)
    tangent /= np.linalg.norm(tangent)
    side = np.cross(normal, tangent)
    return Rotation.from_matrix(
        np.column_stack((tangent, side, normal))).as_quat().astype(np.float32)


def beautify_road_splats(
        clouds: dict[str, dict[str, np.ndarray]], item: dict,
        calibration: Av2Calibration,
        boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        previous_plane: np.ndarray | None = None,
        ) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray | None, int]:
    """Reduz ondulações do piso apenas na cópia renderizada dos splats.

    O ajuste muda somente Z e a orientação dos splats classificados como
    estrada, com deslocamento máximo de 35 cm. Próximo ao ego, preserva os
    pontos originais. Se o plano robusto não puder ser estimado, não altera
    a geometria. ``boxes`` estão no referencial AV2 do ego atual.
    """
    visual = {
        name: {key: value.copy() if isinstance(value, np.ndarray) else value
               for key, value in cloud.items()}
        for name, cloud in clouds.items()
    }
    if not visual:
        return visual, previous_plane, 0

    masks: dict[str, np.ndarray] = {}
    origins: dict[str, np.ndarray] = {}
    samples = []
    for name, cloud in clouds.items():
        info = item["images"][name]
        rotation, origin = calibration.camera_transform(
            name, info["timestamp_ns"], item["timestamp_ns"])
        origins[name] = np.asarray(origin, dtype=np.float32)
        near, candidate = _road_pixels(
            cloud["points"], cloud["quats"], rotation, origin,
            calibration.intrinsics[name])
        if name in ("ring_side_left", "ring_side_right"):
            candidate = near
        candidate = _without_boxes(cloud["points"], candidate, boxes)
        near &= candidate
        masks[name] = candidate
        if name not in ("ring_side_left", "ring_side_right"):
            samples.append(cloud["points"][near][::6])

    if not samples:
        return visual, previous_plane, 0
    plane = _fit_plane(np.concatenate(samples))
    if plane is None:
        return visual, previous_plane, 0
    if previous_plane is not None and np.isfinite(previous_plane).all():
        plane = (0.70 * previous_plane + 0.30 * plane).astype(np.float32)

    a, b, c = (float(value) for value in plane)
    road_quat = _plane_quat(plane)

    corrected = 0
    for name, cloud in clouds.items():
        candidate = masks[name]
        points_all = cloud["points"]
        target_all = (a * points_all[:, 0] +
                      b * points_all[:, 1] + c)
        residual_all = points_all[:, 2] - target_all
        # A projeção por pixel da câmera lateral deixa partes da via fora da
        # máscara. Um complemento geométrico cobre só o chão à frente/atrás,
        # perto do plano confiável e fora de caixas móveis.
        direction = (-points_all[:, 1] if name.startswith("ring_rear_")
                     else points_all[:, 1])
        extra = ((name.startswith("ring_front_") or
                  name.startswith("ring_rear_") or
                  name == "stereo_front_left")
                 & (direction > 12.0) & (direction < 45.0)
                 & (np.abs(points_all[:, 0]) < 11.5)
                 & (np.abs(residual_all) < 0.55))
        extra = _without_boxes(points_all, extra, boxes)
        candidate = candidate | extra
        if not np.any(candidate):
            continue
        indices = np.flatnonzero(candidate)
        points = cloud["points"][indices]
        distance = np.linalg.norm(points - origins[name], axis=1)
        target_z = a * points[:, 0] + b * points[:, 1] + c
        residual = points[:, 2] - target_z
        quats = cloud["quats"][indices]
        normal_z = 1.0 - 2.0 * (quats[:, 0] ** 2 + quats[:, 1] ** 2)
        eligible = ((masks[name][indices] & (np.abs(normal_z) > 0.62))
                    | extra[indices])
        eligible &= np.abs(residual) < np.where(distance > 28.0, 0.85, 0.60)
        eligible &= distance > 13.0
        if not np.any(eligible):
            continue
        indices = indices[eligible]
        distance = distance[eligible]
        residual = residual[eligible]
        strength = (0.82 * np.clip((distance - 11.0) / 12.0,
                                   0.0, 1.0)).astype(np.float32)
        displacement = -np.clip(residual * strength, -0.35, 0.35)
        visual[name]["points"][indices, 2] += displacement.astype(np.float32)
        # A normal do piso deixa os discos menos inclinados nas ondulações.
        # O piso distante cobre muitos metros por linha de pixel. Alongar só
        # o eixo longitudinal fecha faixas vazias sem borrar bordas laterais.
        visual[name]["quats"][indices] = road_quat
        visual[name]["scales"][indices, 0] = np.minimum(
            visual[name]["scales"][indices, 0], 0.16)
        forward = np.abs(points_all[indices, 1])
        coverage = np.clip(0.0011 * forward * forward, 0.07, 0.42)
        visual[name]["scales"][indices, 1] = np.clip(
            np.maximum(visual[name]["scales"][indices, 1], coverage),
            0.07, 0.50)
        visual[name]["scales"][indices, 2] = np.minimum(
            visual[name]["scales"][indices, 2], 0.03)
        corrected += len(indices)
    return visual, plane, corrected


def beautify_history_splats(
        recovered: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        plane: np.ndarray | None,
        ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]:
    """Aplica o mesmo acabamento ao histórico estático desenhado no Rerun.

    Sem a imagem de origem, a seleção é ainda mais conservadora: só splats
    baixos, quase horizontais e próximos ao plano da estrada. Não toca no
    histórico armazenado ou em objetos móveis.
    """
    visual = tuple(array.copy() for array in recovered)
    if plane is None or not len(visual[0]):
        return visual, 0
    points, _, _, quats = visual
    a, b, c = (float(value) for value in plane)
    target_z = a * points[:, 0] + b * points[:, 1] + c
    residual = points[:, 2] - target_z
    normal_z = 1.0 - 2.0 * (quats[:, 0] ** 2 + quats[:, 1] ** 2)
    distance = np.linalg.norm(points[:, :2], axis=1)
    eligible = ((points[:, 1] > 13.0) & (points[:, 1] < 48.0)
                & (np.abs(points[:, 0]) < 8.0)
                & (np.abs(normal_z) > 0.72)
                & (np.abs(residual) < 0.70))
    indices = np.flatnonzero(eligible)
    if not len(indices):
        return visual, 0
    strength = (0.82 * np.clip((distance[indices] - 11.0) / 12.0,
                               0.0, 1.0)).astype(np.float32)
    displacement = -np.clip(residual[indices] * strength,
                            -0.35, 0.35)
    points[indices, 2] += displacement.astype(np.float32)
    quats[indices] = _plane_quat(plane)
    visual[2][indices, 0] = np.minimum(visual[2][indices, 0], 0.16)
    forward = np.abs(points[indices, 1])
    coverage = np.clip(0.0011 * forward * forward, 0.07, 0.42)
    visual[2][indices, 1] = np.clip(
        np.maximum(visual[2][indices, 1], coverage), 0.07, 0.50)
    visual[2][indices, 2] = np.minimum(visual[2][indices, 2], 0.03)
    return visual, len(indices)
