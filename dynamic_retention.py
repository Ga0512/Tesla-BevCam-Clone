"""Retenção curta de objetos rastreados em um referencial global.

As detecções de ``stream_detections`` chegam no referencial do ego atual.
Uma pose global do ego é obrigatória: sem ela, o objeto antigo ficaria preso
ao carro quando o veículo se movesse. O módulo limita a retenção de caixas
e, quando fornecidos, de splats dos objetos rastreados.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation

from stream_detections import TrackedDetection


_VEHICLE_CLASSES = frozenset({"car", "truck", "bus", "motorcycle"})


def _heading(yaw: float) -> np.ndarray:
    # Y é frente; o sinal acompanha as caixas 3D existentes no projeto.
    return np.array([-math.sin(yaw), math.cos(yaw), 0.0], np.float64)


def _yaw(heading: np.ndarray) -> float:
    return math.atan2(-float(heading[0]), float(heading[1]))


def _pose_matrix(world_from_ego: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pose = np.asarray(world_from_ego, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("world_from_ego deve ser matriz 4x4 finita")
    if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise ValueError("world_from_ego deve ser transformação homogênea")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3):
        raise ValueError("world_from_ego deve conter rotação ortonormal")
    return rotation, pose[:3, 3]


@dataclass(frozen=True)
class RetainedObject:
    camera_name: str
    track_id: int
    class_name: str
    center_ego: np.ndarray
    center_global: np.ndarray
    half_sizes: np.ndarray
    yaw_ego: float
    yaw_global: float
    confidence: float
    age_s: float
    stale: bool
    source_label: str

    @property
    def label(self) -> str:
        if self.stale:
            return f"{self.source_label} · visto há {self.age_s:.1f}s"
        return self.source_label


@dataclass
class _Remembered:
    camera_name: str
    track_id: int
    class_name: str
    center_global: np.ndarray
    heading_global: np.ndarray
    half_sizes: np.ndarray
    confidence: float
    source_label: str
    last_seen_s: float

    @property
    def key(self) -> tuple[str, int]:
        return self.camera_name, self.track_id


class DynamicRetention:
    """Mantém caixas temporariamente, com TTL por classe e teto de memória.

    ``update`` recebe TODAS as detecções do instante atual. A saída inclui as
    atuais e as antigas ainda válidas, sem duplicar o mesmo rastreio. O mapa
    interno usa coordenadas globais; ``center_ego`` sai na pose atual para o
    viewer cuja origem acompanha o carro.
    """

    def __init__(self, vehicle_ttl_s: float = 1.8,
                 pedestrian_ttl_s: float = 1.0,
                 max_tracks: int = 192) -> None:
        if vehicle_ttl_s <= 0 or pedestrian_ttl_s <= 0 or max_tracks < 1:
            raise ValueError("TTL e max_tracks devem ser positivos")
        self.vehicle_ttl_s = float(vehicle_ttl_s)
        self.pedestrian_ttl_s = float(pedestrian_ttl_s)
        self.max_tracks = int(max_tracks)
        self._tracks: dict[tuple[str, int], _Remembered] = {}
        self._last_timestamp_s = -math.inf

    @property
    def stored_count(self) -> int:
        return len(self._tracks)

    def _ttl(self, class_name: str) -> float:
        return (self.vehicle_ttl_s if class_name in _VEHICLE_CLASSES
                else self.pedestrian_ttl_s)

    @staticmethod
    def _same_object(a: RetainedObject, b: RetainedObject,
                     stale_suppression: bool) -> bool:
        if a.class_name != b.class_name:
            return False
        # Duas vistas do mesmo objeto variam em depth. Um antigo é suprimido
        # por um atual dentro de um raio maior para evitar carros fantasmas.
        width = float(max(a.half_sizes[0], b.half_sizes[0]) * 2.0)
        length = float(max(a.half_sizes[1], b.half_sizes[1]) * 2.0)
        radius = (min(3.0, max(0.8, length * 0.55)) if stale_suppression
                  else max(0.4, width * 0.48))
        delta = a.center_global - b.center_global
        return (float(np.linalg.norm(delta[:2])) <= radius
                and abs(float(delta[2])) <= max(1.0, width * 0.7))

    def update(self, detections: Iterable[TrackedDetection],
               timestamp_s: float,
               world_from_ego: np.ndarray) -> list[RetainedObject]:
        if not math.isfinite(timestamp_s) or timestamp_s < self._last_timestamp_s:
            raise ValueError("timestamp_s deve ser finito e não decrescente")
        rotation, translation = _pose_matrix(world_from_ego)
        self._last_timestamp_s = float(timestamp_s)
        current_keys: set[tuple[str, int]] = set()

        for detection in detections:
            key = (detection.camera_name, detection.track_id)
            if key in current_keys:
                raise ValueError(f"Rastreio duplicado no instante atual: {key}")
            current_keys.add(key)
            center_ego = np.asarray(detection.center_world, np.float64)
            sizes = np.asarray(detection.half_sizes, np.float64)
            if (center_ego.shape != (3,) or sizes.shape != (3,) or
                    not np.isfinite(center_ego).all() or
                    not np.isfinite(sizes).all() or (sizes <= 0).any()):
                continue
            heading_global = rotation @ _heading(float(detection.yaw))
            self._tracks[key] = _Remembered(
                camera_name=detection.camera_name,
                track_id=detection.track_id,
                class_name=detection.class_name,
                center_global=rotation @ center_ego + translation,
                heading_global=heading_global,
                half_sizes=sizes.copy(),
                confidence=float(detection.confidence),
                source_label=detection.label,
                last_seen_s=float(timestamp_s),
            )

        self._tracks = {
            key: track for key, track in self._tracks.items()
            if timestamp_s - track.last_seen_s <= self._ttl(track.class_name)
        }
        if len(self._tracks) > self.max_tracks:
            # Preserva primeiro as observações atuais, depois as mais recentes.
            ranked = sorted(self._tracks.items(), key=lambda item:
                            (item[0] in current_keys, item[1].last_seen_s,
                             item[1].confidence), reverse=True)
            self._tracks = dict(ranked[:self.max_tracks])

        candidates: list[RetainedObject] = []
        for track in self._tracks.values():
            age = max(0.0, timestamp_s - track.last_seen_s)
            center_ego = rotation.T @ (track.center_global - translation)
            heading_ego = rotation.T @ track.heading_global
            candidates.append(RetainedObject(
                camera_name=track.camera_name,
                track_id=track.track_id,
                class_name=track.class_name,
                center_ego=center_ego.astype(np.float32),
                center_global=track.center_global.astype(np.float32),
                half_sizes=track.half_sizes.astype(np.float32),
                yaw_ego=_yaw(heading_ego),
                yaw_global=_yaw(track.heading_global),
                confidence=track.confidence,
                age_s=age,
                stale=track.key not in current_keys,
                source_label=track.source_label,
            ))
        # A observação corrente vence uma antiga; entre câmeras correntes,
        # mantém a que tem maior confiança para uma mesma posição 3D.
        candidates.sort(key=lambda item:
                        (item.stale, -item.confidence, item.age_s))
        output: list[RetainedObject] = []
        for candidate in candidates:
            if any(self._same_object(candidate, previous,
                                     candidate.stale or previous.stale)
                   for previous in output):
                continue
            output.append(candidate)
        return output


@dataclass(frozen=True)
class DynamicObjectObservation:
    """Objeto anotado e seus splats no referencial do ego atual."""

    key: str
    class_name: str
    center_ego: np.ndarray
    half_sizes: np.ndarray
    yaw_ego: float
    splat_centers_ego: np.ndarray
    splat_colors: np.ndarray
    splat_scales: np.ndarray
    splat_quaternions: np.ndarray
    confidence: float = 1.0
    label: str = ""


@dataclass(frozen=True)
class RetainedSplatObject:
    key: str
    class_name: str
    center_ego: np.ndarray
    center_global: np.ndarray
    half_sizes: np.ndarray
    yaw_ego: float
    splat_centers_ego: np.ndarray
    splat_colors: np.ndarray
    splat_scales: np.ndarray
    splat_quaternions: np.ndarray
    confidence: float
    age_s: float
    stale: bool
    label: str


@dataclass
class _SplatTrack:
    key: str
    class_name: str
    center_global: np.ndarray
    heading_global: np.ndarray
    half_sizes: np.ndarray
    offset_object: np.ndarray
    colors: np.ndarray
    scales: np.ndarray
    quat_object: np.ndarray
    velocity_global: np.ndarray
    confidence: float
    label: str
    last_seen_s: float

    @property
    def point_count(self) -> int:
        return len(self.offset_object)


class DynamicSplatMemory:
    """Guarda por pouco tempo a geometria de objetos móveis rastreados.

    Cada objeto tem no máximo ``max_splats_per_object`` amostras. A saída é
    reprojetada ao ego atual e inclui a caixa mesmo se ela não foi observada
    neste quadro. A extrapolação de movimento dura no máximo
    ``prediction_horizon_s``; depois o objeto permanece parado até expirar.
    """

    def __init__(self, vehicle_ttl_s: float = 1.8,
                 pedestrian_ttl_s: float = 1.0,
                 prediction_horizon_s: float = 0.8,
                 max_speed_mps: float = 32.0,
                 max_objects: int = 128,
                 max_splats_per_object: int = 1800,
                 max_total_splats: int = 120_000) -> None:
        if (vehicle_ttl_s <= 0 or pedestrian_ttl_s <= 0 or
                prediction_horizon_s < 0 or max_speed_mps <= 0 or
                max_objects < 1 or max_splats_per_object < 1 or
                max_total_splats < 1):
            raise ValueError("Limites de DynamicSplatMemory devem ser positivos")
        self.vehicle_ttl_s = float(vehicle_ttl_s)
        self.pedestrian_ttl_s = float(pedestrian_ttl_s)
        self.prediction_horizon_s = float(prediction_horizon_s)
        self.max_speed_mps = float(max_speed_mps)
        self.max_objects = int(max_objects)
        self.max_splats_per_object = int(max_splats_per_object)
        self.max_total_splats = int(max_total_splats)
        self._tracks: dict[str, _SplatTrack] = {}
        self._last_timestamp_s = -math.inf

    @property
    def stored_count(self) -> int:
        return len(self._tracks)

    @property
    def stored_splats(self) -> int:
        return sum(track.point_count for track in self._tracks.values())

    def _ttl(self, class_name: str) -> float:
        return (self.vehicle_ttl_s if class_name in _VEHICLE_CLASSES
                else self.pedestrian_ttl_s)

    def update(self, observations: Iterable[DynamicObjectObservation],
               timestamp_s: float, world_from_ego: np.ndarray
               ) -> list[RetainedSplatObject]:
        if not math.isfinite(timestamp_s) or timestamp_s < self._last_timestamp_s:
            raise ValueError("timestamp_s deve ser finito e não decrescente")
        ego_rotation_matrix, ego_translation = _pose_matrix(world_from_ego)
        ego_rotation = Rotation.from_matrix(ego_rotation_matrix)
        self._last_timestamp_s = float(timestamp_s)
        current_keys: set[str] = set()

        for item in observations:
            if not item.key or item.key in current_keys:
                raise ValueError(f"Chave de objeto vazia ou repetida: {item.key}")
            current_keys.add(item.key)
            center_ego = np.asarray(item.center_ego, np.float64)
            half_sizes = np.asarray(item.half_sizes, np.float32)
            points_ego = np.asarray(item.splat_centers_ego, np.float32)
            colors = np.asarray(item.splat_colors, np.uint8)
            scales = np.asarray(item.splat_scales, np.float32)
            quats = np.asarray(item.splat_quaternions, np.float32)
            if (center_ego.shape != (3,) or half_sizes.shape != (3,) or
                    points_ego.ndim != 2 or points_ego.shape[1] != 3 or
                    colors.shape != (len(points_ego), 4) or
                    scales.shape != (len(points_ego), 3) or
                    quats.shape != (len(points_ego), 4) or
                    not np.isfinite(center_ego).all() or
                    not np.isfinite(half_sizes).all() or
                    not np.isfinite(points_ego).all() or
                    not np.isfinite(scales).all() or
                    not np.isfinite(quats).all() or
                    (half_sizes <= 0).any() or
                    (len(quats) and (np.linalg.norm(quats, axis=1) < 1e-6).any()) or
                    not math.isfinite(float(item.yaw_ego)) or
                    not math.isfinite(float(item.confidence))):
                raise ValueError(f"Geometria inválida do objeto {item.key}")
            if len(points_ego) > self.max_splats_per_object:
                indices = np.linspace(0, len(points_ego)-1,
                                      self.max_splats_per_object,
                                      dtype=np.int64)
                points_ego = points_ego[indices]
                colors = colors[indices]
                scales = scales[indices]
                quats = quats[indices]

            center_global = ego_rotation.apply(center_ego) + ego_translation
            heading_global = ego_rotation.apply(_heading(item.yaw_ego))
            object_rotation = Rotation.from_euler('z', _yaw(heading_global))
            previous = self._tracks.get(item.key)
            velocity = np.zeros(3, np.float64)
            if previous is not None:
                dt = timestamp_s - previous.last_seen_s
                if 0.02 <= dt <= 2.0:
                    velocity = (center_global - previous.center_global) / dt
                    speed = float(np.linalg.norm(velocity))
                    if speed > self.max_speed_mps:
                        velocity *= self.max_speed_mps / speed
                if not len(points_ego):
                    # Mantém a última aparência quando a caixa ainda existe,
                    # mas a segmentação do objeto não forneceu splats novos.
                    offsets = previous.offset_object.copy()
                    splat_colors = previous.colors.copy()
                    splat_scales = previous.scales.copy()
                    local_quats = previous.quat_object.copy()
                else:
                    offsets = None
            else:
                offsets = None
            if offsets is None:
                if len(points_ego):
                    points_global = ego_rotation.apply(points_ego) + ego_translation
                    offsets = object_rotation.inv().apply(
                        points_global - center_global).astype(np.float32)
                    local_quats = (object_rotation.inv() * ego_rotation
                                   * Rotation.from_quat(quats)).as_quat().astype(np.float32)
                else:
                    offsets = np.empty((0, 3), np.float32)
                    local_quats = np.empty((0, 4), np.float32)
                splat_colors = colors.copy()
                splat_scales = scales.copy()
            self._tracks[item.key] = _SplatTrack(
                key=item.key,
                class_name=item.class_name,
                center_global=center_global,
                heading_global=heading_global,
                half_sizes=half_sizes.copy(),
                offset_object=offsets,
                colors=splat_colors,
                scales=splat_scales,
                quat_object=local_quats,
                velocity_global=velocity,
                confidence=float(item.confidence),
                label=item.label or f"{item.class_name} {item.key}",
                last_seen_s=float(timestamp_s),
            )

        self._tracks = {
            key: track for key, track in self._tracks.items()
            if timestamp_s - track.last_seen_s <= self._ttl(track.class_name)
        }
        # O limite considera amostras e objetos, preservando primeiro os
        # presentes neste quadro e depois os mais recentes.
        ranked = sorted(self._tracks.values(), key=lambda track:
                        (track.key in current_keys, track.last_seen_s,
                         track.confidence), reverse=True)
        retained: dict[str, _SplatTrack] = {}
        point_budget = self.max_total_splats
        for track in ranked:
            if len(retained) >= self.max_objects:
                break
            if track.point_count > point_budget:
                if point_budget:
                    indices = np.linspace(0, track.point_count - 1,
                                          point_budget, dtype=np.int64)
                else:
                    indices = np.empty(0, np.int64)
                # A caixa permanece mesmo se o orçamento de splats acabou.
                track = replace(track,
                                offset_object=track.offset_object[indices],
                                colors=track.colors[indices],
                                scales=track.scales[indices],
                                quat_object=track.quat_object[indices])
            retained[track.key] = track
            point_budget -= track.point_count
        self._tracks = retained

        result: list[RetainedSplatObject] = []
        for track in retained.values():
            age = max(0.0, timestamp_s - track.last_seen_s)
            predicted_center = (track.center_global + track.velocity_global
                                * min(age, self.prediction_horizon_s))
            object_rotation = Rotation.from_euler('z',
                                                  _yaw(track.heading_global))
            center_ego = ego_rotation.inv().apply(
                predicted_center - ego_translation).astype(np.float32)
            heading_ego = ego_rotation.inv().apply(track.heading_global)
            if track.point_count:
                points_global = object_rotation.apply(track.offset_object)
                points_global += predicted_center
                points_ego = ego_rotation.inv().apply(
                    points_global - ego_translation).astype(np.float32)
                quats_ego = (ego_rotation.inv() * object_rotation
                             * Rotation.from_quat(track.quat_object))
                quats_ego = quats_ego.as_quat().astype(np.float32)
            else:
                points_ego = np.empty((0, 3), np.float32)
                quats_ego = np.empty((0, 4), np.float32)
            result.append(RetainedSplatObject(
                key=track.key,
                class_name=track.class_name,
                center_ego=center_ego,
                center_global=predicted_center.astype(np.float32),
                half_sizes=track.half_sizes,
                yaw_ego=_yaw(heading_ego),
                splat_centers_ego=points_ego,
                splat_colors=track.colors,
                splat_scales=track.scales,
                splat_quaternions=quats_ego,
                confidence=track.confidence,
                age_s=age,
                stale=track.key not in current_keys,
                label=track.label,
            ))
        return result
