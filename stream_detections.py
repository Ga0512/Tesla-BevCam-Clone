"""Detecção YOLO e rastreamento Kalman para câmeras de vídeo e câmeras ao vivo."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, TypeAlias

import numpy as np
from scipy.optimize import linear_sum_assignment


# Largura, altura e comprimento aproximados, em metros.
OBJECT_DIMENSIONS_M: dict[str, tuple[float, float, float]] = {
    "car": (1.9, 1.5, 4.5),
    "truck": (2.6, 3.2, 10.0),
    "bus": (2.8, 3.5, 12.0),
    "motorcycle": (0.8, 1.2, 2.0),
    "person": (0.6, 1.7, 0.4),
}

CameraItem: TypeAlias = tuple[
    np.ndarray, np.ndarray, dict[str, float], np.ndarray, np.ndarray, str, float
]


@dataclass(frozen=True)
class TrackedDetection:
    camera_name: str
    track_id: int
    class_name: str
    confidence: float
    box_xyxy: np.ndarray
    center_world: np.ndarray
    half_sizes: np.ndarray
    yaw: float
    depth_m: float
    depth_estimated: bool = False

    @property
    def label(self) -> str:
        mark = "~" if self.depth_estimated else ""
        return f"{self.class_name} #{self.track_id} {mark}{self.depth_m:.1f} m"


@dataclass
class _KalmanTrack:
    track_id: int
    class_name: str
    state: np.ndarray
    covariance: np.ndarray
    last_timestamp_s: float
    missed: int = 0

    def predict(self, timestamp_s: float) -> None:
        dt = float(np.clip(timestamp_s - self.last_timestamp_s, 0.0, 1.0))
        transition = np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt],
             [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T
        self.covariance += np.diag([0.12, 0.12, 0.9, 0.9])
        self.last_timestamp_s = timestamp_s
        self.missed += 1

    def correct(self, center: np.ndarray) -> None:
        observation = np.array([[1.0, 0.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        measurement = center[:2].astype(np.float64)
        innovation = measurement - observation @ self.state
        noise = np.diag([0.7, 0.7])
        gain = (self.covariance @ observation.T
                @ np.linalg.inv(observation @ self.covariance
                                @ observation.T + noise))
        self.state += gain @ innovation
        self.covariance = ((np.eye(4) - gain @ observation)
                           @ self.covariance)
        self.missed = 0


class _CameraTracker:
    """Mantém IDs estáveis por câmera sem desenhar detecções ausentes."""

    def __init__(self, max_missed: int = 4) -> None:
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: list[_KalmanTrack] = []

    def update(self, detections: list[TrackedDetection],
               timestamp_s: float) -> list[TrackedDetection]:
        for track in self.tracks:
            track.predict(timestamp_s)

        cost = np.full((len(detections), len(self.tracks)), 1e6,
                       dtype=np.float64)
        for row, detection in enumerate(detections):
            for column, track in enumerate(self.tracks):
                if track.class_name != detection.class_name:
                    continue
                distance = np.linalg.norm(
                    track.state[:2] - detection.center_world[:2])
                gate = max(2.5, 0.16 * detection.depth_m)
                if distance <= gate:
                    cost[row, column] = distance

        matched: dict[int, _KalmanTrack] = {}
        if cost.size:
            rows, columns = linear_sum_assignment(cost)
            for row, column in zip(rows, columns):
                if cost[row, column] < 1e6:
                    track = self.tracks[column]
                    track.correct(detections[row].center_world)
                    matched[int(row)] = track

        for index, detection in enumerate(detections):
            if index in matched:
                continue
            center = detection.center_world.astype(np.float64)
            track = _KalmanTrack(
                track_id=self.next_id,
                class_name=detection.class_name,
                state=np.array([center[0], center[1], 0.0, 0.0]),
                covariance=np.eye(4, dtype=np.float64) * 3.0,
                last_timestamp_s=timestamp_s,
            )
            self.next_id += 1
            self.tracks.append(track)
            matched[index] = track

        self.tracks = [track for track in self.tracks
                       if track.missed <= self.max_missed]
        result = []
        for index, detection in enumerate(detections):
            track = matched[index]
            center = detection.center_world.copy()
            center[:2] = track.state[:2]
            result.append(replace(detection, track_id=track.track_id,
                                  center_world=center))
        return result


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _depth_for_box(box: np.ndarray, frame_shape: tuple[int, int],
                   depth: np.ndarray, object_height_m: float,
                   fy_frame: float) -> tuple[float, bool]:
    frame_h, frame_w = frame_shape
    depth_h, depth_w = depth.shape
    x1, y1, x2, y2 = map(float, box)
    box_w, box_h = x2 - x1, y2 - y1
    xa = max(0, int((x1 + 0.24 * box_w) * depth_w / frame_w))
    xb = min(depth_w, int((x2 - 0.24 * box_w) * depth_w / frame_w))
    ya = max(0, int((y1 + 0.24 * box_h) * depth_h / frame_h))
    yb = min(depth_h, int((y2 - 0.12 * box_h) * depth_h / frame_h))
    if xb > xa and yb > ya:
        patch = depth[ya:yb, xa:xb]
        valid = patch[np.isfinite(patch) & (patch > 0.7) & (patch < 78.0)]
        if valid.size >= 8:
            return float(np.percentile(valid, 35)), False
    # Mantém a caixa 2D mesmo quando o depth do objeto está ausente.
    estimate = object_height_m * fy_frame / max(box_h, 1.0)
    return float(np.clip(estimate, 1.0, 78.0)), True


def _project_detection(camera_name: str, class_name: str, confidence: float,
                       box: np.ndarray, frame: np.ndarray, depth: np.ndarray,
                       intrinsics: dict[str, float], rotation: np.ndarray,
                       translation: np.ndarray) -> TrackedDetection:
    frame_h, frame_w = frame.shape[:2]
    width_m, height_m, length_m = OBJECT_DIMENSIONS_M[class_name]
    intrinsic_w = float(intrinsics["width_px"])
    intrinsic_h = float(intrinsics["height_px"])
    fx = float(intrinsics["fx_px"]) * frame_w / intrinsic_w
    fy = float(intrinsics["fy_px"]) * frame_h / intrinsic_h
    cx = float(intrinsics["cx_px"]) * frame_w / intrinsic_w
    cy = float(intrinsics["cy_px"]) * frame_h / intrinsic_h
    distance, estimated = _depth_for_box(
        box, (frame_h, frame_w), depth, height_m, fy)

    u = float((box[0] + box[2]) * 0.5)
    v_bottom = float(np.clip(box[3], 0, frame_h - 1))
    ray_camera = np.array([(u - cx) / fx, (v_bottom - cy) / fy, 1.0],
                          dtype=np.float64)
    surface_world = rotation @ (ray_camera * distance) + translation
    ray_world = rotation @ ray_camera
    ray_world /= max(np.linalg.norm(ray_world), 1e-8)
    # O centro fica atrás da face visível; a altura parte do contato com o piso.
    center = surface_world + ray_world * min(length_m / 2.0, 2.5)
    center[2] = surface_world[2] + height_m / 2.0
    heading = rotation @ np.array([0.0, 0.0, 1.0])
    yaw = float(np.arctan2(-heading[0], heading[1]))
    if class_name in {"car", "truck", "bus"}:
        # Veículos seguem aproximadamente o eixo da via no quadro do ego.
        yaw = 0.0
    return TrackedDetection(
        camera_name=camera_name,
        track_id=0,
        class_name=class_name,
        confidence=confidence,
        box_xyxy=np.asarray(box, dtype=np.float32).copy(),
        center_world=center.astype(np.float32),
        half_sizes=np.array([width_m / 2.0, length_m / 2.0,
                             height_m / 2.0], dtype=np.float32),
        yaw=yaw,
        depth_m=distance,
        depth_estimated=estimated,
    )


class LiveDetector:
    """Executa YOLO uma vez por conjunto e rastreia cada câmera separadamente."""

    def __init__(self, model_path: str = "yolov8n.pt", device: str = "cuda",
                 imgsz: int = 640, conf: float = 0.25,
                 model: Any | None = None) -> None:
        self.model_path = model_path
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self._model = model
        self._trackers: dict[str, _CameraTracker] = {}

    def _get_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model

    def detect_batch(self, items: list[CameraItem]
                     ) -> dict[str, list[TrackedDetection]]:
        if not items:
            return {}
        names = [item[5] for item in items]
        if len(names) != len(set(names)):
            raise ValueError("Câmera repetida no mesmo conjunto")
        model = self._get_model()
        frames = [item[0] for item in items]
        predictions = model.predict(frames, conf=self.conf, imgsz=self.imgsz,
                                    device=self.device, verbose=False)
        if len(predictions) != len(items):
            raise RuntimeError("YOLO retornou quantidade de câmeras diferente")

        output: dict[str, list[TrackedDetection]] = {}
        for item, prediction in zip(items, predictions):
            frame, depth, intr, rotation, translation, camera_name, timestamp_s = item
            tracker = self._trackers.setdefault(camera_name, _CameraTracker())
            boxes = prediction.boxes
            if boxes is None:
                output[camera_name] = tracker.update([], timestamp_s)
                continue
            xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
            classes = _to_numpy(boxes.cls).reshape(-1)
            confidence = _to_numpy(boxes.conf).reshape(-1)
            observations = []
            for box, class_id, score in zip(xyxy, classes, confidence):
                class_name = str(model.names[int(class_id)]).lower()
                if class_name not in OBJECT_DIMENSIONS_M:
                    continue
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    continue
                observations.append(_project_detection(
                    camera_name, class_name, float(score), box, frame, depth,
                    intr, np.asarray(rotation, np.float64),
                    np.asarray(translation, np.float64)))
            output[camera_name] = tracker.update(observations, timestamp_s)
        return output

    def detect(self, frame: np.ndarray, depth: np.ndarray,
               intrinsics: dict[str, float], rotation: np.ndarray,
               translation: np.ndarray, camera_name: str,
               timestamp_s: float) -> list[TrackedDetection]:
        item: CameraItem = (frame, depth, intrinsics, rotation, translation,
                            camera_name, timestamp_s)
        return self.detect_batch([item])[camera_name]
