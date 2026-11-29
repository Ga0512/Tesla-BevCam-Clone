"""Reproduz splats AV2 em um mapa causal de superfícies estáticas observadas."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.feather as feather
import rerun as rr
from rerun.chunk import RrdReader
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from av2_visibility import make_depth_views
from ego_car import log_ego_car
from multicam_av2 import Av2Calibration, save_blueprint
from refine_av2 import (_array, _colors, annotation_boxes,
                        estimate_near_ground, relative_pose,
                        sky_dome_mesh, static_samples)


@dataclass
class MapCell:
    point: np.ndarray
    color: np.ndarray
    scale: np.ndarray
    quat: np.ndarray
    count: int
    last_stamp: int


class RollingStaticMap:
    """Mantém observações estáticas em um referencial fixo da primeira pose."""

    def __init__(self, calibration: Av2Calibration, *, voxel_m: float = 0.5,
                 max_points: int = 160_000, interval_s: float = 0.25) -> None:
        self.calibration = calibration
        self.voxel_m = voxel_m
        self.max_points = max_points
        self.interval_ns = round(interval_s * 1e9)
        self.anchor_stamp: int | None = None
        self.last_update: int | None = None
        self.cells: dict[tuple[int, int, int], MapCell] = {}
        self.cached: tuple[np.ndarray, ...] | None = None

    def add(self, stamp: int, samples: tuple[np.ndarray, ...]) -> None:
        if self.anchor_stamp is None:
            self.anchor_stamp = stamp
        if (self.last_update is not None and
                stamp - self.last_update < self.interval_ns):
            return
        self.last_update = stamp
        points, colors, scales, quats = samples
        if not len(points):
            return
        rotation, translation = relative_pose(
            self.calibration, stamp, self.anchor_stamp)
        anchored = (points @ rotation.T + translation).astype(np.float32)
        anchor_quats = (Rotation.from_matrix(rotation)
                        * Rotation.from_quat(quats)).as_quat().astype(np.float32)
        voxels = np.floor(anchored / self.voxel_m).astype(np.int32)
        _, indices = np.unique(voxels, axis=0, return_index=True)
        for index in indices:
            key = tuple(int(value) for value in voxels[index])
            old = self.cells.get(key)
            if old is None:
                self.cells[key] = MapCell(
                    anchored[index].copy(), colors[index].copy(),
                    scales[index].copy(), anchor_quats[index].copy(), 1, stamp)
            elif np.linalg.norm(old.point - anchored[index]) < 0.60:
                # Observações repetidas confirmam a superfície; a média lenta
                # evita que uma previsão isolada do DA2 desloque o mapa.
                old.point = 0.8 * old.point + 0.2 * anchored[index]
                old.color[:3] = np.clip(
                    0.8 * old.color[:3] + 0.2 * colors[index, :3], 0, 255)
                old.scale = 0.8 * old.scale + 0.2 * scales[index]
                old.quat = anchor_quats[index].copy()
                old.count = min(old.count + 1, 255)
                old.last_stamp = stamp
        self._prune(stamp, translation)
        self.cached = None

    def _prune(self, stamp: int, ego_in_anchor: np.ndarray) -> None:
        # O mapa acompanha o veículo sem acumular a cidade inteira na memória.
        self.cells = {
            key: cell for key, cell in self.cells.items()
            if (stamp - cell.last_stamp < 12_000_000_000 and
                np.linalg.norm(cell.point[:2] - ego_in_anchor[:2]) < 72.0)
        }
        if len(self.cells) > self.max_points:
            preferred = sorted(
                self.cells.items(),
                key=lambda pair: (pair[1].count, pair[1].last_stamp),
                reverse=True)[:self.max_points]
            self.cells = dict(preferred)

    def _arrays(self) -> tuple[np.ndarray, ...]:
        if self.cached is None:
            values = list(self.cells.values())
            self.cached = (
                np.array([cell.point for cell in values], np.float32).reshape(-1, 3),
                np.array([cell.color for cell in values], np.uint8).reshape(-1, 4),
                np.array([cell.scale for cell in values], np.float32).reshape(-1, 3),
                np.array([cell.quat for cell in values], np.float32).reshape(-1, 4),
                np.array([cell.count for cell in values], np.uint8),
            )
        return self.cached

    def visible_gaps(self, stamp: int, current: np.ndarray,
                     views: dict) -> tuple[np.ndarray, np.ndarray,
                                           np.ndarray, np.ndarray]:
        empty = (np.empty((0, 3), np.float32),
                 np.empty((0, 4), np.uint8),
                 np.empty((0, 3), np.float32),
                 np.empty((0, 4), np.float32))
        if self.anchor_stamp is None or not self.cells or not len(current):
            return empty
        points, colors, scales, quats, counts = self._arrays()
        rotation, translation = relative_pose(
            self.calibration, self.anchor_stamp, stamp)
        transformed = (points @ rotation.T + translation).astype(np.float32)
        radius = np.linalg.norm(transformed[:, :2], axis=1)
        candidates = np.flatnonzero(radius < 55.0)
        if not len(candidates):
            return empty
        tree = cKDTree(current[::4])
        distance, _ = tree.query(transformed[candidates], k=1, workers=-1)
        keep = ((distance > 0.45) & (distance < 10.0)
                & ((distance < 2.6) | (counts[candidates] >= 2)))
        candidates = candidates[keep]
        if not len(candidates):
            return empty
        for view in views.values():
            keep = ~view.conflicts(transformed[candidates])
            candidates = candidates[keep]
            if not len(candidates):
                return empty
        voxels = np.floor(transformed[candidates] / 0.24).astype(np.int32)
        _, first = np.unique(voxels, axis=0, return_index=True)
        candidates = candidates[np.sort(first)[:70_000]]
        out_colors = colors[candidates].copy()
        out_colors[:, 3] = np.minimum(
            200, 95 + 25 * counts[candidates].astype(np.int16)).astype(np.uint8)
        out_quats = (Rotation.from_matrix(rotation)
                     * Rotation.from_quat(quats[candidates])).as_quat().astype(np.float32)
        return (transformed[candidates], out_colors,
                scales[candidates] * 0.90, out_quats)


def replay(args: argparse.Namespace) -> None:
    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["frames"][:args.max_frames]
    calibration = Av2Calibration(args.input)
    annotations = feather.read_table(args.input / "annotations.feather").to_pylist()
    static_map = RollingStaticMap(calibration)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recording = args.output_dir / "reality.rrd"
    save_blueprint(args.output_dir / "viewer.rbl",
                   app_id="BevTesla AV2 mapa temporal")
    first = cv2.imread(str(args.input / items[0]["images"]["ring_front_center"]["path"]))
    top = cv2.cvtColor(first[:first.shape[0] // 4], cv2.COLOR_BGR2RGB)
    sky = np.median(top.reshape(-1, 3), axis=0)
    vertices, triangles, sky_colors = sky_dome_mesh(sky)

    rr.init("BevTesla AV2 mapa temporal")
    rr.save(str(recording))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/sky", rr.Mesh3D(vertex_positions=vertices,
                                    triangle_indices=triangles,
                                    vertex_colors=sky_colors), static=True)
    log_ego_car(rr)
    started = time.monotonic()
    pending: dict[int, dict[str, dict]] = {}
    completed = 0
    for chunk in RrdReader(args.source_rrd).stream():
        if not chunk.entity_path.startswith("/world/splats/"):
            continue
        camera = chunk.entity_path.rsplit("/", 1)[-1]
        batch = chunk.to_record_batch()
        for row in range(batch.num_rows):
            index = batch.column("frame")[row].as_py()
            if index >= len(items):
                continue
            clouds = pending.setdefault(index, {})
            clouds[camera] = {
                "points": _array(batch, "GaussianSplats3D:centers", row, 3),
                "colors": _colors(batch, row),
                "scales": _array(batch, "GaussianSplats3D:scales", row, 3),
                "quats": _array(batch, "GaussianSplats3D:quaternions", row, 4),
            }
            if len(clouds) != len(manifest["cameras"]):
                continue
            item = items[index]
            rr.set_time("frame", sequence=index)
            rr.set_time("video", duration=item["time_s"])
            points = np.concatenate([cloud["points"] for cloud in clouds.values()])
            colors = np.concatenate([cloud["colors"] for cloud in clouds.values()])
            scales = np.concatenate([cloud["scales"] for cloud in clouds.values()])
            quats = np.concatenate([cloud["quats"] for cloud in clouds.values()])
            static_ok = colors[:, 3] >= 150
            clean_views = make_depth_views(item, {
                name: {"points": cloud["points"][cloud["colors"][:, 3] >= 150]}
                for name, cloud in clouds.items()}, calibration)
            stamp = item["timestamp_ns"]
            recovered = static_map.visible_gaps(stamp, points[static_ok],
                                                 clean_views)
            boxes = annotation_boxes(annotations, stamp)
            samples = static_samples(points, colors, scales, quats,
                                     boxes, static_ok)
            static_map.add(stamp, samples)
            for name, cloud in clouds.items():
                rr.log(f"world/splats/{name}", rr.GaussianSplats3D(
                    centers=cloud["points"], colors=cloud["colors"],
                    scales=cloud["scales"], quaternions=cloud["quats"]))
                image_path = args.input / item["images"][name]["path"]
                if not image_path.exists():
                    raise FileNotFoundError(image_path)
                rr.log(f"camera/{name}", rr.EncodedImage(
                    contents=image_path.read_bytes(), media_type="image/jpeg"))
            ground_points, ground_colors, ground_scales = estimate_near_ground(
                points[static_ok], colors[static_ok])
            if len(ground_points):
                rr.log("world/estimated_near_ground", rr.GaussianSplats3D(
                    centers=ground_points, colors=ground_colors,
                    scales=ground_scales))
            if len(recovered[0]):
                rr.log("world/observed_history", rr.GaussianSplats3D(
                    centers=recovered[0], colors=recovered[1],
                    scales=recovered[2], quaternions=recovered[3]))
            else:
                rr.log("world/observed_history", rr.Clear(recursive=False))
            completed += 1
            print(f"quadro {completed}/{len(items)} | vídeo {item['time_s']:.2f}s | "
                  f"{len(recovered[0]):,} recuperados | "
                  f"{len(static_map.cells):,} no mapa | "
                  f"{time.monotonic()-started:.1f}s", flush=True)
            del pending[index]
            if completed >= len(items):
                break
        if completed >= len(items):
            break
    if completed != len(items):
        raise RuntimeError(f"A origem contém só {completed} de {len(items)} quadros")
    stream = rr.get_data_recording()
    if stream is not None:
        stream.flush(timeout_sec=180.0)
    print(f"Concluído: {recording} ({items[-1]['time_s']:.2f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasets/av2_eight_full"))
    parser.add_argument("--source-rrd", type=Path,
                        default=Path("pointclouds/av2_eight_full/reality.rrd"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("pointclouds/av2_rolling"))
    parser.add_argument("--max-frames", type=int, default=221)
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("max-frames >= 1")
    replay(args)


if __name__ == "__main__":
    main()
