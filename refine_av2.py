"""Reproduz splats DA2 de oito câmeras com escala, céu e memória curta."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.feather as feather
from rerun.chunk import RrdReader
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from av2_visibility import cross_camera_conflicts, make_depth_views
from av2_scale import ground_scale, rescale_points
from av2_road import stabilize_road
from multicam_av2 import AV2_TO_WORLD, Av2Calibration, save_blueprint


def _array(batch, name: str, row: int, width: int) -> np.ndarray:
    return batch.column(name)[row].values.values.to_numpy().reshape(-1, width)


def _colors(batch, row: int) -> np.ndarray:
    packed = batch.column("GaussianSplats3D:colors")[row].values.to_numpy()
    return np.column_stack(((packed >> 24) & 255, (packed >> 16) & 255,
                            (packed >> 8) & 255, packed & 255)).astype(np.uint8)


def load_splats(path: Path) -> dict[int, dict[str, dict]]:
    frames: dict[int, dict[str, dict]] = defaultdict(dict)
    for chunk in RrdReader(path).store().stream():
        if not chunk.entity_path.startswith("/world/splats/"):
            continue
        camera = chunk.entity_path.rsplit("/", 1)[-1]
        batch = chunk.to_record_batch()
        for row in range(batch.num_rows):
            frame = batch.column("frame")[row].as_py()
            frames[frame][camera] = {
                "points": _array(batch, "GaussianSplats3D:centers", row, 3),
                "scales": _array(batch, "GaussianSplats3D:scales", row, 3),
                "quats": _array(batch, "GaussianSplats3D:quaternions", row, 4),
                "colors": _colors(batch, row),
            }
    return frames


def sky_dome_mesh(sky_rgb: np.ndarray, radius: float = 110.0,
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    azimuths = np.linspace(0, 2 * np.pi, 65)
    elevations = np.linspace(-np.pi / 2, np.pi / 2, 33)
    vertices, colors = [], []
    sky = sky_rgb.astype(np.float64)
    horizon = np.clip(0.78 * sky + 0.22 * np.array([220, 226, 232]), 0, 255)
    ground = np.array([48.0, 55.0, 60.0])
    for elevation in elevations:
        for azimuth in azimuths:
            vertices.append([radius * np.cos(elevation) * np.sin(azimuth),
                             radius * np.cos(elevation) * np.cos(azimuth),
                             radius * np.sin(elevation)])
            if elevation >= 0:
                blend = np.sin(elevation) ** 0.7
                color = (1 - blend) * horizon + blend * sky
            else:
                blend = np.clip(-elevation / 0.14, 0, 1)
                color = (1 - blend) * horizon + blend * ground
            colors.append(np.clip(color, 0, 255))
    triangles = []
    columns = len(azimuths)
    for row in range(len(elevations) - 1):
        for col in range(columns - 1):
            a = row * columns + col
            b = a + 1
            c = a + columns
            d = c + 1
            triangles.extend(([a, b, c], [b, d, c]))
    return (np.asarray(vertices, np.float32),
            np.asarray(triangles, np.uint32),
            np.asarray(colors, np.uint8))


def estimate_near_ground(points: np.ndarray, colors: np.ndarray,
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    near = ((np.abs(points[:, 0]) < 8) & (points[:, 1] > -12)
            & (points[:, 1] < 18) & (np.abs(points[:, 2]) < 0.35))
    road = points[near]
    road_colors = colors[near, :3]
    if len(road) < 100:
        return (np.empty((0, 3), np.float32),
                np.empty((0, 4), np.uint8),
                np.empty((0, 3), np.float32))
    tree = cKDTree(road[:, :2])
    gx, gy = np.meshgrid(np.arange(-2.4, 2.41, 0.12),
                         np.arange(-3.4, 6.01, 0.12))
    xy = np.column_stack((gx.ravel(), gy.ravel()))
    distances, indices = tree.query(xy, k=4, workers=-1)
    # Preenche apenas lacunas pequenas sustentadas por piso observado.
    keep = (distances[:, 0] > 0.17) & (distances[:, 0] < 0.5)
    if not np.any(keep):
        return (np.empty((0, 3), np.float32),
                np.empty((0, 4), np.uint8),
                np.empty((0, 3), np.float32))
    weights = 1.0 / np.maximum(distances[keep], 0.1) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    rgb = np.sum(road_colors[indices[keep]] * weights[:, :, None], axis=1)
    z = np.sum(road[indices[keep], 2] * weights, axis=1)
    centers = np.column_stack((xy[keep], np.clip(z, -0.15, 0.15) + 0.015))
    rgba = np.column_stack((np.clip(rgb, 0, 255).astype(np.uint8),
                            np.full(len(centers), 215, np.uint8)))
    scales = np.tile([0.13, 0.13, 0.025], (len(centers), 1)).astype(np.float32)
    return centers.astype(np.float32), rgba, scales


def relative_pose(calibration: Av2Calibration, old_stamp: int,
                  current_stamp: int) -> tuple[np.ndarray, np.ndarray]:
    old_rotation, old_translation = calibration.pose_at(old_stamp)
    current_rotation, current_translation = calibration.pose_at(current_stamp)
    rotation = AV2_TO_WORLD @ current_rotation.T @ old_rotation @ AV2_TO_WORLD.T
    translation = AV2_TO_WORLD @ current_rotation.T @ (old_translation
                                                        - current_translation)
    return rotation, translation


def annotation_boxes(rows: list[dict], timestamp_ns: int,
                     ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    times = np.array(sorted({row["timestamp_ns"] for row in rows}), np.int64)
    nearest = int(times[np.argmin(np.abs(times - timestamp_ns))])
    boxes = []
    for row in rows:
        if row["timestamp_ns"] != nearest:
            continue
        center = np.array([row["tx_m"], row["ty_m"], row["tz_m"]])
        if np.linalg.norm(center[:2]) > 55:
            continue
        half = np.array([row["length_m"], row["width_m"],
                         row["height_m"]]) / 2
        orientation = Rotation.from_quat([
            row["qx"], row["qy"], row["qz"], row["qw"]]).as_matrix()
        boxes.append((center, half, orientation))
    return boxes


def static_samples(points: np.ndarray, colors: np.ndarray,
                   scales: np.ndarray, quats: np.ndarray,
                   boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                   static_ok: np.ndarray | None = None,
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(0, len(points), 8)
    sample = points[indices]
    in_av2 = sample @ AV2_TO_WORLD
    keep = np.ones(len(sample), bool)
    if static_ok is not None:
        keep &= static_ok[indices]
    for center, half, orientation in boxes:
        close = np.all(np.abs(in_av2 - center) <= np.max(half) + 1.0, axis=1)
        if not np.any(close):
            continue
        local = (in_av2[close] - center) @ orientation
        inside = np.all(np.abs(local) < half + [0.65, 0.65, 0.4], axis=1)
        keep[np.flatnonzero(close)[inside]] = False
    return sample[keep], colors[indices][keep], scales[indices][keep], quats[indices][keep]


def history_splats(history: deque, current_points: np.ndarray,
                   current_stamp: int, calibration: Av2Calibration,
                   views: dict | None = None,
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not history:
        empty = np.empty((0, 3), np.float32)
        return empty, np.empty((0, 4), np.uint8), empty, np.empty((0, 4), np.float32)
    tree = cKDTree(current_points[::2])
    all_points, all_colors, all_scales, all_quats = [], [], [], []
    for stamp, points, colors, scales, quats in reversed(history):
        rotation, translation = relative_pose(calibration, stamp, current_stamp)
        transformed = (points @ rotation.T + translation).astype(np.float32)
        radius = np.linalg.norm(transformed[:, :2], axis=1)
        distance, _ = tree.query(transformed, k=1, workers=-1)
        keep = (distance > 0.50) & (distance < 2.6) & (radius < 48)
        if views is not None and np.any(keep):
            candidates = np.flatnonzero(keep)
            contradictions = np.zeros(len(candidates), bool)
            for view in views.values():
                contradictions |= view.conflicts(transformed[candidates])
            keep[candidates[contradictions]] = False
        if not np.any(keep):
            continue
        all_points.append(transformed[keep])
        faded = colors[keep].copy()
        age_s = (current_stamp - stamp) / 1e9
        faded[:, 3] = np.uint8(np.clip(155 - 18 * age_s, 80, 155))
        all_colors.append(faded)
        all_scales.append(scales[keep] * 0.90)
        relative_quaternion = Rotation.from_matrix(rotation)
        all_quats.append((relative_quaternion
                          * Rotation.from_quat(quats[keep])).as_quat().astype(np.float32))
    if not all_points:
        empty = np.empty((0, 3), np.float32)
        return empty, np.empty((0, 4), np.uint8), empty, np.empty((0, 4), np.float32)
    points = np.concatenate(all_points)
    colors = np.concatenate(all_colors)
    scales = np.concatenate(all_scales)
    quats = np.concatenate(all_quats)
    voxels = np.floor(points / 0.24).astype(np.int32)
    _, first = np.unique(voxels, axis=0, return_index=True)
    selected = np.sort(first)[:60000]
    return points[selected], colors[selected], scales[selected], quats[selected]


@dataclass
class RefinedFrame:
    clouds: dict[str, dict]
    current_count: int
    ground: tuple[np.ndarray, np.ndarray, np.ndarray]
    history: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    scales: list[tuple[str, float, float, int]]
    conflict_count: int = 0
    road_count: int = 0


class Av2Refiner:
    """Corrige cada instante usando apenas o presente e o passado."""

    def __init__(self, calibration: Av2Calibration, annotations: list[dict],
                 history_frames: int = 8,
                 history_interval_s: float = 0.35,
                 stabilize_road_geometry: bool = False) -> None:
        self.calibration = calibration
        self.annotations = annotations
        self.scale_state: dict[str, float] = {}
        self.history: deque = deque(maxlen=max(0, history_frames))
        self.history_interval_ns = round(history_interval_s * 1e9)
        self.stabilize_road_geometry = stabilize_road_geometry
        self.road_plane: np.ndarray | None = None

    def process(self, item: dict, raw_clouds: dict[str, dict]) -> RefinedFrame:
        clouds = {}
        scale_stats = []
        boxes = annotation_boxes(self.annotations, item["timestamp_ns"])
        for camera, raw in raw_clouds.items():
            info = item["images"][camera]
            rotation, translation = self.calibration.camera_transform(
                camera, info["timestamp_ns"], item["timestamp_ns"])
            intr = self.calibration.intrinsics[camera]
            local_scale, count, road_z = ground_scale(
                raw["points"], rotation, translation, intr,
                (intr["width_px"], intr["height_px"]))
            previous = self.scale_state.get(camera, local_scale)
            if count < 100:
                local_scale = previous
            bounded = float(np.clip(local_scale, previous - 0.05, previous + 0.05))
            scale = 0.78 * previous + 0.22 * bounded
            self.scale_state[camera] = scale
            clouds[camera] = {
                "points": rescale_points(raw["points"], translation, scale),
                "colors": raw["colors"].copy(),
                "scales": raw["scales"] * scale,
                "quats": raw["quats"],
            }
            scale_stats.append((camera, scale, road_z, count))

        road_count = 0
        if self.stabilize_road_geometry:
            self.road_plane, road_count = stabilize_road(
                clouds, item, self.calibration, boxes, self.road_plane)

        front = clouds["ring_front_center"]
        stereo = clouds["stereo_front_left"]
        distance, nearest = cKDTree(front["points"]).query(
            stereo["points"], k=1, workers=-1)
        agree = distance < 0.38
        stereo["points"] = stereo["points"][agree]
        stereo["scales"] = stereo["scales"][agree]
        stereo["quats"] = stereo["quats"][agree]
        stereo["colors"] = front["colors"][nearest[agree]].copy()
        stereo["colors"][:, 3] = 185

        views = make_depth_views(item, clouds, self.calibration)
        contradictions = cross_camera_conflicts(clouds, views)
        conflict_count = sum(int(np.count_nonzero(bad))
                             for bad in contradictions.values())
        for camera, bad in contradictions.items():
            clouds[camera]["static_ok"] = ~bad
            if np.any(bad):
                clouds[camera]["colors"][bad, 3] = 105

        combined_points = np.concatenate([cloud["points"] for cloud in clouds.values()])
        combined_colors = np.concatenate([cloud["colors"] for cloud in clouds.values()])
        combined_scales = np.concatenate([cloud["scales"] for cloud in clouds.values()])
        combined_quats = np.concatenate([cloud["quats"] for cloud in clouds.values()])
        combined_static_ok = np.concatenate([
            cloud["static_ok"] for cloud in clouds.values()])
        ground = estimate_near_ground(
            combined_points[combined_static_ok],
            combined_colors[combined_static_ok])
        observed = history_splats(
            self.history, combined_points[combined_static_ok],
            item["timestamp_ns"], self.calibration, views)
        samples = static_samples(combined_points, combined_colors,
                                 combined_scales, combined_quats, boxes,
                                 combined_static_ok)
        if (self.history.maxlen and
                (not self.history or item["timestamp_ns"] - self.history[-1][0]
                 >= self.history_interval_ns)):
            self.history.append((item["timestamp_ns"], *samples))
        return RefinedFrame(clouds, len(combined_points), ground,
                            observed, scale_stats, conflict_count, road_count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasets/av2_eight"))
    parser.add_argument("--source-rrd", type=Path,
                        default=Path("pointclouds/av2_eight/reality.rrd"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("pointclouds/av2_eight_refined"))
    parser.add_argument("--max-frames", type=int, default=21)
    parser.add_argument("--history-frames", type=int, default=3)
    parser.add_argument("--rrd", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("TORCHINDUCTOR_CUTLASS_DIR", "/tmp")
    import rerun as rr
    from main import start_live_web_viewer

    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    calibration = Av2Calibration(args.input)
    annotations = feather.read_table(args.input / "annotations.feather").to_pylist()
    print("Lendo splats DA2 já calculados...", flush=True)
    frames = load_splats(args.source_rrd)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    first_image = cv2.imread(str(args.input / manifest["frames"][0]["images"]["ring_front_center"]["path"]))
    top_rgb = cv2.cvtColor(first_image[:first_image.shape[0] // 4],
                           cv2.COLOR_BGR2RGB)
    sky_rgb = np.median(top_rgb.reshape(-1, 3), axis=0)
    sky_vertices, sky_triangles, sky_colors = sky_dome_mesh(sky_rgb)

    rr.init("BevTesla AV2 refined")
    recording = args.rrd or args.output_dir / "reality.rrd"
    web_url = None
    if args.rrd is None:
        blueprint = args.output_dir / "viewer.rbl"
        save_blueprint(blueprint, app_id="BevTesla AV2 refined")
        viewer = Path(sys.executable).with_name("rerun")
        web_url, grpc_url = start_live_web_viewer(viewer, blueprint)
        rr.set_sinks(rr.GrpcSink(grpc_url), rr.FileSink(str(recording)))
    else:
        rr.save(str(recording))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/sky", rr.Mesh3D(
        vertex_positions=sky_vertices, triangle_indices=sky_triangles,
        vertex_colors=sky_colors), static=True)

    refiner = Av2Refiner(calibration, annotations, args.history_frames)
    started = time.monotonic()
    for item in manifest["frames"][:args.max_frames]:
        index = item["index"]
        rr.set_time("frame", sequence=index)
        rr.set_time("video", duration=item["time_s"])
        result = refiner.process(item, frames[index])
        for camera, scale, road_z, count in result.scales:
            if index == 0:
                print(f"  {camera}: escala {scale:.3f}, piso {road_z:.2f} m, "
                      f"{count} amostras", flush=True)
        for camera, cloud in result.clouds.items():
            rr.log(f"world/splats/{camera}", rr.GaussianSplats3D(
                centers=cloud["points"], scales=cloud["scales"],
                quaternions=cloud["quats"], colors=cloud["colors"]))
            frame = cv2.imread(str(args.input / item["images"][camera]["path"]))
            rr.log(f"camera/{camera}",
                   rr.Image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).compress(83))

        ground_points, ground_colors, ground_scales = result.ground
        if len(ground_points):
            rr.log("world/estimated_near_ground", rr.GaussianSplats3D(
                centers=ground_points, scales=ground_scales,
                colors=ground_colors))

        old_points, old_colors, old_scales, old_quats = result.history
        if len(old_points):
            rr.log("world/observed_history", rr.GaussianSplats3D(
                centers=old_points, scales=old_scales,
                quaternions=old_quats, colors=old_colors))
        else:
            rr.log("world/observed_history", rr.Clear(recursive=False))

        if index == 0 and web_url is not None:
            stream = rr.get_data_recording()
            if stream is not None:
                stream.flush(timeout_sec=10.0)
            print(f"Rerun refinado: {web_url}", flush=True)
        print(f"instante {index:02d}: {result.current_count:,} atuais + "
              f"{len(old_points):,} anteriores + {len(ground_points):,} piso estimado "
              f"em {time.monotonic()-started:.1f} s", flush=True)
    stream = rr.get_data_recording()
    if stream is not None:
        stream.flush(timeout_sec=30.0)
    print(f"Concluído: {recording}", flush=True)
    if web_url is not None:
        print(f"Link: {web_url}", flush=True)


if __name__ == "__main__":
    main()
