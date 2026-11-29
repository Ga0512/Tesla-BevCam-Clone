"""Demonstra histórico local causal sobre splats AV2 já reconstruídos.

O RRD de origem fornece os splats do quadro atual. Este programa não recalcula
DA2: acrescenta apenas observações passadas verificadas e objetos rastreados.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyarrow.feather as feather
import rerun as rr
from rerun.chunk import RrdReader
from scipy.spatial.transform import Rotation

from av2_visibility import make_depth_views
from dynamic_retention import DynamicObjectObservation, DynamicSplatMemory
from ego_car import log_ego_car
from multicam_av2 import AV2_TO_WORLD, Av2Calibration, save_blueprint
from refine_av2 import (_array, _colors, relative_pose, sky_dome_mesh,
                        static_samples)
from visual_cleanup import clean_high_splats, clean_splat_arrays
from visual_cross_check import filter_high_cross_camera
from visual_road import beautify_history_splats, beautify_road_splats


APP_ID = "BevTesla AV2 historico local"
OBJECT_CLASSES = {
    "REGULAR_VEHICLE": "car", "TRUCK": "truck",
    "PEDESTRIAN": "person", "BICYCLE": "motorcycle",
    "BICYCLIST": "motorcycle", "WHEELCHAIR": "person",
}


def annotations_by_time(rows: list[dict]) -> tuple[np.ndarray, dict[int, list[dict]]]:
    """Indexa anotações para consultar apenas observações já disponíveis."""
    indexed: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        indexed[int(row["timestamp_ns"])].append(row)
    return np.array(sorted(indexed), dtype=np.int64), indexed


def past_annotations(times: np.ndarray, indexed: dict[int, list[dict]],
                     stamp: int) -> list[dict]:
    position = int(np.searchsorted(times, stamp, side="right")) - 1
    if position < 0:
        return []
    return indexed[int(times[position])]


def _cloud_from_batch(batch, row: int) -> dict[str, np.ndarray]:
    return {
        "points": _array(batch, "GaussianSplats3D:centers", row, 3),
        "colors": _colors(batch, row),
        "scales": _array(batch, "GaussianSplats3D:scales", row, 3),
        "quats": _array(batch, "GaussianSplats3D:quaternions", row, 4),
    }


def cloud_frames(path: Path, cameras: list[str], frame_count: int):
    """Lê o RRD sequencialmente sem materializar a gravação inteira na RAM."""
    pending: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    wanted = set(cameras)
    for chunk in RrdReader(path).stream():
        if not chunk.entity_path.startswith("/world/splats/"):
            continue
        camera = chunk.entity_path.rsplit("/", 1)[-1]
        if camera not in wanted:
            continue
        batch = chunk.to_record_batch()
        if "frame" not in batch.schema.names:
            continue
        for row in range(batch.num_rows):
            index = batch.column("frame")[row].as_py()
            if index is None or index >= frame_count:
                continue
            clouds = pending.setdefault(int(index), {})
            clouds[camera] = _cloud_from_batch(batch, row)
            if len(clouds) == len(cameras):
                yield int(index), clouds
                del pending[int(index)]
                if int(index) == frame_count - 1:
                    return


def _log_splats(path: str, cloud: dict[str, np.ndarray]) -> None:
    rr.log(path, rr.GaussianSplats3D(
        centers=cloud["points"], colors=cloud["colors"],
        scales=cloud["scales"], quaternions=cloud["quats"]))


def ego_pose_global(calibration: Av2Calibration, stamp: int) -> np.ndarray:
    """Converte a pose AV2 para X direita, Y frente, Z cima."""
    rotation, translation = calibration.pose_at(stamp)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = AV2_TO_WORLD @ rotation @ AV2_TO_WORLD.T
    result[:3, 3] = AV2_TO_WORLD @ translation
    return result


def current_boxes(rows: list[dict], calibration: Av2Calibration,
                  stamp: int) -> list[tuple[dict, np.ndarray,
                                            np.ndarray, np.ndarray]]:
    """Alinha anotações passadas ao instante atual sem ler o futuro."""
    if not rows:
        return []
    old_stamp = int(rows[0]["timestamp_ns"])
    if stamp - old_stamp > 150_000_000:
        return []
    relative_rotation, relative_translation = relative_pose(
        calibration, old_stamp, stamp)
    result = []
    for row in rows:
        center_old = AV2_TO_WORLD @ np.array(
            [row["tx_m"], row["ty_m"], row["tz_m"]], np.float64)
        center = relative_rotation @ center_old + relative_translation
        if np.linalg.norm(center[:2]) > 55.0:
            continue
        half = np.array([row["length_m"], row["width_m"],
                         row["height_m"]], np.float64) / 2.0
        orientation_av2 = Rotation.from_quat([
            row["qx"], row["qy"], row["qz"], row["qw"]]).as_matrix()
        orientation = relative_rotation @ AV2_TO_WORLD @ orientation_av2
        result.append((row, center, half, orientation))
    return result


def dynamic_observations(
        boxes: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]],
        points: np.ndarray, colors: np.ndarray, scales: np.ndarray,
        quats: np.ndarray) -> list[DynamicObjectObservation]:
    """Guarda só objetos realmente amostrados nos splats deste quadro."""
    indices = np.arange(0, len(points), 4, dtype=np.int64)
    sampled = points[indices]
    observations = []
    for row, center, half, orientation in boxes:
        category = OBJECT_CLASSES.get(str(row["category"]))
        if category is None or np.linalg.norm(center[:2]) > 48.0:
            continue
        radius = float(np.linalg.norm(half) + 0.55)
        delta = sampled - center
        nearby = np.flatnonzero(np.sum(delta * delta, axis=1) < radius * radius)
        if not len(nearby):
            continue
        local = delta[nearby] @ orientation
        inside = ((np.abs(local[:, 0]) < half[0] + 0.35)
                  & (np.abs(local[:, 1]) < half[1] + 0.30)
                  & (local[:, 2] > -half[2] + 0.12)
                  & (local[:, 2] < half[2] + 0.20))
        selected = indices[nearby[inside]]
        if len(selected) < (12 if category == "person" else 24):
            continue
        heading = orientation[:, 0]
        yaw = float(np.arctan2(-heading[0], heading[1]))
        observations.append(DynamicObjectObservation(
            key=str(row["track_uuid"]), class_name=category,
            center_ego=center.astype(np.float32),
            half_sizes=np.array([half[1], half[0], half[2]], np.float32),
            yaw_ego=yaw,
            splat_centers_ego=points[selected],
            splat_colors=colors[selected], splat_scales=scales[selected],
            splat_quaternions=quats[selected],
            label=f"{category} {str(row['track_uuid'])[:6]} (AV2)"))
    return observations


def log_retained_objects(objects: list) -> tuple[int, int]:
    """Desenha apenas splats antigos de objetos momentaneamente ocultos."""
    if objects:
        rr.log("world/tracked_objects", rr.Boxes3D(
            centers=[item.center_ego for item in objects],
            half_sizes=[item.half_sizes for item in objects],
            quaternions=[[0.0, 0.0, np.sin(item.yaw_ego / 2),
                          np.cos(item.yaw_ego / 2)] for item in objects],
            labels=[item.label + (f" · visto há {item.age_s:.1f}s"
                                  if item.stale else "") for item in objects],
            colors=[[255, 170, 45, 220] if item.stale
                    else [35, 160, 255, 255] for item in objects],
            radii=rr.Radius.ui_points(1.2), fill_mode="MajorWireframe"))
    else:
        rr.log("world/tracked_objects", rr.Clear(recursive=False))
    stale = [item for item in objects
             if item.stale and len(item.splat_centers_ego)]
    if not stale:
        rr.log("world/retained_objects", rr.Clear(recursive=False))
        return 0, len(objects)
    points = np.concatenate([item.splat_centers_ego for item in stale])
    colors = np.concatenate([item.splat_colors for item in stale]).copy()
    scales = np.concatenate([item.splat_scales for item in stale])
    quats = np.concatenate([item.splat_quaternions for item in stale])
    offset = 0
    for item in stale:
        count = len(item.splat_centers_ego)
        colors[offset:offset + count, 3] = np.minimum(
            colors[offset:offset + count, 3],
            np.uint8(np.clip(210 - 60 * item.age_s, 80, 210)))
        offset += count
    rr.log("world/retained_objects", rr.GaussianSplats3D(
        centers=points, colors=colors, scales=scales,
        quaternions=quats))
    return len(points), len(objects)


def run(args: argparse.Namespace) -> None:
    from main import start_live_web_viewer
    from sparse_history import SparseHistory

    manifest = json.loads((args.input / "manifest.json").read_text(
        encoding="utf-8"))
    items = manifest["frames"][:args.max_frames]
    if not items:
        raise ValueError("Trecho AV2 vazio")
    cameras = manifest["cameras"]
    calibration = Av2Calibration(args.input)
    rows = feather.read_table(args.input / "annotations.feather").to_pylist()
    annotation_times, annotation_index = annotations_by_time(rows)
    history = SparseHistory(calibration, max_keyframes=args.history_frames,
                            interval_s=args.history_interval,
                            max_render_points=args.history_render_cap,
                            radius_m=args.trusted_depth_m)
    object_memory = DynamicSplatMemory(
        vehicle_ttl_s=args.vehicle_ttl,
        pedestrian_ttl_s=args.pedestrian_ttl,
        max_splats_per_object=args.object_splat_cap,
        max_total_splats=args.object_memory_cap)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    recording = args.output_dir / "reality.rrd"
    layout = args.output_dir / "viewer.rbl"
    app_id = APP_ID + (" visual" if args.visual_road else " bruto")
    if args.visual_cleanup:
        app_id += " sem fantasmas"
    if args.visual_cross_check:
        app_id += " conferencia entre cameras"
    if len(items) > 160:
        app_id += " GTA completo"
    save_blueprint(layout, app_id=app_id)
    first_path = args.input / items[0]["images"]["ring_front_center"]["path"]
    first = cv2.imread(str(first_path))
    if first is None:
        raise FileNotFoundError(first_path)
    top = cv2.cvtColor(first[:max(1, first.shape[0] // 4)],
                       cv2.COLOR_BGR2RGB)
    sky_rgb = np.median(top.reshape(-1, 3), axis=0)
    vertices, triangles, sky_colors = sky_dome_mesh(sky_rgb)

    rr.init(app_id)
    web_url = None
    if args.rrd_only:
        rr.save(str(recording))
    else:
        viewer = Path(sys.executable).with_name(
            "rerun.exe" if sys.platform == "win32" else "rerun")
        web_url, grpc_url = start_live_web_viewer(
            viewer, layout, server_memory_limit="8GiB")
        rr.set_sinks(rr.GrpcSink(grpc_url), rr.FileSink(str(recording)))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/sky", rr.Mesh3D(
        vertex_positions=vertices, triangle_indices=triangles,
        vertex_colors=sky_colors), static=True)
    log_ego_car(rr)

    started = time.monotonic()
    completed = 0
    visual_plane = None
    for index, clouds in cloud_frames(args.source_rrd, cameras, len(items)):
        frame_started = time.monotonic()
        item = items[index]
        stamp = int(item["timestamp_ns"])
        rr.set_time("frame", sequence=item["index"])
        rr.set_time("video", duration=item["time_s"])
        current_points = np.concatenate(
            [clouds[name]["points"] for name in cameras])
        current_colors = np.concatenate(
            [clouds[name]["colors"] for name in cameras])
        current_scales = np.concatenate(
            [clouds[name]["scales"] for name in cameras])
        current_quats = np.concatenate(
            [clouds[name]["quats"] for name in cameras])
        views = make_depth_views(item, clouds, calibration)
        views_ready = time.monotonic()

        rows_now = past_annotations(annotation_times, annotation_index, stamp)
        aligned_boxes = current_boxes(rows_now, calibration, stamp)
        boxes = [(AV2_TO_WORLD.T @ center, half,
                  AV2_TO_WORLD.T @ orientation)
                 for _, center, half, orientation in aligned_boxes]

        observed_objects = dynamic_observations(
            aligned_boxes, current_points, current_colors,
            current_scales, current_quats)
        remembered = object_memory.update(
            observed_objects, float(item["time_s"]),
            ego_pose_global(calibration, stamp))
        objects_ready = time.monotonic()

        recovered = history.visible_gaps(stamp, clouds, views)
        samples = static_samples(current_points, current_colors,
                                 current_scales, current_quats, boxes,
                                 current_colors[:, 3] >= 150)
        history.add(stamp, samples, dynamic_boxes_av2=boxes)
        history_ready = time.monotonic()

        if args.visual_cross_check:
            cross_clouds, removed_cross = filter_high_cross_camera(
                clouds, views, boxes)
        else:
            cross_clouds, removed_cross = clouds, 0
        if args.visual_cleanup:
            display_clouds, removed_current = clean_high_splats(cross_clouds)
            display_history, removed_history = clean_splat_arrays(
                *recovered, sixth_neighbor_m=0.45, second_neighbor_m=0.12)
        else:
            display_clouds, display_history = cross_clouds, recovered
            removed_current = removed_history = 0
        if args.visual_road:
            visual_clouds, visual_plane, road_count = beautify_road_splats(
                display_clouds, item, calibration, boxes, visual_plane)
            visual_history, road_history_count = beautify_history_splats(
                display_history, visual_plane if road_count else None)
        else:
            visual_clouds, visual_history = display_clouds, display_history
            road_count = road_history_count = 0
        visual_ready = time.monotonic()

        for camera in cameras:
            _log_splats(f"world/splats/{camera}", visual_clouds[camera])
            image_path = args.input / item["images"][camera]["path"]
            rr.log(f"camera/{camera}", rr.EncodedImage(
                contents=image_path.read_bytes(), media_type="image/jpeg"))
        if len(visual_history[0]):
            rr.log("world/observed_history", rr.GaussianSplats3D(
                centers=visual_history[0], colors=visual_history[1],
                scales=visual_history[2], quaternions=visual_history[3]))
        else:
            rr.log("world/observed_history", rr.Clear(recursive=False))
        retained_count, object_count = log_retained_objects(remembered)
        log_ready = time.monotonic()

        completed += 1
        if completed == 1 and web_url is not None:
            stream = rr.get_data_recording()
            if stream is not None:
                stream.flush(timeout_sec=20.0)
            print(f"Rerun: {web_url}", flush=True)
        if completed == 1 or completed % 10 == 0 or completed == len(items):
            elapsed = time.monotonic() - started
            print(f"quadro {completed}/{len(items)} | {item['time_s']:.2f}s "
                  f"| {len(recovered[0]):,} splats históricos "
                  f"| {history.stored_count:,} em memória "
                  f"| {road_count + road_history_count:,} piso visual "
                  f"| {removed_current + removed_history:,} fantasmas removidos "
                  f"| {removed_cross:,} conflitos entre cameras "
                  f"| {retained_count:,} splats de objetos retidos "
                  f"| {object_count} objetos "
                  f"| {completed/max(elapsed, 1e-6):.2f} conjunto/s",
                  flush=True)
            if args.profile:
                print(f"  vistas {views_ready-frame_started:.2f}s | "
                      f"objetos {objects_ready-views_ready:.2f}s | "
                      f"histórico {history_ready-objects_ready:.2f}s | "
                      f"visual {visual_ready-history_ready:.2f}s | "
                      f"Rerun {log_ready-visual_ready:.2f}s",
                      flush=True)

    if completed != len(items):
        raise RuntimeError(f"RRD continha {completed} dos {len(items)} quadros")
    stream = rr.get_data_recording()
    if stream is not None:
        stream.flush(timeout_sec=120.0)
    print(f"Concluído: {recording} | {web_url or 'sem viewer'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("datasets/av2_eight_full"))
    parser.add_argument("--source-rrd", type=Path,
                        default=Path("pointclouds/av2_full_fast/reality.rrd"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("pointclouds/av2_temporal"))
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Processa todos os quadros por padrão")
    parser.add_argument("--history-frames", type=int, default=8)
    parser.add_argument("--history-interval", type=float, default=0.30)
    parser.add_argument("--history-render-cap", type=int, default=50_000)
    parser.add_argument("--trusted-depth-m", type=float, default=35.0,
                        help="Raio conservador do histórico; DA2 pode retornar até 80 m")
    parser.add_argument("--vehicle-ttl", type=float, default=1.8)
    parser.add_argument("--pedestrian-ttl", type=float, default=1.0)
    parser.add_argument("--object-splat-cap", type=int, default=1_800)
    parser.add_argument("--object-memory-cap", type=int, default=120_000)
    parser.add_argument("--visual-road", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Acabamento visual do piso no Rerun; PLY/depth originais intactos")
    parser.add_argument("--visual-cleanup", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Remove splats altos isolados da visualização")
    parser.add_argument("--visual-cross-check", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Rejeita no render splats altos contraditos por câmera vizinha")
    parser.add_argument("--rrd-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if ((args.max_frames is not None and args.max_frames < 1)
            or args.history_frames < 1):
        parser.error("max-frames e history-frames devem ser >= 1")
    if args.history_interval <= 0 or args.history_render_cap < 1:
        parser.error("history-interval > 0 e history-render-cap >= 1")
    if not 5.0 <= args.trusted_depth_m <= 60.0:
        parser.error("trusted-depth-m deve ficar entre 5 e 60 m")
    if (args.vehicle_ttl <= 0 or args.pedestrian_ttl <= 0 or
            args.object_splat_cap < 1 or args.object_memory_cap < 1):
        parser.error("Limites de retenção de objetos devem ser positivos")
    run(args)


if __name__ == "__main__":
    main()
