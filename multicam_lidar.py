"""Modo LiDAR leve: oito depths DA2, pontos XYZ e caixas 3D AV2 no Rerun."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyarrow.feather as feather
from scipy.spatial.transform import Rotation

from depth_lidar import depth_to_points_cuda, write_xyz_ply
from multicam_av2 import AV2_TO_WORLD, Av2Calibration, ego_hood_mask
from preprocess import sky_mask


def prepare_camera(root: Path, camera: str, info: dict, intr: dict,
                   cloud_width: int) -> tuple[np.ndarray, np.ndarray | None, Path]:
    """Lê RGB apenas para mascarar o céu; ele não entra na gravação."""
    source_w, source_h = int(intr["width_px"]), int(intr["height_px"])
    width = min(source_w, cloud_width)
    height = round(source_h * width / source_w)
    path = root / info["path"]
    mode = (cv2.IMREAD_REDUCED_COLOR_2 if width <= source_w // 2
            else cv2.IMREAD_COLOR)
    frame = cv2.imread(str(path), mode)
    if frame is None:
        raise FileNotFoundError(path)
    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    cache = (root / "depth_cache" / camera
             / f"{info['timestamp_ns']}_{width}x{height}.npy")
    depth = np.load(cache) if cache.exists() else None
    if depth is not None and depth.shape != (height, width):
        depth = None
    if depth is not None:
        depth = depth.copy()
        depth[sky_mask(small)] = np.nan
        depth[ego_hood_mask(camera, height, width)] = np.nan
    return small, depth, cache


def prepare_item(root: Path, item: dict, cameras: list[str],
                 calibration: Av2Calibration, cloud_width: int,
                 pool: ThreadPoolExecutor) -> list:
    return list(pool.map(
        lambda camera: prepare_camera(root, camera, item["images"][camera],
                                      calibration.intrinsics[camera], cloud_width),
        cameras))


def _vehicle_boxes(rows: list[dict]) -> tuple[list, list, list, list]:
    """Converte caixas anotadas AV2 para o referencial XYZ do viewer."""
    centers, halves, quats, labels = [], [], [], []
    for row in rows:
        category = str(row.get("category", "objeto")).upper()
        if not any(word in category for word in
                   ("VEHICLE", "BUS", "MOTOR", "TRUCK", "CAR")):
            continue
        center = np.array([row["tx_m"], row["ty_m"], row["tz_m"]],
                          dtype=np.float64)
        if np.linalg.norm(center[:2]) > 60.0:
            continue
        orientation = Rotation.from_quat([
            row["qx"], row["qy"], row["qz"], row["qw"]]).as_matrix()
        centers.append((AV2_TO_WORLD @ center).tolist())
        halves.append([row["length_m"] / 2, row["width_m"] / 2,
                       row["height_m"] / 2])
        quats.append(Rotation.from_matrix(
            AV2_TO_WORLD @ orientation).as_quat().tolist())
        identity = str(row.get("track_uuid", row.get("track_id", "")))[:8]
        labels.append(f"{category.lower()} {identity}".strip())
    return centers, halves, quats, labels


def make_blueprint():
    import rerun.blueprint as rrb

    return rrb.Blueprint(
        rrb.Spatial3DView(
            name="Depth LiDAR 360°", origin="/world",
            background=[34, 43, 54],
            line_grid=rrb.LineGrid3D(visible=False),
            eye_controls=rrb.EyeControls3D(
                position=(0.0, -6.0, 3.5),
                look_target=(0.0, 14.0, 0.0),
                eye_up=(0.0, 0.0, 1.0))),
        collapse_panels=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("datasets/av2_eight_full"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("pointclouds/av2_lidar_light"))
    parser.add_argument("--cloud-width", type=int, default=640)
    parser.add_argument("--pixel-stride", type=int, default=4)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--boxes", action=argparse.BooleanOptionalAction,
                        default=True, help="Mostra caixas e IDs das anotações AV2.")
    parser.add_argument("--first-ply", action=argparse.BooleanOptionalAction,
                        default=True, help="Exporta um PLY XYZ do primeiro instante.")
    parser.add_argument("--rrd", type=Path,
                        help="Grava sem abrir o viewer web.")
    args = parser.parse_args()
    if args.cloud_width < 128 or args.pixel_stride < 1 or args.start_frame < 0:
        parser.error("cloud-width >= 128, pixel-stride >= 1, start-frame >= 0")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("max-frames >= 1")

    import rerun as rr

    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["frames"][args.start_frame:]
    if args.max_frames is not None:
        items = items[:args.max_frames]
    if not items:
        parser.error("trecho sem quadros")
    cameras = manifest["cameras"]
    calibration = Av2Calibration(args.input)
    annotations = defaultdict(list)
    if args.boxes:
        for row in feather.read_table(args.input / "annotations.feather").to_pylist():
            annotations[row["timestamp_ns"]].append(row)
    annotation_times = np.array(sorted(annotations), np.int64)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    recording = args.rrd or args.output_dir / "reality.rrd"
    recording.parent.mkdir(parents=True, exist_ok=True)
    blueprint = args.output_dir / "viewer.rbl"
    make_blueprint().save("BevTesla AV2 LiDAR leve", blueprint)
    rr.init("BevTesla AV2 LiDAR leve")
    web_url = None
    if args.rrd is None:
        from main import start_live_web_viewer

        viewer = Path(sys.executable).with_name("rerun")
        web_url, grpc_url = start_live_web_viewer(viewer, blueprint)
        rr.set_sinks(rr.GrpcSink(grpc_url), rr.FileSink(str(recording)))
    else:
        rr.save(str(recording))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    estimator = None
    camera_pool = ThreadPoolExecutor(max_workers=min(8, len(cameras)))
    item_pool = ThreadPoolExecutor(max_workers=1)
    pending = item_pool.submit(prepare_item, args.input, items[0], cameras,
                               calibration, args.cloud_width, camera_pool)
    started = time.monotonic()
    for position, item in enumerate(items, 1):
        rr.set_time("frame", sequence=item["index"])
        rr.set_time("video", duration=item["time_s"])
        prepared = pending.result()
        if position < len(items):
            pending = item_pool.submit(prepare_item, args.input,
                                       items[position], cameras, calibration,
                                       args.cloud_width, camera_pool)
        all_points = []
        for camera, (frame, depth, cache) in zip(cameras, prepared):
            if depth is None:
                if estimator is None:
                    from main import DepthEstimator

                    print("Carregando DA2 na GPU...", flush=True)
                    estimator = DepthEstimator()
                depth = estimator.predict(frame, (frame.shape[1], frame.shape[0]))
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, depth)
                depth[sky_mask(frame)] = np.nan
                depth[ego_hood_mask(camera, *depth.shape)] = np.nan
            info = item["images"][camera]
            rotation, translation = calibration.camera_transform(
                camera, info["timestamp_ns"], item["timestamp_ns"])
            points = depth_to_points_cuda(
                depth, calibration.intrinsics[camera], rotation, translation,
                stride=args.pixel_stride)
            all_points.append(points)
            rr.log(f"world/depth_points/{camera}", rr.Points3D(
                positions=points, colors=[190, 215, 235, 235],
                radii=rr.Radius.ui_points(2.2)))
        if args.first_ply and position == 1:
            write_xyz_ply(args.output_dir / "first_depth_xyz.ply",
                          np.concatenate(all_points))
        box_count = 0
        if args.boxes and len(annotation_times):
            nearest = int(annotation_times[
                np.argmin(np.abs(annotation_times - item["timestamp_ns"]))])
            centers, halves, quats, labels = _vehicle_boxes(
                annotations[nearest])
            box_count = len(centers)
            if centers:
                rr.log("world/vehicle_annotations_3d", rr.Boxes3D(
                    centers=centers, half_sizes=halves,
                    quaternions=quats, labels=labels,
                    colors=[30, 160, 255, 255],
                    radii=rr.Radius.ui_points(1.5),
                    fill_mode="MajorWireframe"))
            else:
                rr.log("world/vehicle_annotations_3d",
                       rr.Clear(recursive=False))
        print(f"quadro {position}/{len(items)} | vídeo {item['time_s']:.2f}s | "
              f"{sum(map(len, all_points)):,} pontos XYZ | "
              f"{box_count} caixas 3D | "
              f"{time.monotonic()-started:.1f}s", flush=True)
    item_pool.shutdown(wait=True)
    camera_pool.shutdown(wait=True)
    stream = rr.get_data_recording()
    if stream is not None:
        stream.flush(timeout_sec=120.0)
    print(f"Concluído: {recording}", flush=True)
    if web_url:
        print(f"Link: {web_url}", flush=True)


if __name__ == "__main__":
    main()
