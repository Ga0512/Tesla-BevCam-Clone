"""Reconstrói oito câmeras calibradas do Argoverse 2 no Rerun."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.feather as feather
from scipy.spatial.transform import Rotation, Slerp

from preprocess import sky_mask


# Argoverse: X frente, Y esquerda, Z cima. Projeto: X direita, Y frente, Z cima.
AV2_TO_WORLD = np.array([[0.0, -1.0, 0.0],
                         [1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0]], dtype=np.float64)


def ego_hood_mask(camera: str, height: int, width: int) -> np.ndarray:
    """Recorta o capô fixo das câmeras do veículo AV2 sem cortar as laterais."""
    profiles = {
        "ring_front_center": (0.88, 0.08),
        "ring_rear_left": (0.85, 0.08),
        "ring_rear_right": (0.86, 0.08),
        "stereo_front_left": (0.86, 0.08),
    }
    if camera not in profiles:
        return np.zeros((height, width), bool)
    center, edge = profiles[camera]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    first_hood_row = height * (center + edge * np.abs(x) ** 1.5)
    return np.arange(height)[:, None] >= first_hood_row[None, :]


def read_rows(path: Path) -> list[dict]:
    return feather.read_table(path).to_pylist()


def rotation_from_row(row: dict) -> Rotation:
    return Rotation.from_quat([row["qx"], row["qy"], row["qz"], row["qw"]])


class Av2Calibration:
    def __init__(self, root: Path) -> None:
        self.intrinsics = {row["sensor_name"]: row for row in
                           read_rows(root / "calibration/intrinsics.feather")}
        self.extrinsics = {row["sensor_name"]: row for row in
                           read_rows(root / "calibration/egovehicle_SE3_sensor.feather")}
        poses = read_rows(root / "city_SE3_egovehicle.feather")
        self.pose_times = np.array([row["timestamp_ns"] for row in poses], np.int64)
        self.poses = poses
        self.pose_seconds = (self.pose_times - self.pose_times[0]) * 1e-9
        self.pose_positions = np.array([
            [row["tx_m"], row["ty_m"], row["tz_m"]] for row in poses],
            np.float64)
        self.pose_rotations = Slerp(
            self.pose_seconds,
            Rotation.from_quat([[row["qx"], row["qy"], row["qz"], row["qw"]]
                                for row in poses]))

    def nearest_pose(self, timestamp_ns: int) -> dict:
        index = int(np.searchsorted(self.pose_times, timestamp_ns))
        index = min(index, len(self.poses) - 1)
        if index and (abs(self.pose_times[index - 1] - timestamp_ns)
                      < abs(self.pose_times[index] - timestamp_ns)):
            index -= 1
        return self.poses[index]

    def pose_at(self, timestamp_ns: int) -> tuple[np.ndarray, np.ndarray]:
        # As oito câmeras disparam em instantes diferentes; interpola a pose.
        seconds = float(np.clip((timestamp_ns - self.pose_times[0]) * 1e-9,
                                self.pose_seconds[0], self.pose_seconds[-1]))
        index = min(int(np.searchsorted(self.pose_seconds, seconds)),
                    len(self.pose_seconds) - 1)
        if index == 0:
            translation = self.pose_positions[0]
        else:
            before, after = self.pose_seconds[index - 1:index + 1]
            fraction = (seconds - before) / (after - before)
            translation = ((1.0 - fraction) * self.pose_positions[index - 1]
                           + fraction * self.pose_positions[index])
        return self.pose_rotations([seconds]).as_matrix()[0], translation

    def camera_transform(self, camera: str, image_timestamp_ns: int,
                         anchor_timestamp_ns: int) -> tuple[np.ndarray, np.ndarray]:
        sensor = self.extrinsics[camera]
        image_rotation, image_translation = self.pose_at(image_timestamp_ns)
        anchor_rotation, anchor_translation = self.pose_at(anchor_timestamp_ns)
        sensor_rotation = rotation_from_row(sensor).as_matrix()
        sensor_translation = np.array([sensor["tx_m"], sensor["ty_m"],
                                       sensor["tz_m"]], np.float64)
        relative_rotation = anchor_rotation.T @ image_rotation
        relative_translation = anchor_rotation.T @ (image_translation
                                                     - anchor_translation)
        rotation = AV2_TO_WORLD @ relative_rotation @ sensor_rotation
        translation = AV2_TO_WORLD @ (relative_rotation @ sensor_translation
                                      + relative_translation)
        return rotation, translation


def make_camera_splats(frame: np.ndarray, depth: np.ndarray, intrinsics: dict,
                       rotation: np.ndarray, translation: np.ndarray,
                       stride: int = 2,
                       max_depth_m: float = 60.0,
                       scale_multiplier: float = 0.86,
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = depth.shape
    source_w, source_h = intrinsics["width_px"], intrinsics["height_px"]
    fx = intrinsics["fx_px"] * w / source_w
    fy = intrinsics["fy_px"] * h / source_h
    cx = intrinsics["cx_px"] * w / source_w
    cy = intrinsics["cy_px"] * h / source_h
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    sampled_depth = depth[::stride, ::stride]
    valid = (np.isfinite(sampled_depth) & (sampled_depth > 0.7)
             & (sampled_depth < max_depth_m))
    d = sampled_depth.astype(np.float32)
    support = np.zeros(d.shape, np.uint8)
    tolerance = np.maximum(0.18, 0.03 * d)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor_depth = np.roll(d, (dy, dx), axis=(0, 1))
            neighbor_valid = np.roll(valid, (dy, dx), axis=(0, 1))
            compatible = neighbor_valid & (np.abs(neighbor_depth - d) < tolerance)
            if dy > 0:
                compatible[:dy] = False
            elif dy < 0:
                compatible[dy:] = False
            if dx > 0:
                compatible[:, :dx] = False
            elif dx < 0:
                compatible[:, dx:] = False
            support += compatible
    valid &= support >= 2
    local = np.stack(((xx - cx) * d / fx,
                      (yy - cy) * d / fy, d), axis=-1).astype(np.float32)
    points = (local[valid] @ rotation.T + translation).astype(np.float32)
    sampled_bgr = frame[::stride, ::stride]
    rgb = cv2.cvtColor(sampled_bgr, cv2.COLOR_BGR2RGB)[valid]
    rgba = np.column_stack((rgb, np.full(len(rgb), 248, np.uint8)))
    bgr16 = sampled_bgr.astype(np.int16)
    contrast = np.zeros(d.shape, np.float32)
    for axis in (0, 1):
        for shift in (-1, 1):
            difference = np.max(np.abs(bgr16 - np.roll(bgr16, shift, axis)), axis=2)
            edge = [slice(None), slice(None)]
            edge[axis] = 0 if shift == 1 else -1
            difference[tuple(edge)] = 0
            contrast = np.maximum(contrast, difference)
    detail_factor = 1.0 - 0.18 * np.clip((contrast - 18.0) / 72.0, 0, 1)
    footprint = d[valid] * stride * scale_multiplier * detail_factor[valid] / min(fx, fy)
    radius = np.clip(footprint, 0.018, 0.35).astype(np.float32)
    scales = np.column_stack((radius, radius, radius * 0.25))
    # Nas bordas sem vizinhos confiáveis, mantém o splat voltado para a câmera.
    quaternion = Rotation.from_matrix(rotation).as_quat().astype(np.float32)
    quaternions = np.broadcast_to(quaternion, (len(points), 4)).copy()

    def tangent(axis: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        next_xyz = np.roll(local, -1, axis=axis)
        prev_xyz = np.roll(local, 1, axis=axis)
        next_depth = np.roll(d, -1, axis=axis)
        prev_depth = np.roll(d, 1, axis=axis)
        next_valid = np.roll(valid, -1, axis=axis)
        prev_valid = np.roll(valid, 1, axis=axis)
        tolerance = np.maximum(0.18, 0.03 * d)
        next_ok = (valid & next_valid
                   & (np.abs(next_depth - d) < tolerance))
        prev_ok = (valid & prev_valid
                   & (np.abs(prev_depth - d) < tolerance))
        edge = [slice(None), slice(None)]
        edge[axis] = -1
        next_ok[tuple(edge)] = False
        edge[axis] = 0
        prev_ok[tuple(edge)] = False
        forward = next_xyz - local
        backward = local - prev_xyz
        both = next_ok & prev_ok
        direction = np.where(both[..., None], 0.5 * (forward + backward),
                             np.where(next_ok[..., None], forward, backward))
        return direction, next_ok | prev_ok, both

    tx, x_ok, x_both = tangent(1)
    ty, y_ok, y_both = tangent(0)
    sx = np.linalg.norm(tx, axis=-1)
    ty_length = np.linalg.norm(ty, axis=-1)
    ex = tx / np.maximum(sx[..., None], 1e-6)
    normal = np.cross(ex, ty)
    sy = np.linalg.norm(normal, axis=-1)
    footprint_x = d * stride / fx
    footprint_y = d * stride / fy
    surface_ok = (valid & x_ok & y_ok & (sx > 0.015) & (sy > 0.015)
                  & (sx < 2.2 * footprint_x)
                  & (ty_length < 2.2 * footprint_y))
    if np.any(surface_ok):
        normal /= np.maximum(sy[..., None], 1e-6)
        ey = np.cross(normal, ex)
        basis = np.stack((ex[surface_ok], ey[surface_ok],
                          normal[surface_ok]), axis=-1)
        world_basis = rotation @ basis
        surface_quats = Rotation.from_matrix(world_basis).as_quat().astype(np.float32)
        selected = surface_ok[valid]
        quaternions[selected] = surface_quats
        edge_factor = np.where(x_both & y_both, 1.0, 0.85)
        adaptive = (scale_multiplier * detail_factor[surface_ok]
                    * edge_factor[surface_ok])
        surface_scales = np.column_stack((
            np.clip(sx[surface_ok] * adaptive, 0.018, 0.75),
            np.clip(sy[surface_ok] * adaptive, 0.018, 0.75),
            np.clip(np.minimum(sx[surface_ok], sy[surface_ok]) * 0.055,
                    0.008, 0.045))).astype(np.float32)
        scales[selected] = surface_scales
    return points, rgba, scales, quaternions


def make_blueprint():
    import rerun.blueprint as rrb

    # Mantém a cena como vista principal e organiza as oito câmeras em mosaico.
    cameras = (
        ("Frente esquerda", "ring_front_left"),
        ("Frente", "ring_front_center"),
        ("Frente direita", "ring_front_right"),
        ("Estéreo frontal", "stereo_front_left"),
        ("Lateral esquerda", "ring_side_left"),
        ("Lateral direita", "ring_side_right"),
        ("Traseira esquerda", "ring_rear_left"),
        ("Traseira direita", "ring_rear_right"),
    )
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="Reality View 360°", origin="/world",
                background=[42, 50, 60],
                line_grid=rrb.LineGrid3D(visible=False),
                eye_controls=rrb.EyeControls3D(
                    position=(0.0, -8.0, 4.2),
                    look_target=(0.0, 14.0, 0.0),
                    eye_up=(0.0, 0.0, 1.0))),
            rrb.Grid(
                *(rrb.Spatial2DView(name=name, origin=f"/camera/{camera}")
                  for name, camera in cameras),
                grid_columns=2,
                name="Oito câmeras"),
            column_shares=[2.0, 1.0]),
        collapse_panels=True)


def save_blueprint(path: Path, app_id: str = "BevTesla AV2 oito câmeras") -> None:
    blueprint = make_blueprint()
    path.parent.mkdir(parents=True, exist_ok=True)
    blueprint.save(app_id, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasets/av2_eight"))
    parser.add_argument("--output-dir", type=Path, default=Path("pointclouds/av2_eight"))
    parser.add_argument("--cloud-width", type=int, default=640)
    parser.add_argument("--pixel-stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=21)
    parser.add_argument("--rrd", type=Path)
    args = parser.parse_args()
    if args.cloud_width < 128 or args.pixel_stride < 1 or args.max_frames < 1:
        parser.error("cloud-width >=128, pixel-stride >=1, max-frames >=1")

    os.environ.setdefault("TORCHINDUCTOR_CUTLASS_DIR", "/tmp")
    import rerun as rr
    from main import DepthEstimator, start_live_web_viewer

    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    calibration = Av2Calibration(args.input)
    cameras = manifest["cameras"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Carregando DA2 para oito câmeras...", flush=True)
    estimator = DepthEstimator()

    rr.init("BevTesla AV2 oito câmeras")
    recording = args.rrd or args.output_dir / "reality.rrd"
    web_url = None
    if args.rrd is None:
        blueprint = args.output_dir / "viewer.rbl"
        save_blueprint(blueprint)
        viewer = Path(sys.executable).with_name("rerun")
        web_url, grpc_url = start_live_web_viewer(viewer, blueprint)
        rr.set_sinks(rr.GrpcSink(grpc_url), rr.FileSink(str(recording)))
    else:
        rr.save(str(recording))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    started = time.monotonic()
    for item in manifest["frames"][:args.max_frames]:
        rr.set_time("frame", sequence=item["index"])
        rr.set_time("video", duration=item["time_s"])
        count = 0
        for camera in cameras:
            image_info = item["images"][camera]
            frame = cv2.imread(str(args.input / image_info["path"]))
            if frame is None:
                raise FileNotFoundError(image_info["path"])
            source_h, source_w = frame.shape[:2]
            width = min(source_w, args.cloud_width)
            height = round(source_h * width / source_w)
            small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            depth = estimator.predict(frame, (width, height))
            depth[sky_mask(small)] = np.nan
            if camera.startswith("ring_front") or camera.startswith("ring_rear"):
                depth[int(height * 0.96):, :] = np.nan
            rotation, translation = calibration.camera_transform(
                camera, image_info["timestamp_ns"], item["timestamp_ns"])
            points, rgba, scales, quaternions = make_camera_splats(
                small, depth, calibration.intrinsics[camera],
                rotation, translation, stride=args.pixel_stride)
            rr.log(f"world/splats/{camera}", rr.GaussianSplats3D(
                centers=points, scales=scales, quaternions=quaternions,
                colors=rgba))
            rr.log(f"camera/{camera}",
                   rr.Image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).compress(83))
            count += len(points)
        if item["index"] == 0 and web_url is not None:
            stream = rr.get_data_recording()
            if stream is not None:
                stream.flush(timeout_sec=10.0)
            print(f"Rerun 360°: {web_url}", flush=True)
        print(f"instante {item['index']:02d}/{min(args.max_frames, len(manifest['frames']))-1}: "
              f"{count:,} splats, {time.monotonic()-started:.1f} s", flush=True)
    rr.get_data_recording().flush(timeout_sec=30.0)
    print(f"Concluído: {recording}", flush=True)
    if web_url is not None:
        print(f"Link: {web_url}", flush=True)


if __name__ == "__main__":
    main()
