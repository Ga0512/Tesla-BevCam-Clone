"""Experimento TSDF limitado sobre depth DA2 já salvo do AV2.

Uso: python tsdf_av2_ab.py --max-frames 8 --device cuda

Este script não altera o RRD original nem o replay padrão. A superfície
extraída representa somente profundidades efetivamente observadas.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import resource
import subprocess
import time

import cv2
import numpy as np
import pyarrow.feather as feather

from multicam_av2 import Av2Calibration, ego_hood_mask
from preprocess import sky_mask
from refine_av2 import relative_pose
from temporal_av2 import annotations_by_time, current_boxes, past_annotations


APP_ID = "BevTesla AV2 TSDF A-B"
_CORNERS = np.array([[x, y, z] for x in (-1.0, 1.0)
                     for y in (-1.0, 1.0) for z in (-1.0, 1.0)],
                    dtype=np.float32)
_EDGES = tuple((i, j) for i in range(8) for j in range(i + 1, 8)
               if sum(_CORNERS[i] != _CORNERS[j]) == 1)


def intrinsic_matrix(intrinsics: dict, width: int, height: int) -> np.ndarray:
    """Ajusta a calibração AV2 à resolução usada na integração."""
    sx = width / float(intrinsics["width_px"])
    sy = height / float(intrinsics["height_px"])
    return np.array([[intrinsics["fx_px"] * sx, 0.0,
                      intrinsics["cx_px"] * sx],
                     [0.0, intrinsics["fy_px"] * sy,
                      intrinsics["cy_px"] * sy],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def world_to_camera(rotation: np.ndarray,
                    translation: np.ndarray) -> np.ndarray:
    """Converte a pose câmera→mundo para o extrínseco do Open3D."""
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = rotation.T
    extrinsic[:3, 3] = -rotation.T @ translation
    return extrinsic


def boxes_in_anchor(boxes: list[tuple[dict, np.ndarray, np.ndarray,
                                      np.ndarray]], rotation: np.ndarray,
                    translation: np.ndarray) -> list[tuple[dict, np.ndarray,
                                                           np.ndarray, np.ndarray]]:
    """Alinha caixas do ego atual ao referencial fixo do primeiro ego."""
    return [(row, rotation @ center + translation, half,
             rotation @ orientation)
            for row, center, half, orientation in boxes]


def annotation_rectangle_mask(
        boxes: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]],
        rotation: np.ndarray, translation: np.ndarray,
        intrinsics: np.ndarray, shape: tuple[int, int],
        padding_px: int = 4) -> np.ndarray:
    """Exclui caixas AV2 projetadas, inclusive objetos estacionados e seu fundo.

    Não é uma segmentação por instância: a margem evita integrar lataria
    dinâmica no TSDF estático, mas também descarta parte da cena atrás dela.
    """
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    for _, center, half, orientation in boxes:
        corners_world = (_CORNERS * np.asarray(half)) @ orientation.T + center
        local = (corners_world - translation) @ rotation
        near = 0.25
        visible = np.isfinite(local).all(axis=1) & (local[:, 2] >= near)
        projected_parts = [local[visible]]
        for first, second in _EDGES:
            a, b = local[first], local[second]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            if (a[2] - near) * (b[2] - near) < 0:
                fraction = (near - a[2]) / (b[2] - a[2])
                projected_parts.append((a + fraction * (b - a))[None, :])
        if not any(len(part) for part in projected_parts):
            continue
        projected = np.concatenate(projected_parts)
        u = (intrinsics[0, 0] * projected[:, 0] / projected[:, 2]
             + intrinsics[0, 2])
        v = (intrinsics[1, 1] * projected[:, 1] / projected[:, 2]
             + intrinsics[1, 2])
        x0 = max(0, int(math.floor(float(np.min(u)))) - padding_px)
        x1 = min(width, int(math.ceil(float(np.max(u)))) + padding_px + 1)
        y0 = max(0, int(math.floor(float(np.min(v)))) - padding_px)
        y1 = min(height, int(math.ceil(float(np.max(v)))) + padding_px + 1)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def prepare_camera(input_dir: Path, item: dict, camera: str,
                   calibration: Av2Calibration, anchor_stamp: int,
                   boxes: list, width: int, depth_max_m: float,
                   radius_m: float) -> tuple[np.ndarray, np.ndarray,
                                             np.ndarray, np.ndarray, dict]:
    """Carrega RGB/depth do cache e aplica limites de observação e ROI."""
    info = item["images"][camera]
    intrinsics = calibration.intrinsics[camera]
    source_w, source_h = (int(intrinsics[key])
                          for key in ("width_px", "height_px"))
    cache_w = min(source_w, 640)
    cache_h = round(source_h * cache_w / source_w)
    cache = (input_dir / "depth_cache" / camera
             / f"{info['timestamp_ns']}_{cache_w}x{cache_h}.npy")
    if not cache.is_file():
        raise FileNotFoundError(f"depth DA2 ausente: {cache}")
    depth_cache = np.load(cache, mmap_mode="r")
    if depth_cache.shape != (cache_h, cache_w):
        raise ValueError(f"depth com tamanho inesperado: {cache}")
    height = round(source_h * width / source_w)
    depth = cv2.resize(np.asarray(depth_cache), (width, height),
                       interpolation=cv2.INTER_NEAREST).astype(np.float32)
    image_path = input_dir / info["path"]
    frame = cv2.imread(str(image_path), cv2.IMREAD_REDUCED_COLOR_2)
    if frame is None:
        raise FileNotFoundError(image_path)
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    color = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    intrinsic = intrinsic_matrix(intrinsics, width, height)
    rotation, translation = calibration.camera_transform(
        camera, int(info["timestamp_ns"]), anchor_stamp)

    annotations_mask = annotation_rectangle_mask(
        boxes, rotation, translation, intrinsic, depth.shape)
    invalid = (sky_mask(frame) | ego_hood_mask(camera, height, width)
               | annotations_mask
               | ~np.isfinite(depth) | (depth < 0.7)
               | (depth > depth_max_m))
    yy, xx = np.indices(depth.shape, dtype=np.float32)
    local_x = (xx - intrinsic[0, 2]) * depth / intrinsic[0, 0]
    local_y = (yy - intrinsic[1, 2]) * depth / intrinsic[1, 1]
    # As coordenadas ficam no referencial do primeiro ego do trecho.
    world_x = (local_x * rotation[0, 0] + local_y * rotation[0, 1]
               + depth * rotation[0, 2] + translation[0])
    world_y = (local_x * rotation[1, 0] + local_y * rotation[1, 1]
               + depth * rotation[1, 2] + translation[1])
    world_z = (local_x * rotation[2, 0] + local_y * rotation[2, 1]
               + depth * rotation[2, 2] + translation[2])
    invalid |= ((world_x * world_x + world_y * world_y > radius_m * radius_m)
                | (world_z < -3.0) | (world_z > 15.0))
    valid_count = int(np.count_nonzero(~invalid))
    depth[invalid] = 0.0
    return (depth, color, intrinsic, world_to_camera(rotation, translation),
            {"valid_pixels": valid_count,
             "annotation_mask_pixels": int(np.count_nonzero(annotations_mask)),
             "pixels": int(depth.size)})


def bounded_block_coordinates(grid, depth_image, intrinsic, extrinsic,
                              *, o3d, device, voxel_m: float,
                              block_resolution: int, block_cap: int,
                              radius_m: float, depth_max_m: float,
                              truncation_voxels: float,
                              known: set[tuple[int, int, int]]):
    """Ativa no máximo o orçamento de blocos, priorizando o entorno do ego."""
    candidate = grid.compute_unique_block_coordinates(
        depth_image, intrinsic, extrinsic, 1.0, depth_max_m,
        truncation_voxels).cpu().numpy()
    if candidate.size == 0:
        return None, 0
    candidate = np.asarray(candidate, dtype=np.int32)
    if candidate.ndim != 2:
        raise ValueError("Coordenadas de blocos com dimensões inválidas")
    if candidate.shape[1] != 3 and candidate.shape[0] == 3:
        candidate = candidate.T
    if candidate.shape[1] != 3:
        raise ValueError("Coordenadas de blocos sem três eixos")
    centers = (candidate.astype(np.float32) + 0.5) * (
        voxel_m * block_resolution)
    keep = ((centers[:, 0] ** 2 + centers[:, 1] ** 2)
            <= (radius_m + voxel_m * block_resolution) ** 2)
    keep &= (centers[:, 2] >= -4.0) & (centers[:, 2] <= 16.0)
    candidate, centers = candidate[keep], centers[keep]
    if not len(candidate):
        return None, 0
    priority = np.argsort(np.sum(centers[:, :2] ** 2, axis=1),
                          kind="stable")
    selected = []
    rejected = 0
    for index in priority:
        key = tuple(int(value) for value in candidate[index])
        if key in known:
            selected.append(candidate[index])
        elif len(known) < block_cap:
            known.add(key)
            selected.append(candidate[index])
        else:
            rejected += 1
    if not selected:
        return None, rejected
    coords = o3d.core.Tensor(np.asarray(selected, dtype=np.int32),
                             dtype=o3d.core.int32, device=device)
    return coords, rejected


def gpu_used_mib() -> int | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=2.0)
        return int(output.strip().splitlines()[0])
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return None


def splat_quaternions_from_normals(normals: np.ndarray) -> np.ndarray:
    """Alinha o eixo fino Z de cada Gaussian com a normal da superfície."""
    normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    length = np.linalg.norm(normals, axis=1)
    safe = normals / np.maximum(length[:, None], 1e-8)
    quats = np.column_stack((-safe[:, 1], safe[:, 0],
                             np.zeros(len(safe), np.float32),
                             1.0 + safe[:, 2])).astype(np.float32)
    opposite = safe[:, 2] < -0.9999
    quats[opposite] = [1.0, 0.0, 0.0, 0.0]
    quats /= np.maximum(np.linalg.norm(quats, axis=1)[:, None], 1e-8)
    return quats


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    gpu_before_import_mib = gpu_used_mib()
    import open3d as o3d
    import rerun as rr
    import rerun.blueprint as rrb

    cuda_available = bool(o3d.core.cuda.is_available())
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("Open3D CUDA indisponível nesta venv/GPU")
    use_cuda = cuda_available if args.device == "auto" else args.device == "cuda"
    device = o3d.core.Device("CUDA:0" if use_cuda else "CPU:0")

    manifest = json.loads((args.input / "manifest.json").read_text(
        encoding="utf-8"))
    items = manifest["frames"][args.start_frame:args.start_frame + args.max_frames]
    if len(items) != args.max_frames:
        raise ValueError("Trecho solicitado excede o manifest AV2")
    cameras = manifest["cameras"]
    calibration = Av2Calibration(args.input)
    annotations = feather.read_table(args.input / "annotations.feather").to_pylist()
    annotation_times, annotation_index = annotations_by_time(annotations)
    anchor_stamp = int(items[0]["timestamp_ns"])

    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32,) * 3,
        attr_channels=((1,), (1,), (3,)),
        voxel_size=args.voxel_m,
        block_resolution=args.block_resolution,
        block_count=args.block_cap,
        device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    known: set[tuple[int, int, int]] = set()
    frame_times: list[float] = []
    valid_pixels = masked_pixels = rejected_blocks = 0
    annotation_categories: Counter[str] = Counter()
    integrated_cameras = 0
    gpu_after_allocation_mib = gpu_used_mib()
    peak_gpu_mib = gpu_after_allocation_mib

    for item in items:
        frame_started = time.perf_counter()
        stamp = int(item["timestamp_ns"])
        rows = past_annotations(annotation_times, annotation_index, stamp)
        ego_rotation, ego_translation = relative_pose(
            calibration, stamp, anchor_stamp)
        boxes = boxes_in_anchor(
            current_boxes(rows, calibration, stamp),
            ego_rotation, ego_translation)
        annotation_categories.update(str(row["category"]) for row, *_ in boxes)
        for camera in cameras:
            depth, color, intrinsic, extrinsic, stats = prepare_camera(
                args.input, item, camera, calibration, anchor_stamp,
                boxes, args.width, args.depth_max_m, args.radius_m)
            valid_pixels += stats["valid_pixels"]
            masked_pixels += stats["annotation_mask_pixels"]
            if not stats["valid_pixels"]:
                continue
            depth_image = o3d.t.geometry.Image(o3d.core.Tensor(
                depth, dtype=o3d.core.float32, device=device))
            # Esta combinação de atributos float32 exige RGB float32 no kernel.
            color_image = o3d.t.geometry.Image(o3d.core.Tensor(
                color.astype(np.float32) / 255.0,
                dtype=o3d.core.float32, device=device))
            intrinsic_tensor = o3d.core.Tensor(
                intrinsic, dtype=o3d.core.float64, device=device)
            extrinsic_tensor = o3d.core.Tensor(
                extrinsic, dtype=o3d.core.float64, device=device)
            blocks, rejected = bounded_block_coordinates(
                grid, depth_image, intrinsic_tensor, extrinsic_tensor,
                o3d=o3d, device=device, voxel_m=args.voxel_m,
                block_resolution=args.block_resolution,
                block_cap=args.block_cap, radius_m=args.radius_m,
                depth_max_m=args.depth_max_m,
                truncation_voxels=args.truncation_voxels, known=known)
            rejected_blocks += rejected
            if blocks is None:
                continue
            grid.integrate(blocks, depth_image, color_image,
                           intrinsic_tensor, intrinsic_tensor,
                           extrinsic_tensor, 1.0, args.depth_max_m,
                           args.truncation_voxels)
            integrated_cameras += 1
        frame_times.append(time.perf_counter() - frame_started)
        current_gpu_mib = gpu_used_mib()
        if current_gpu_mib is not None:
            peak_gpu_mib = max(peak_gpu_mib or 0, current_gpu_mib)
        print(f"quadro {item['index']} | {len(known):,}/{args.block_cap:,} "
              f"blocos | {frame_times[-1]:.2f}s | GPU {current_gpu_mib} MiB",
              flush=True)

    extract_started = time.perf_counter()
    surface = grid.extract_point_cloud(weight_threshold=args.weight_threshold)
    surface = surface.cpu()
    positions = surface.point.positions.numpy().astype(np.float32)
    colors = surface.point.colors.numpy()
    normals = surface.point.normals.numpy().astype(np.float32)
    ply = args.output_dir / "surface_tsdf.ply"
    if not o3d.t.io.write_point_cloud(str(ply), surface, write_ascii=False,
                                      compressed=False):
        raise RuntimeError(f"Falha ao gravar {ply}")

    points_recording = args.output_dir / "surface_tsdf_points.rrd"
    splats_recording = args.output_dir / "surface_tsdf_splats.rrd"
    blueprint = args.output_dir / "viewer.rbl"
    rrb.Blueprint(rrb.Spatial3DView(
        origin="/world", name="TSDF AV2", background=[42, 50, 60],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(
            position=(0.0, -10.0, 5.0), look_target=(0.0, 17.0, 0.0),
            eye_up=(0.0, 0.0, 1.0))),
        collapse_panels=True).save(APP_ID, blueprint)
    shown_positions = np.empty((0, 3), np.float32)
    rgb = np.empty((0, 3), np.uint8)
    shown_normals = np.empty((0, 3), np.float32)
    if len(positions):
        stride = max(1, math.ceil(len(positions) / 250_000))
        shown_positions = positions[::stride]
        shown_colors = colors[::stride]
        shown_normals = normals[::stride]
        scale = 255.0 if float(np.max(shown_colors)) <= 1.01 else 1.0
        rgb = np.clip(shown_colors * scale, 0, 255).astype(np.uint8)
    with rr.RecordingStream(APP_ID) as point_stream:
        point_stream.save(str(points_recording))
        point_stream.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP,
                         static=True)
        if len(shown_positions):
            point_stream.log("world/tsdf_surface", rr.Points3D(
                positions=shown_positions, colors=rgb,
                radii=rr.Radius.ui_points(2.0)), static=True)
        point_stream.flush(timeout_sec=30.0)
    with rr.RecordingStream(APP_ID) as splat_stream:
        splat_stream.save(str(splats_recording))
        splat_stream.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP,
                         static=True)
        if len(shown_positions):
            rgba = np.column_stack((
                rgb, np.full(len(rgb), 235, np.uint8)))
            scales = np.tile(
                np.array([args.voxel_m * 0.9, args.voxel_m * 0.9,
                          args.voxel_m * 0.22], np.float32),
                (len(shown_positions), 1))
            splat_stream.log("world/tsdf_surface", rr.GaussianSplats3D(
                centers=shown_positions, colors=rgba, scales=scales,
                quaternions=splat_quaternions_from_normals(shown_normals)),
                static=True)
        splat_stream.flush(timeout_sec=30.0)

    metrics = {
        "device": str(device), "frames": len(items), "cameras": len(cameras),
        "integrated_cameras": integrated_cameras,
        "voxel_m": args.voxel_m, "depth_max_m": args.depth_max_m,
        "roi_radius_m": args.radius_m, "block_resolution": args.block_resolution,
        "block_cap": args.block_cap, "activated_blocks": len(known),
        "rejected_blocks": rejected_blocks,
        "valid_depth_pixels": valid_pixels,
        "annotation_mask_pixels": masked_pixels,
        "annotation_boxes_by_category_across_frames": dict(annotation_categories),
        "surface_points": len(positions),
        "surface_has_normals": bool(len(normals) == len(positions)),
        "integration_frame_seconds_excludes_extraction": frame_times,
        "mean_integration_frame_seconds": float(np.mean(frame_times)),
        "p95_integration_frame_seconds": float(np.percentile(frame_times, 95)),
        "extract_write_seconds": time.perf_counter() - extract_started,
        "total_seconds": time.perf_counter() - started,
        "peak_process_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                / 1024**2,
        "gpu_total_used_before_import_mib": gpu_before_import_mib,
        "gpu_total_used_after_allocation_mib": gpu_after_allocation_mib,
        "gpu_total_used_peak_mib": peak_gpu_mib,
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"TSDF: {len(positions):,} pontos | {ply} | "
          f"{points_recording} | {splats_recording} | "
          f"{metrics_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("datasets/av2_eight_full"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("pointclouds/av2_tsdf_ab"))
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"),
                        default="auto")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--voxel-m", type=float, default=0.20)
    parser.add_argument("--depth-max-m", type=float, default=35.0)
    parser.add_argument("--radius-m", type=float, default=35.0)
    parser.add_argument("--block-resolution", type=int, default=8)
    parser.add_argument("--block-cap", type=int, default=5_000)
    parser.add_argument("--truncation-voxels", type=float, default=3.0)
    parser.add_argument("--weight-threshold", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 <= args.start_frame or not 1 <= args.max_frames <= 10:
        parser.error("start-frame >= 0 e 1 <= max-frames <= 10")
    if (not 160 <= args.width <= 640 or
            not 0.10 <= args.voxel_m <= 0.40 or
            not 5.0 <= args.depth_max_m <= 35.0 or
            not 5.0 <= args.radius_m <= 35.0):
        parser.error("Resolução, voxel, depth e ROI fora dos limites do teste")
    if (args.block_resolution != 8 or not 100 <= args.block_cap <= 8_000
            or not 1.0 <= args.truncation_voxels <= 6.0
            or not 0.0 <= args.weight_threshold <= 10.0):
        parser.error("Blocos ou limiar fora dos limites do teste")
    run(args)


if __name__ == "__main__":
    main()
