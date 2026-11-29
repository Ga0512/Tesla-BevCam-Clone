"""Reconstrói cada quadro das oito câmeras AV2 e transmite ao Rerun."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.feather as feather

from ego_car import log_ego_car
from multicam_av2 import (Av2Calibration, ego_hood_mask, make_blueprint,
                          make_camera_splats, save_blueprint)
from preprocess import sky_mask
from refine_av2 import Av2Refiner, sky_dome_mesh


def prepare_camera(input_dir: Path, camera: str, info: dict,
                   intr: dict, cloud_width: int,
                   depth_precision: str = "fp32"
                   ) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray | None, Path]:
    """Lê RGB e depth em paralelo para as câmeras de um mesmo instante."""
    frame_path = input_dir / info["path"]
    jpeg = frame_path.read_bytes()
    source_w, source_h = int(intr["width_px"]), int(intr["height_px"])
    decode_mode = (cv2.IMREAD_REDUCED_COLOR_2
                   if cloud_width <= source_w // 2 else cv2.IMREAD_COLOR)
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), decode_mode)
    if frame is None:
        raise FileNotFoundError(frame_path)
    width = min(source_w, cloud_width)
    height = round(source_h * width / source_w)
    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    # O cache FP16 é separado para não reutilizar depths inferidos em FP32.
    precision_suffix = "_fp16" if depth_precision == "fp16" else ""
    cache = (input_dir / "depth_cache" / camera
             / f"{info['timestamp_ns']}_{width}x{height}{precision_suffix}.npy")
    depth = np.load(cache) if cache.exists() else None
    if depth is not None and depth.shape != (height, width):
        depth = None
    if depth is not None:
        depth = depth.copy()
        depth[sky_mask(small)] = np.nan
        depth[ego_hood_mask(camera, height, width)] = np.nan
    return jpeg, frame, small, depth, cache


def prepare_item(input_dir: Path, item: dict, cameras: list[str],
                 intrinsics: dict, cloud_width: int,
                 camera_pool: ThreadPoolExecutor,
                 depth_precision: str = "fp32") -> tuple[list, float]:
    """Prepara oito entradas enquanto a GPU processa o quadro anterior."""
    started = time.monotonic()
    prepared = list(camera_pool.map(
        lambda camera: prepare_camera(
            input_dir, camera, item["images"][camera],
            intrinsics[camera], cloud_width, depth_precision), cameras))
    return prepared, time.monotonic() - started


def load_depth(frame: np.ndarray, size: tuple[int, int], cache: Path,
               estimator: object | None, depth_precision: str = "fp32"
               ) -> tuple[np.ndarray, object | None]:
    if cache.exists():
        depth = np.load(cache)
        if depth.shape == (size[1], size[0]):
            return depth, estimator
    if estimator is None:
        from main import DepthEstimator

        print("Carregando DA2 na GPU...", flush=True)
        estimator = DepthEstimator(precision=depth_precision)
    depth = estimator.predict(frame, size)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, depth)
    return depth, estimator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasets/av2_eight_full"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("pointclouds/av2_eight_full"))
    parser.add_argument("--cloud-width", type=int, default=640)
    parser.add_argument("--depth-precision", choices=("fp32", "fp16"),
                        default="fp32", help="precisão da inferência DA2 na GPU")
    parser.add_argument("--pixel-stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int,
                        help="Limita quadros para diagnóstico; por padrão usa todos.")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="Primeiro quadro do trecho de diagnóstico.")
    parser.add_argument("--profile", action="store_true",
                        help="Mostra custos de leitura, geometria e câmeras.")
    parser.add_argument("--history-frames", type=int, default=8)
    parser.add_argument("--geometry-device", choices=("auto", "cpu", "cuda"),
                        default="cuda",
                        help="CUDA obrigatória por padrão; CPU só se solicitada.")
    parser.add_argument("--no-depth-smoothing", action="store_true",
                        help="Desativa a suavização local do depth na CUDA.")
    parser.add_argument("--stabilize-road", action="store_true",
                        help="Corrige apenas splats confiáveis do piso no raio RGB.")
    parser.add_argument("--rrd", type=Path,
                        help="Grava arquivo sem iniciar o servidor web.")
    parser.add_argument("--grpc-url",
                        help="Envia também para um viewer Rerun já aberto.")
    parser.add_argument("--recording-id",
                        help="Identidade da gravação para continuar um RRD existente.")
    args = parser.parse_args()
    if args.cloud_width < 128 or args.pixel_stride < 1:
        parser.error("cloud-width >=128 e pixel-stride >=1")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("max-frames >=1")
    if args.start_frame < 0:
        parser.error("start-frame >=0")
    if args.history_frames < 0:
        parser.error("history-frames >=0")
    if args.depth_precision == "fp16":
        import torch
        if not torch.cuda.is_available():
            parser.error("--depth-precision fp16 exige CUDA")

    os.environ.setdefault("TORCHINDUCTOR_CUTLASS_DIR", "/tmp")
    import rerun as rr

    from main import start_live_web_viewer

    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["frames"][args.start_frame:]
    if args.max_frames is not None:
        items = items[:args.max_frames]
    if not items:
        parser.error("trecho sem quadros")
    calibration = Av2Calibration(args.input)
    annotations = feather.read_table(args.input / "annotations.feather").to_pylist()
    refiner = Av2Refiner(calibration, annotations, args.history_frames,
                         stabilize_road_geometry=args.stabilize_road)
    build_splats = make_camera_splats
    if args.geometry_device != "cpu":
        import torch

        if torch.cuda.is_available():
            from cuda_splats import make_camera_splats_cuda

            build_splats = make_camera_splats_cuda
        elif args.geometry_device == "cuda":
            parser.error("CUDA indisponível")
    print(f"Splats: {'CUDA' if build_splats is not make_camera_splats else 'CPU'}",
          flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    front_path = args.input / items[0]["images"]["ring_front_center"]["path"]
    front_image = cv2.imread(str(front_path))
    if front_image is None:
        raise FileNotFoundError(front_path)
    top_rgb = cv2.cvtColor(front_image[:front_image.shape[0] // 4],
                           cv2.COLOR_BGR2RGB)
    sky_rgb = np.median(top_rgb.reshape(-1, 3), axis=0)
    sky_vertices, sky_triangles, sky_colors = sky_dome_mesh(sky_rgb)

    rr.init("BevTesla AV2 todos os quadros", recording_id=args.recording_id)
    recording = args.rrd or args.output_dir / "reality.rrd"
    recording.parent.mkdir(parents=True, exist_ok=True)
    web_url = None
    if args.rrd is None:
        blueprint = args.output_dir / "viewer.rbl"
        save_blueprint(blueprint, app_id="BevTesla AV2 todos os quadros")
        viewer = Path(sys.executable).with_name("rerun")
        web_url, grpc_url = start_live_web_viewer(viewer, blueprint)
        rr.set_sinks(rr.GrpcSink(grpc_url), rr.FileSink(str(recording)))
    else:
        if args.grpc_url:
            rr.set_sinks(rr.GrpcSink(args.grpc_url), rr.FileSink(str(recording)))
            rr.send_blueprint(make_blueprint(), make_active=True)
        else:
            rr.save(str(recording))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/sky", rr.Mesh3D(
        vertex_positions=sky_vertices, triangle_indices=sky_triangles,
        vertex_colors=sky_colors), static=True)
    log_ego_car(rr)

    estimator = None
    started = time.monotonic()
    first_link_printed = False
    cameras = manifest["cameras"]
    camera_pool = ThreadPoolExecutor(max_workers=min(8, len(cameras)))
    item_pool = ThreadPoolExecutor(max_workers=1)
    pending = item_pool.submit(prepare_item, args.input, items[0], cameras,
                               calibration.intrinsics, args.cloud_width,
                               camera_pool, args.depth_precision)
    for position, item in enumerate(items, 1):
        frame_started = time.monotonic()
        rr.set_time("frame", sequence=item["index"])
        rr.set_time("video", duration=item["time_s"])
        raw_clouds = {}
        camera_images = {}
        prepared, prepare_seconds = pending.result()
        prepared_ready = time.monotonic()
        if position < len(items):
            pending = item_pool.submit(prepare_item, args.input,
                                       items[position], cameras,
                                       calibration.intrinsics,
                                       args.cloud_width, camera_pool,
                                       args.depth_precision)
        camera_times = []
        for camera, (jpeg, frame, small, depth, cache) in zip(cameras, prepared):
            camera_started = time.monotonic()
            info = item["images"][camera]
            intr = calibration.intrinsics[camera]
            camera_images[camera] = jpeg
            if depth is None:
                depth, estimator = load_depth(frame, (small.shape[1], small.shape[0]),
                                              cache, estimator,
                                              args.depth_precision)
                depth = depth.copy()
                depth[sky_mask(small)] = np.nan
                depth[ego_hood_mask(camera, *depth.shape)] = np.nan
            rotation, translation = calibration.camera_transform(
                camera, info["timestamp_ns"], item["timestamp_ns"])
            points, colors, scales, quats = build_splats(
                small, depth, intr,
                rotation, translation, stride=args.pixel_stride,
                **({"smooth_depth": True} if build_splats is not make_camera_splats
                   and not args.no_depth_smoothing else {}))
            raw_clouds[camera] = {"points": points, "colors": colors,
                                  "scales": scales, "quats": quats}
            camera_times.append((camera, time.monotonic() - camera_started))

        clouds_ready = time.monotonic()
        result = refiner.process(item, raw_clouds)
        refinement_ready = time.monotonic()
        for camera, cloud in result.clouds.items():
            rr.log(f"world/splats/{camera}", rr.GaussianSplats3D(
                centers=cloud["points"], scales=cloud["scales"],
                quaternions=cloud["quats"], colors=cloud["colors"]))
            rr.log(f"camera/{camera}", rr.EncodedImage(
                contents=camera_images[camera], media_type="image/jpeg"))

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

        if not first_link_printed and web_url is not None:
            stream = rr.get_data_recording()
            if stream is not None:
                stream.flush(timeout_sec=20.0)
            print(f"Rerun ao vivo: {web_url}", flush=True)
            first_link_printed = True
        print(f"quadro {position}/{len(items)} | vídeo {item['time_s']:.2f}s | "
              f"{result.current_count:,} splats | "
              f"{result.conflict_count:,} conflitos | "
              f"{len(old_points):,} histórico | "
              f"tempos {clouds_ready-frame_started:.1f}/"
              f"{refinement_ready-clouds_ready:.1f}/"
              f"{time.monotonic()-refinement_ready:.1f}s | "
              f"{time.monotonic()-started:.1f}s processando", flush=True)
        if args.profile:
            print(f"  preparo {prepared_ready-frame_started:.3f}s | "
                  f"leitura real {prepare_seconds:.3f}s | "
                  f"geometria {clouds_ready-prepared_ready:.3f}s | "
                  f"piso corrigido {result.road_count:,} | "
                  f"plano {np.round(refiner.road_plane, 3) if refiner.road_plane is not None else 'n/a'} | "
                  + " + ".join(f"{camera} {seconds:.3f}s"
                               for camera, seconds in camera_times), flush=True)

    item_pool.shutdown(wait=True)
    camera_pool.shutdown(wait=True)
    stream = rr.get_data_recording()
    if stream is not None:
        stream.flush(timeout_sec=120.0)
    if args.profile:
        if build_splats is not make_camera_splats:
            print(f"VRAM pico PyTorch: "
                  f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)
        if os.name == "posix":
            import resource

            print(f"RAM pico do processo: "
                  f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB",
                  flush=True)
    print(f"Concluído: {recording}", flush=True)
    if web_url is not None:
        print(f"Link: {web_url}", flush=True)


if __name__ == "__main__":
    main()
