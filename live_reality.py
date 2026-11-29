"""Reconstrói 1 a 8 vídeos ou câmeras ao vivo em uma cena Rerun."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_car import log_ego_car
from multicam_av2 import make_camera_splats
from preprocess import sky_mask
from stream_sources import CameraSpec, MultiCameraSource, load_config


APP_ID = "BevTesla Reality Live"
BOX_COLORS = {
    "car": [30, 160, 255, 255],
    "truck": [255, 155, 40, 255],
    "bus": [255, 190, 40, 255],
    "motorcycle": [20, 225, 235, 255],
    "person": [185, 70, 255, 255],
}


def make_blueprint(cameras: list[CameraSpec]):
    import rerun.blueprint as rrb

    scene = rrb.Spatial3DView(
        name="Reality View", origin="/world", background=[42, 50, 60],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(
            position=(0.0, -11.5, 5.6), look_target=(0.0, 17.0, 0.0),
            eye_up=(0.0, 0.0, 1.0)))
    images = [rrb.Spatial2DView(name=spec.name, origin=f"/camera/{spec.name}")
              for spec in cameras]
    if len(images) == 1:
        layout = rrb.Horizontal(scene, images[0], column_shares=[2.5, 1.0])
    else:
        layout = rrb.Horizontal(
            scene, rrb.Grid(*images, grid_columns=2, name="Câmeras"),
            column_shares=[2.5, 1.0])
    return rrb.Blueprint(layout, collapse_panels=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Cada câmera no JSON tem nome, fonte, intrínsecos e pose no veículo. "
               "Use 0 para USB ou um caminho .mp4/URL RTSP para a fonte.")
    parser.add_argument("--config", type=Path, required=True,
                        help="JSON que identifica e calibra de 1 a 8 câmeras")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Abre as fontes e lê um conjunto sem carregar os modelos")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("pointclouds/live"))
    parser.add_argument("--rrd", type=Path,
                        help="Grava RRD além de transmitir ao viewer")
    parser.add_argument("--max-frames", type=int,
                        help="Limita o teste; por padrão vai até o fim ou Ctrl+C")
    parser.add_argument("--cloud-width", type=int, default=640)
    parser.add_argument("--depth-precision", choices=("fp32", "fp16"),
                        default="fp32", help="precisão da inferência DA2 na GPU")
    parser.add_argument("--pixel-stride", type=int, default=2)
    parser.add_argument("--max-skew-ms", type=float, default=100.0,
                        help="Diferença máxima entre capturas de câmeras ao vivo")
    parser.add_argument("--geometry-device", choices=("cuda", "cpu"),
                        default="cuda")
    parser.add_argument("--no-depth-smoothing", action="store_true")
    parser.add_argument("--no-detections", action="store_true",
                        help="Diagnóstico de desempenho sem YOLO")
    parser.add_argument("--yolo-model", default="yolov8n.pt")
    parser.add_argument("--yolo-size", type=int, default=640)
    parser.add_argument("--no-ego", action="store_true")
    parser.add_argument("--no-sky", action="store_true")
    args = parser.parse_args()
    if args.cloud_width < 128 or args.pixel_stride < 1:
        parser.error("cloud-width >= 128 e pixel-stride >= 1")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("max-frames deve ser positivo")
    if args.max_skew_ms <= 0 or args.yolo_size < 32:
        parser.error("max-skew-ms e yolo-size devem ser positivos")
    return args


def _cloud_frame(frame: np.ndarray, spec: CameraSpec,
                 cloud_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    target_w = min(width, cloud_width)
    target_h = max(1, round(height * target_w / width))
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _depth_batch(estimator, frames: list[np.ndarray]) -> list[np.ndarray]:
    # DA2 é compartilhado por todas as câmeras; evita oito cargas do modelo.
    return [estimator.predict(frame, (frame.shape[1], frame.shape[0]))
            for frame in frames]


def _mask_depth(depth: np.ndarray, frame: np.ndarray,
                spec: CameraSpec) -> np.ndarray:
    depth = depth.copy()
    depth[sky_mask(frame)] = np.nan
    if spec.hood_fraction is not None:
        first = int(round(depth.shape[0] * spec.hood_fraction))
        depth[first:] = np.nan
    return depth


def _log_detections(rr, camera: str, detections: list) -> None:
    path = f"camera/{camera}/detections"
    if detections:
        rr.log(path, rr.Boxes2D(
            array=[det.box_xyxy.tolist() for det in detections],
            array_format=rr.Box2DFormat.XYXY,
            labels=[det.label for det in detections],
            colors=[BOX_COLORS.get(det.class_name, [255, 255, 255, 255])
                    for det in detections]))
    else:
        rr.log(path, rr.Clear(recursive=False))


def _log_world_boxes(rr, detections: list) -> None:
    if not detections:
        rr.log("world/vehicle_boxes", rr.Clear(recursive=False))
        return
    rr.log("world/vehicle_boxes", rr.Boxes3D(
        centers=[det.center_world.tolist() for det in detections],
        half_sizes=[det.half_sizes.tolist() for det in detections],
        quaternions=[[0.0, 0.0, np.sin(det.yaw / 2), np.cos(det.yaw / 2)]
                     for det in detections],
        labels=[f"{det.camera_name}: {det.label}" for det in detections],
        colors=[BOX_COLORS.get(det.class_name, [255, 255, 255, 255])
                for det in detections],
        radii=rr.Radius.ui_points(1.5), fill_mode="MajorWireframe"))


def check_inputs(specs: list[CameraSpec], max_skew_ms: float) -> None:
    """Confere captura, dimensões e alinhamento inicial antes de carregar modelos."""
    with MultiCameraSource(specs, max_skew_ms=max_skew_ms) as source:
        bundle = source.read()
        if bundle is None:
            raise RuntimeError("Nenhum quadro disponível nas fontes configuradas")
        print(f"Fontes abertas: {len(specs)} | modo {source.mode}", flush=True)
        for spec in specs:
            sample = bundle.samples[spec.name]
            height, width = sample.frame.shape[:2]
            calibrated_w = spec.intrinsics["width_px"]
            calibrated_h = spec.intrinsics["height_px"]
            print(f"  {spec.name}: {width}x{height} | calibração "
                  f"{calibrated_w}x{calibrated_h} | {spec.source}", flush=True)
            ratio = (width / height) / (calibrated_w / calibrated_h)
            if not 0.98 <= ratio <= 1.02:
                print("    AVISO: proporção da imagem difere da calibração", flush=True)
        timestamps = [sample.timestamp_s for sample in bundle.samples.values()]
        skew_ms = 1000.0 * (max(timestamps) - min(timestamps))
        print(f"Primeiro conjunto: {bundle.index} | diferença {skew_ms:.1f} ms", flush=True)
        if source.mode == "live":
            print("Tempos ao vivo são de chegada ao host, não do sensor.", flush=True)


def main() -> None:
    args = parse_args()
    specs = load_config(args.config)
    if args.check_inputs:
        check_inputs(specs, args.max_skew_ms)
        return
    if args.geometry_device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponível; use uma GPU NVIDIA ou --geometry-device cpu")
        from cuda_splats import make_camera_splats_cuda

        build_splats = make_camera_splats_cuda
    else:
        build_splats = make_camera_splats

    os.environ.setdefault("TORCHINDUCTOR_CUTLASS_DIR", "/tmp")
    import rerun as rr

    from main import DepthEstimator, start_live_web_viewer
    from refine_av2 import sky_dome_mesh
    from stream_detections import LiveDetector

    print("Carregando DA2 Metric Outdoor Small na GPU...", flush=True)
    depth_estimator = DepthEstimator(precision=args.depth_precision)
    if args.geometry_device == "cuda" and depth_estimator.device != "cuda":
        raise RuntimeError("DA2 não carregou na GPU")
    detector = None if args.no_detections else LiveDetector(
        model_path=args.yolo_model,
        device="cuda" if args.geometry_device == "cuda" else "cpu",
        imgsz=args.yolo_size)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    layout = args.output_dir / "viewer.rbl"
    make_blueprint(specs).save(APP_ID, layout)
    viewer = Path(sys.executable).with_name(
        "rerun.exe" if sys.platform == "win32" else "rerun")
    if not viewer.is_file():
        raise FileNotFoundError(f"Rerun não encontrado na venv: {viewer}")
    web_url, grpc_url = start_live_web_viewer(viewer, layout)
    rr.init(APP_ID)
    sinks = [rr.GrpcSink(grpc_url)]
    if args.rrd is not None:
        args.rrd.parent.mkdir(parents=True, exist_ok=True)
        sinks.append(rr.FileSink(str(args.rrd)))
    rr.set_sinks(*sinks)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    if not args.no_ego:
        log_ego_car(rr)

    print("Fontes:", flush=True)
    for spec in specs:
        print(f"  {spec.name}: {spec.source}", flush=True)
    print(f"Viewer ao vivo: {web_url}", flush=True)

    rotations = {spec.name: Rotation.from_quat(
        spec.rotation_world_from_camera_xyzw).as_matrix().astype(np.float32)
        for spec in specs}
    translations = {spec.name: np.asarray(
        spec.translation_world_from_camera_m, np.float32) for spec in specs}
    source = MultiCameraSource(specs, max_skew_ms=args.max_skew_ms)
    processed = 0
    first_timestamp = None
    started = time.monotonic()
    try:
        with source:
            while args.max_frames is None or processed < args.max_frames:
                try:
                    bundle = source.read()
                except TimeoutError as exc:
                    if source.mode != "live":
                        raise
                    print(f"Aguardando câmeras: {exc}", flush=True)
                    continue
                if bundle is None:
                    break
                frame_started = time.monotonic()
                if first_timestamp is None:
                    first_timestamp = bundle.timestamp_s
                rr.set_time("frame", sequence=bundle.index)
                rr.set_time("video", duration=max(
                    0.0, bundle.timestamp_s - first_timestamp))
                small_frames = [_cloud_frame(bundle.samples[spec.name].frame,
                                             spec, args.cloud_width)
                                for spec in specs]
                depths = _depth_batch(depth_estimator, small_frames)
                depth_ready = time.monotonic()
                if processed == 0 and not args.no_sky:
                    first = small_frames[0]
                    top = cv2.cvtColor(first[:max(1, first.shape[0] // 4)],
                                       cv2.COLOR_BGR2RGB)
                    sky_rgb = np.median(top.reshape(-1, 3), axis=0)
                    vertices, triangles, colors = sky_dome_mesh(sky_rgb)
                    rr.log("world/sky", rr.Mesh3D(
                        vertex_positions=vertices,
                        triangle_indices=triangles,
                        vertex_colors=colors), static=True)

                detect_items = []
                splat_count = 0
                for spec, small, raw_depth in zip(specs, small_frames, depths):
                    sample = bundle.samples[spec.name]
                    depth = _mask_depth(raw_depth, small, spec)
                    rotation = rotations[spec.name]
                    translation = translations[spec.name]
                    points, colors, scales, quats = build_splats(
                        small, depth, spec.intrinsics, rotation, translation,
                        stride=args.pixel_stride,
                        **({"smooth_depth": True}
                           if build_splats is not make_camera_splats
                           and not args.no_depth_smoothing else {}))
                    rr.log(f"world/splats/{spec.name}", rr.GaussianSplats3D(
                        centers=points, colors=colors, scales=scales,
                        quaternions=quats))
                    rr.log(f"camera/{spec.name}", rr.Image(
                        cv2.cvtColor(sample.frame, cv2.COLOR_BGR2RGB)).compress(80))
                    detect_items.append((sample.frame, depth, spec.intrinsics,
                                         rotation, translation, spec.name,
                                         bundle.timestamp_s))
                    splat_count += len(points)
                splats_ready = time.monotonic()

                by_camera = (detector.detect_batch(detect_items)
                             if detector is not None else {})
                all_detections = []
                for spec in specs:
                    found = by_camera.get(spec.name, [])
                    _log_detections(rr, spec.name, found)
                    all_detections.extend(found)
                _log_world_boxes(rr, all_detections)
                processed += 1
                elapsed = time.monotonic() - started
                age_ms = ((source.elapsed_s - bundle.timestamp_s) * 1000
                          if source.mode == "live" else 0.0)
                print(f"quadro {bundle.index} | {len(specs)} câmeras | "
                      f"{splat_count:,} splats | {len(all_detections)} detecções | "
                      f"DA2 {depth_ready-frame_started:.2f}s | "
                      f"geometria+log {splats_ready-depth_ready:.2f}s | "
                      f"total {time.monotonic()-frame_started:.2f}s | "
                      f"média {processed/max(elapsed,1e-6):.2f} fps | "
                      f"atraso {age_ms:.0f}ms", flush=True)
    except KeyboardInterrupt:
        print("Captura interrompida pelo usuário.", flush=True)
    finally:
        stream = rr.get_data_recording()
        if stream is not None:
            stream.flush(timeout_sec=120.0)
    print(f"Concluído: {processed} quadros | Rerun: {web_url}", flush=True)


if __name__ == "__main__":
    main()
