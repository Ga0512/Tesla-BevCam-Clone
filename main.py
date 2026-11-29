"""Uma dashcam frontal, Depth Anything V2 métrico e visualização 3D no Rerun."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from pointcloud import CameraIntrinsics, make_cloud, write_ply, write_splat_ply
from box_fit import BoxFit, fit_box
from fusion import (TemporalFusion, edge_aware_splat_scales,
                    fill_small_depth_holes, splat_scales)
from lane_path import LanePath, LeadVehicleStop, ribbon_mesh
from road_surface import RoadSurface
from online_scene import OnlineSceneMap
from preprocess import DepthStabilizer, filter_sky_and_hood

VIDEO = "videos/dash_locate.mp4"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
YOLO_MODEL = "yolov8n.pt"
OUTPUT_DIR = Path("pointclouds")
MAX_DEPTH_M = 78.0

# Dimensões aproximadas: largura, altura e comprimento (m).
DIMS = {
    "car": (1.9, 1.5, 4.5),
    "truck": (2.6, 3.2, 10.0),
    "bus": (2.8, 3.5, 12.0),
    "motorcycle": (0.8, 1.2, 2.0),
    "person": (0.6, 1.7, 0.4),
}
DETECTION_COLORS = {
    "car": [30, 160, 255, 255],
    "truck": [255, 155, 40, 255],
    "bus": [255, 190, 40, 255],
    "motorcycle": [20, 225, 235, 255],
    "person": [185, 70, 255, 255],
}


class DepthEstimator:
    def __init__(self, precision: str = "fp32") -> None:
        import torch

        if precision not in ("fp32", "fp16"):
            raise ValueError("precision deve ser fp32 ou fp16")
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if precision == "fp16" and self.device != "cuda":
            raise RuntimeError("DA2 FP16 exige CUDA")
        self.precision = precision
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL)
        self.model.to(self.device).eval()
        print(f"DA2 Outdoor Small em {self.device}", flush=True)

    def predict(self, bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            precision_context = (self.torch.autocast("cuda", dtype=self.torch.float16)
                                 if self.precision == "fp16" else nullcontext())
            with precision_context:
                predicted = self.model(**inputs).predicted_depth
            depth = self.torch.nn.functional.interpolate(
                predicted.float().unsqueeze(1), size=(size[1], size[0]),
                mode="bicubic", align_corners=False,
            )[0, 0]
        # O checkpoint métrico já fornece metros: não aplicar escala do DA3.
        return depth.float().cpu().numpy().astype(np.float32)


class Track:
    def __init__(self, track_id: int, det: dict, dt: float) -> None:
        self.id = track_id
        self.cls = det["cls"]
        self.state = np.array([det["x"], det["y"], 0.0, 0.0], np.float64)
        self.cov = np.eye(4) * 5.0
        self.transition = np.array([
            [1, 0, dt, 0], [0, 1, 0, dt],
            [0, 0, 1, 0], [0, 0, 0, 1],
        ], np.float64)
        self.observation = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)
        self.missed = 0
        self.box_fit: BoxFit = det["fit"]
        self.box_center = self.box_fit.center.astype(np.float64)
        self.box_yaw = self.box_fit.yaw

    def predict(self) -> None:
        self.state = self.transition @ self.state
        self.cov = self.transition @ self.cov @ self.transition.T + np.eye(4) * 0.1
        self.missed += 1

    def update(self, det: dict) -> None:
        h = self.observation
        residual = np.array([det["x"], det["y"]]) - h @ self.state
        gain = self.cov @ h.T @ np.linalg.inv(h @ self.cov @ h.T + np.eye(2) * 1.5)
        self.state += gain @ residual
        self.cov = (np.eye(4) - gain @ h) @ self.cov
        fitted = det["fit"]
        self.box_fit = fitted
        # Acompanha o movimento sem fazer a caixa saltar com cada depth novo.
        self.box_center = 0.70 * fitted.center + 0.30 * self.box_center
        self.box_yaw = 0.70 * fitted.yaw + 0.30 * self.box_yaw
        self.missed = 0


class ByteTracker:
    """Associação em duas passadas no plano ego, com filtro de Kalman."""
    def __init__(self, dt: float) -> None:
        self.dt = dt
        self.tracks: list[Track] = []
        self.next_id = 1

    def _match(self, detections: list[dict], candidates: list[Track]) -> set[int]:
        if not detections or not candidates:
            return set()
        cost = np.full((len(detections), len(candidates)), 1e6, np.float64)
        for i, det in enumerate(detections):
            for j, track in enumerate(candidates):
                if det["cls"] == track.cls:
                    cost[i, j] = np.linalg.norm(track.state[:2] - [det["x"], det["y"]])
        rows, cols = linear_sum_assignment(cost)
        matched = set()
        for i, j in zip(rows, cols):
            if cost[i, j] < 8.0:
                candidates[j].update(detections[i])
                matched.add(i)
        return matched

    def update(self, detections: list[dict]) -> list[Track]:
        high = [det for det in detections if det["conf"] >= 0.5]
        low = [det for det in detections if 0.15 <= det["conf"] < 0.5]
        for track in self.tracks:
            track.predict()
        matched = self._match(high, self.tracks)
        remaining = [track for track in self.tracks if track.missed]
        self._match(low, remaining)
        for i, det in enumerate(high):
            if i not in matched:
                self.tracks.append(Track(self.next_id, det, self.dt))
                self.next_id += 1
        self.tracks = [track for track in self.tracks if track.missed <= 15]
        # Mantém a caixa por até dois frames sem detecção para evitar piscadas.
        return [track for track in self.tracks if track.missed <= 2]


def detect(model, frame: np.ndarray, depth: np.ndarray,
           camera_profile: str = "dash") -> tuple[list[dict], list[list[float]], list[str]]:
    h, w = frame.shape[:2]
    intr = CameraIntrinsics.for_size(w, h, camera_profile)
    cloud_intr = CameraIntrinsics.for_size(depth.shape[1], depth.shape[0], camera_profile)
    result = model(frame, conf=0.15, imgsz=960, verbose=False)[0]
    detections, boxes, labels = [], [], []
    for box in result.boxes:
        cls = model.names[int(box.cls[0])]
        if cls not in DIMS:
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        width, height = x2 - x1, y2 - y1
        # Ignora o capô quando o detector o confunde com um carro.
        if (y2 > 0.84 * h and abs((x1 + x2) / 2 - w / 2) < 0.22 * w
                and width / max(height, 1) > 2.2):
            continue
        dist = DIMS[cls][1] * intr.fy / max(height, 1.0)
        dh, dw = depth.shape
        xa = max(0, int((x1 + 0.25 * width) * dw / w))
        xb = min(dw, int((x2 - 0.25 * width) * dw / w))
        ya = max(0, int((y1 + 0.30 * height) * dh / h))
        yb = min(dh, int((y1 + 0.75 * height) * dh / h))
        region = depth[ya:yb, xa:xb]
        valid = region[np.isfinite(region) & (region > 0.5) & (region < MAX_DEPTH_M)]
        if valid.size >= 8:
            dist = float(np.percentile(valid, 40))
        lateral = ((x1 + x2) / 2 - intr.cx) * dist / intr.fx
        # Distância na face próxima para posicionar a caixa 3D do objeto.
        fitted = fit_box(np.array([x1, y1, x2, y2]), depth, cloud_intr,
                         DIMS[cls], (w, h))
        detections.append({
            "x": float(fitted.center[0]) if fitted is not None else lateral,
            "y": float(fitted.center[1]) if fitted is not None
                 else dist + DIMS[cls][2] / 2,
            "cls": cls,
            "conf": float(box.conf[0]),
            "fit": fitted,
        })
        boxes.append([x1, y1, x2, y2])
        labels.append(f"{cls} {dist:.1f} m")
    return detections, boxes, labels


def log_vehicle_boxes(rr, tracks: list[Track], road_surface: RoadSurface | None) -> None:
    if not tracks:
        rr.log("world/vehicle_boxes", rr.Clear(recursive=False))
        return
    centers, half_sizes, quaternions, colors, labels = [], [], [], [], []
    for track in tracks:
        if track.missed:
            continue
        centers.append(track.box_center.tolist())
        half_sizes.append(track.box_fit.half_sizes.tolist())
        quaternions.append([0.0, 0.0, np.sin(track.box_yaw / 2),
                            np.cos(track.box_yaw / 2)])
        colors.append(DETECTION_COLORS[track.cls])
        labels.append(f"{track.cls} #{track.id}")
    if not centers:
        rr.log("world/vehicle_boxes", rr.Clear(recursive=False))
        return
    rr.log("world/vehicle_boxes", rr.Boxes3D(
        centers=centers, half_sizes=half_sizes, quaternions=quaternions,
        colors=colors,
        radii=rr.Radius.ui_points(1.5), fill_mode="MajorWireframe",
        labels=labels))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=VIDEO, help="arquivo da dashcam frontal")
    parser.add_argument("--camera-profile", choices=("auto", "dash", "acc"),
                        default="auto", help="calibração aproximada da câmera")
    parser.add_argument("--max-frames", type=int, default=855)
    parser.add_argument("--depth-precision", choices=("fp32", "fp16"),
                        default="fp32", help="precisão da inferência DA2 na GPU")
    parser.add_argument("--cloud-width", type=int, default=640,
                        help="largura da nuvem e do PLY, preservando a proporção do vídeo")
    parser.add_argument("--live-stride", type=int, default=1,
                        help="1 = todos os pontos no Rerun; PLY sempre usa todos")
    parser.add_argument("--ply-width", type=int, default=1280,
                        help="largura do PLY exportado; depth é reamostrado")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="pasta dos snapshots PLY")
    parser.add_argument("--ply-every", type=int, default=30,
                        help="snapshot PLY a cada N frames; 0 desativa")
    parser.add_argument("--splats", action="store_true",
                        help="gera PLY 3DGS para cada snapshot")
    parser.add_argument("--cloud-renderer", choices=("splats", "points"), default="splats",
                        help="splats adaptativos (padrão) ou pontos maiores")
    parser.add_argument("--point-size", type=float, default=3.0,
                        help="raio dos pontos na tela quando --cloud-renderer points")
    parser.add_argument("--splat-scale", type=float, default=1.25,
                        help="cobertura dos splats baseada na distância")
    parser.add_argument("--temporal-frames", type=int, default=10,
                        help="quantos frames anteriores fundir; 0 desativa")
    parser.add_argument("--scene-map", choices=("legacy", "rolling"), default="legacy",
                        help="fusao curta nitida (padrao) ou mapa incremental experimental")
    parser.add_argument("--map-points", type=int, default=120_000,
                        help="limite de pontos estáticos no mapa incremental")
    parser.add_argument("--map-voxel", type=float, default=0.18,
                        help="resolução da fusão estática em metros")
    parser.add_argument("--map-stride", type=int, default=3,
                        help="amostragem de pixels novos para o mapa")
    parser.add_argument("--frame-step", type=int, default=2,
                        help="processa um frame a cada N; preserva o tempo original")
    parser.add_argument("--no-lane-path", action="store_true",
                        help="desativa a faixa azul de direção estimada da dashcam")
    parser.add_argument("--no-road-surface", action="store_true",
                        help="desativa o piso texturizado da estrada visível")
    parser.add_argument("--rrd", type=Path,
                        help="grava Rerun .rrd em vez de abrir o viewer")
    parser.add_argument("--viewer", choices=("web", "native"), default="web",
                        help="web (padrão, localhost:9090) ou janela nativa")
    args = parser.parse_args()
    if (args.max_frames < 1 or args.cloud_width < 64 or args.ply_width < 64
            or args.live_stride < 1 or args.ply_every < 0 or args.point_size <= 0
            or args.splat_scale <= 0 or args.temporal_frames < 0
            or args.frame_step < 1 or args.map_points < 1000
            or args.map_voxel <= 0 or args.map_stride < 1):
        parser.error("max-frames >= 1, cloud-width >= 64, live-stride >= 1, ply-every >= 0")
    if args.splats and args.ply_every == 0:
        parser.error("--splats requer --ply-every maior que zero")
    return args


def _port_ready(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def start_live_web_viewer(viewer: Path, blueprint: Path,
                          server_memory_limit: str = "2GiB") -> tuple[str, str]:
    """Abre o servidor antes do primeiro frame para receber dados ao vivo."""
    for offset in range(30):
        grpc_port, web_port = 9876 + offset, 9090 + offset
        if not _port_ready(grpc_port) and not _port_ready(web_port):
            break
    else:
        raise RuntimeError("Nenhum par de portas Rerun livre")
    process = subprocess.Popen(
        [str(viewer), "--serve-web", str(blueprint.resolve()),
         "--port", str(grpc_port), "--web-viewer-port", str(web_port),
         "--server-memory-limit", server_memory_limit],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Servidor Rerun terminou antes de abrir as portas")
        if _port_ready(grpc_port) and _port_ready(web_port):
            grpc_url = f"rerun+http://127.0.0.1:{grpc_port}/proxy"
            proxy = quote(f"rerun+http://localhost:{grpc_port}/proxy", safe="")
            return f"http://localhost:{web_port}/?url={proxy}", grpc_url
        time.sleep(0.2)
    raise RuntimeError("Servidor web do Rerun não iniciou")


def main() -> None:
    # Evita que a configuração XPU do PyTorch resolva o diretório vazio no WSL.
    os.environ.setdefault("TORCHINDUCTOR_CUTLASS_DIR", "/tmp")
    import rerun as rr

    args = parse_args()
    camera_profile = ("acc" if Path(args.video).stem.lower() == "acc" else "dash")
    if args.camera_profile != "auto":
        camera_profile = args.camera_profile
    hood_fraction = 0.78 if camera_profile == "acc" else 0.92
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Não foi possível abrir a dashcam: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = ByteTracker(args.frame_step / fps)
    scene_map = (OnlineSceneMap(
        max_points=args.map_points, voxel_m=args.map_voxel,
        max_age_frames=round(10 * fps), sample_stride=args.map_stride)
        if args.scene_map == "rolling" else None)
    fusion = (TemporalFusion(max_history=args.temporal_frames,
                             hood_fraction=hood_fraction)
              if scene_map is None and args.temporal_frames else None)
    stabilizer = DepthStabilizer()
    lane_path = None if args.no_lane_path or camera_profile == "acc" else LanePath(camera_profile)
    lane_stop = None if lane_path is None else LeadVehicleStop()
    road_surface = (None if args.no_road_surface or camera_profile == "acc" else
                    RoadSurface(hood_fraction))

    print("Carregando DA2 e YOLO...", flush=True)
    from ultralytics import YOLO
    depth_estimator = DepthEstimator(precision=args.depth_precision)
    detector = YOLO(YOLO_MODEL)
    rr.init("BevTesla DA2")
    web_live = args.rrd is None and args.viewer == "web"
    recording = args.rrd or (args.output_dir / "reality.rrd" if web_live else None)
    web_url = None
    if recording is not None:
        recording.parent.mkdir(parents=True, exist_ok=True)
    if web_live:
        from viewer_blueprint import save_blueprint

        blueprint = args.output_dir / "viewer.rbl"
        save_blueprint(blueprint, immersive=road_surface is not None or camera_profile == "acc")
        viewer = Path(sys.executable).with_name(
            "rerun.exe" if sys.platform == "win32" else "rerun")
        if not viewer.exists():
            raise FileNotFoundError(f"Executável Rerun não encontrado: {viewer}")
        web_url, grpc_url = start_live_web_viewer(viewer, blueprint)
        rr.set_sinks(rr.GrpcSink(grpc_url), rr.FileSink(str(recording)))
    elif recording is not None:
        rr.save(str(recording))
    else:
        viewer = Path(sys.executable).with_name(
            "rerun.exe" if sys.platform == "win32" else "rerun")
        rr.spawn(executable_path=str(viewer) if viewer.exists() else None)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    started = time.monotonic()
    processed = 0
    try:
        for frame_idx in range(args.max_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % args.frame_step:
                continue
            if web_live:
                wait = frame_idx / fps - (time.monotonic() - started)
                if wait > 0:
                    time.sleep(wait)
            frame_started = time.monotonic()
            h, w = frame.shape[:2]
            cloud_w = min(w, args.cloud_width)
            cloud_h = max(1, round(h * cloud_w / w))
            cloud_bgr = cv2.resize(frame, (cloud_w, cloud_h), interpolation=cv2.INTER_AREA)
            depth = depth_estimator.predict(frame, (cloud_w, cloud_h))
            depth = filter_sky_and_hood(cloud_bgr, depth, hood_fraction)
            depth = fill_small_depth_holes(stabilizer.update(cloud_bgr, depth))
            intr = CameraIntrinsics.for_size(cloud_w, cloud_h, camera_profile)
            detections, boxes, labels = detect(detector, frame, depth, camera_profile)
            tracks = tracker.update([det for det in detections if det["fit"] is not None])
            if scene_map is not None:
                map_points, map_colors, moving_points, moving_colors, scene_stats = (
                    scene_map.update(cloud_bgr, depth, boxes, (w, h), intr, frame_idx))
                shown_points = map_points[::args.live_stride]
                shown_colors = map_colors[::args.live_stride]
                old_points, old_colors = map_points, map_colors
            else:
                points, colors = make_cloud(
                    cloud_bgr, depth, intr, max_depth_m=MAX_DEPTH_M)
                if fusion is not None:
                    old_points, old_colors = fusion.update(
                        cloud_bgr, depth, boxes, (w, h), points, colors, intr)
                else:
                    old_points = np.empty((0, 3), np.float32)
                    old_colors = np.empty((0, 3), np.uint8)
                shown_points = points[::args.live_stride]
                shown_colors = colors[::args.live_stride]

            rr.set_time("frame", sequence=frame_idx)
            rr.set_time("video", duration=frame_idx / fps)
            rr.log("camera/front", rr.Image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).compress(85))
            if road_surface is not None:
                road_vertices, road_uv, road_triangles, road_texture = road_surface.update(
                    cloud_bgr, depth, intr, boxes, (w, h))
                rr.log("world/road_surface", rr.Mesh3D(
                    vertex_positions=road_vertices,
                    vertex_texcoords=road_uv,
                    triangle_indices=road_triangles,
                    albedo_texture=road_texture))
                visible = ~road_surface.covers_road_points(shown_points)
                shown_points, shown_colors = shown_points[visible], shown_colors[visible]
            if boxes:
                rr.log("camera/front/detections", rr.Boxes2D(
                    array=boxes, array_format=rr.Box2DFormat.XYXY, labels=labels,
                    colors=[DETECTION_COLORS[det["cls"]] for det in detections]))
            else:
                rr.log("camera/front/detections", rr.Clear(recursive=False))
            if args.cloud_renderer == "splats":
                rgba = np.column_stack((
                    shown_colors, np.full(len(shown_colors), 225, np.uint8)))
                scales = (edge_aware_splat_scales(
                    shown_points, depth, intr, args.live_stride,
                    multiplier=args.splat_scale)
                    if scene_map is None else splat_scales(
                        shown_points, intr, args.live_stride,
                        multiplier=args.splat_scale))
                if scene_map is not None:
                    scales[:, :2] = np.maximum(scales[:, :2], args.map_voxel * 0.8)
                rr.log("world/cloud", rr.GaussianSplats3D(
                    centers=shown_points,
                    scales=scales,
                    colors=rgba))
            else:
                rr.log("world/cloud", rr.Points3D(
                    shown_points, colors=shown_colors,
                    radii=rr.Radius.ui_points(args.point_size)))
            if scene_map is not None:
                if len(moving_points):
                    moving_rgba = np.column_stack((
                        moving_colors, np.full(len(moving_colors), 225, np.uint8)))
                    rr.log("world/movers", rr.GaussianSplats3D(
                        centers=moving_points,
                        scales=splat_scales(moving_points, intr, args.map_stride,
                                            multiplier=args.splat_scale),
                        colors=moving_rgba))
                else:
                    rr.log("world/movers", rr.Clear(recursive=False))
            elif len(old_points):
                if road_surface is not None:
                    old_visible = ~road_surface.covers_road_points(old_points)
                    display_old_points = old_points[old_visible]
                    display_old_colors = old_colors[old_visible]
                else:
                    display_old_points, display_old_colors = old_points, old_colors
                if len(display_old_points):
                    old_rgba = np.column_stack((
                        display_old_colors, np.full(len(display_old_colors), 120, np.uint8)))
                    rr.log("world/observed_history", rr.GaussianSplats3D(
                        centers=display_old_points,
                        scales=splat_scales(display_old_points, intr, 1, multiplier=1.0),
                        colors=old_rgba))
                else:
                    rr.log("world/observed_history", rr.Clear(recursive=False))
            else:
                rr.log("world/observed_history", rr.Clear(recursive=False))
            log_vehicle_boxes(rr, tracks, road_surface)
            if lane_path is not None:
                lane = lane_path.update(frame, boxes)
                if lane is None:
                    rr.log("world/lane_path", rr.Clear(recursive=False))
                else:
                    if road_surface is not None:
                        lane[:, 2] = road_surface.road_height(lane[:, 1]) + 0.025
                    road_z = (float(road_surface.road_height(np.array([15.0]))[0])
                              if road_surface is not None else -0.5)
                    lane = lane_stop.update(
                        lane, boxes, [det["cls"] for det in detections],
                        intr, (w, h), road_z)
                    if lane is None:
                        rr.log("world/lane_path", rr.Clear(recursive=False))
                    else:
                        vertices, triangles, lane_colors = ribbon_mesh(lane)
                        rr.log("world/lane_path", rr.Mesh3D(
                            vertex_positions=vertices,
                            triangle_indices=triangles,
                            vertex_colors=lane_colors,
                            albedo_factor=[255, 255, 255, 175]))
            rr.log("metrics/objects", rr.Scalars(len(tracks)))
            if scene_map is not None:
                rr.log("metrics/map_points", rr.Scalars(scene_stats.map_points))
                rr.log("metrics/odometry_inliers", rr.Scalars(scene_stats.inliers))
            else:
                rr.log("metrics/history_points", rr.Scalars(len(old_points)))

            if args.ply_every and frame_idx % args.ply_every == 0:
                ply = args.output_dir / f"frame_{frame_idx:06d}.ply"
                export_w = min(w, args.ply_width)
                export_h = max(1, round(h * export_w / w))
                if scene_map is None and (export_w, export_h) == (cloud_w, cloud_h):
                    export_points, export_colors = points, colors
                else:
                    export_frame = cv2.resize(
                        frame, (export_w, export_h), interpolation=cv2.INTER_AREA)
                    export_depth = cv2.resize(
                        depth, (export_w, export_h), interpolation=cv2.INTER_LINEAR)
                    export_points, export_colors = make_cloud(
                        export_frame, export_depth,
                        CameraIntrinsics.for_size(export_w, export_h, camera_profile),
                        max_depth_m=MAX_DEPTH_M)
                completed_points = np.concatenate((export_points, old_points))
                completed_colors = np.concatenate((export_colors, old_colors))
                write_ply(ply, completed_points, completed_colors)
                if args.splats and len(completed_points) >= 5:
                    write_splat_ply(args.output_dir / f"frame_{frame_idx:06d}_splat.ply",
                                    completed_points, completed_colors)
                print(f"frame {frame_idx}: {len(export_points):,} atuais + "
                      f"{len(old_points):,} no mapa -> {ply}", flush=True)
            processed += 1
            if web_url is not None and processed == 1:
                stream = rr.get_data_recording()
                if stream is not None:
                    stream.flush(timeout_sec=5.0)
                print(f"Rerun ao vivo: {web_url}", flush=True)
            if processed == 1 or processed % 15 == 0:
                elapsed = time.monotonic() - started
                frame_ms = (time.monotonic() - frame_started) * 1000
                map_info = (f", mapa={scene_stats.map_points:,}, "
                            f"PnP={scene_stats.inliers}, resets={scene_stats.resets}"
                            if scene_map is not None else
                            f", histórico={len(old_points):,}")
                print(f"frame {frame_idx}: {frame_ms:.0f} ms, "
                      f"{processed / max(elapsed, 1e-3):.1f} fps{map_info}",
                      flush=True)
    finally:
        cap.release()
        rr.disconnect()
    print(f"Rerun concluído: {processed} frames; nenhuma saída MP4 gerada.")
    if web_url is not None:
        print(f"A gravação permanece acessível em: {web_url}", flush=True)


if __name__ == "__main__":
    main()
