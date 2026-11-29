"""Exporta a vista GTA de um RRD sem carregar a gravação inteira no viewer.

Lê os blocos do RRD em sequência e envia apenas o quadro atual ao Rerun.
O limite de memória do viewer e a RAM disponível são acompanhados a cada quadro.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import psutil
import rerun as rr
import rerun.blueprint as rrb
from rerun.chunk import Chunk, RrdReader

from export_reality_mp4 import (
    connect_viewer, free_port, spatial_view_id, wait_for_frame,
)
from rerun_relay import STATIC_PATHS, SPLAT_PREFIX, no_log_time


EXTRA_PATHS = {
    "/world/observed_history",
    "/world/retained_objects",
    "/world/tracked_objects",
    "/world/estimated_near_ground",
}


def gta_blueprint(eye: tuple[float, float, float],
                  target: tuple[float, float, float], fps: int) -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Spatial3DView(
            name="Reality View GTA", origin="/world",
            background=[42, 50, 60],
            line_grid=rrb.LineGrid3D(visible=False),
            eye_controls=rrb.EyeControls3D(
                position=eye, look_target=target, eye_up=(0.0, 0.0, 1.0))),
        rrb.TimePanel(timeline="frame", play_state="paused", fps=float(fps),
                      state=rrb.PanelState.Hidden),
        collapse_panels=True,
    )


def iter_scene_frames(source: Path, max_frames: int | None = None,
                      start_frame: int = 0, camera: str | None = None):
    """Entrega todos os elementos 3D de cada quadro, com memória limitada.

As imagens de /camera não são necessárias para a captura da vista /world.
Cada Clear original é preservado para remover objetos que desapareceram.
"""
    static: list[Chunk] = []
    selected_path = SPLAT_PREFIX + camera if camera else None
    expected_cameras = 1 if camera else 8
    current_frame: int | None = None
    current: list[Chunk] = []
    camera_paths: set[str] = set()

    reader = RrdReader(source)
    try:
        # O manifesto permite pular JPEGs das câmeras sem descomprimi-los.
        chunks = reader.store().stream().filter(content="/world/**")
    except ValueError:
        chunks = reader.stream()
    for chunk in chunks:
        path = chunk.entity_path
        if path in STATIC_PATHS:
            static.append(no_log_time(chunk))
            continue
        if selected_path is not None:
            # A comparação monocular usa só os splats da câmera escolhida.
            # Histórico, objetos retidos e caixas do replay 360° não entram.
            if path != selected_path:
                continue
        elif not (path.startswith(SPLAT_PREFIX) or path in EXTRA_PATHS):
            continue
        batch = chunk.to_record_batch()
        if "frame" not in batch.schema.names:
            continue
        frame = int(batch.column("frame")[0].as_py())
        if frame < start_frame:
            continue
        if current_frame is None:
            if frame != start_frame:
                raise ValueError(f"Primeiro quadro {frame}; esperado {start_frame}")
            current_frame = frame
        elif frame != current_frame:
            if frame != current_frame + 1:
                raise ValueError(f"Lacuna entre quadros {current_frame} e {frame}")
            if len(camera_paths) != expected_cameras:
                raise ValueError(f"Quadro {current_frame}: {len(camera_paths)} câmeras")
            yield current_frame, static, current
            if max_frames is not None and frame >= max_frames:
                return
            current_frame = frame
            current = []
            camera_paths = set()
        current.append(chunk)
        if path.startswith(SPLAT_PREFIX):
            camera_paths.add(path)

    if current_frame is not None:
        if len(camera_paths) != expected_cameras:
            raise ValueError(f"Quadro {current_frame}: {len(camera_paths)} câmeras")
        yield current_frame, static, current


def memory_state(viewer: subprocess.Popen) -> tuple[float, float]:
    """Retorna RSS do viewer e RAM física livre em GiB."""
    process = psutil.Process(viewer.pid)
    rss = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.Error:
            pass
    return rss / 2**30, psutil.virtual_memory().available / 2**30


def start_viewer(args: argparse.Namespace):
    """Abre uma gravação temporária para um pequeno segmento do MP4."""
    port = free_port()
    viewer = subprocess.Popen(
        [str(args.rerun), "--headless", "--port", str(port),
         "--window-size", f"{args.width}x{args.height}",
         "--memory-limit", "1GiB", "--server-memory-limit", "1GiB"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        client = connect_viewer(port, viewer)
        client.set_settings({"show_notification_toasts": False})
        rr.init("BevTesla Reality View MP4 streaming", recording_id=uuid.uuid4().hex)
        rr.set_sinks(rr.GrpcSink(client.url))
        rr.send_blueprint(gta_blueprint(args.eye, args.target, args.fps),
                          make_active=True)
        return viewer, client
    except Exception:
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait(timeout=10)
        raise


def stop_viewer(viewer: subprocess.Popen | None) -> None:
    """Fecha somente o viewer headless deste exportador."""
    try:
        rr.disconnect()
    except Exception:
        pass
    if viewer is not None and viewer.poll() is None:
        viewer.terminate()
        viewer.wait(timeout=10)
    gc.collect()


def export(args: argparse.Namespace) -> None:
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.overwrite:
        raise FileExistsError(output)
    if args.start_frame < 0:
        raise ValueError("--start-frame deve ser não negativo")
    if args.max_frames is not None and args.max_frames <= args.start_frame:
        raise ValueError("--max-frames deve exceder --start-frame")
    if args.segment_frames < 1:
        raise ValueError("--segment-frames deve ser positivo")
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("FPS e dimensões devem ser positivos")
    if not all(math.isfinite(value) for value in (*args.eye, *args.target)):
        raise ValueError("Coordenadas da câmera inválidas")
    if args.eye == args.target:
        raise ValueError("A câmera deve estar afastada do alvo")
    if psutil.virtual_memory().available / 2**30 < args.min_free_gb:
        raise MemoryError("RAM livre abaixo do limite antes de iniciar")
    ffmpeg = shutil.which(args.ffmpeg)
    if ffmpeg is None:
        raise FileNotFoundError(args.ffmpeg)
    if not args.rerun.is_file():
        raise FileNotFoundError(args.rerun)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".stream.part.mp4")
    if temporary.exists():
        temporary.unlink()
    preview = output.with_suffix(".preview.png")
    viewer: subprocess.Popen | None = None
    encoder: subprocess.Popen | None = None
    client = None
    peak_viewer_gb = 0.0
    min_free_gb = float("inf")
    try:
        encoder = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "image2pipe", "-vcodec", "png",
             "-framerate", str(args.fps), "-i", "pipe:0", "-an",
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             "-f", "mp4", str(temporary)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        count = 0
        view_id = None
        for frame, static, scene in iter_scene_frames(source, args.max_frames,
                                                      args.start_frame,
                                                      args.camera):
            if count % args.segment_frames == 0:
                if viewer is not None:
                    stop_viewer(viewer)
                    viewer = None
                    client = None
                    view_id = None
                free_gb = psutil.virtual_memory().available / 2**30
                if free_gb < args.min_free_gb:
                    raise MemoryError(f"RAM livre {free_gb:.2f} GiB antes do novo viewer")
                viewer, client = start_viewer(args)
                print(f"Viewer temporário para quadros {frame}–"
                      f"{frame + args.segment_frames - 1} | livre={free_gb:.2f} GiB",
                      flush=True)
            assert viewer is not None and client is not None
            viewer_gb, free_gb = memory_state(viewer)
            peak_viewer_gb = max(peak_viewer_gb, viewer_gb)
            min_free_gb = min(min_free_gb, free_gb)
            if free_gb < args.min_free_gb:
                raise MemoryError(f"RAM livre {free_gb:.2f} GiB; "
                                  f"limite {args.min_free_gb:.2f} GiB")
            rr.send_chunks([*static, *scene] if count % args.segment_frames == 0
                           else scene)
            stream = rr.get_data_recording()
            if stream is not None:
                stream.flush(timeout_sec=30.0)
            wait_for_frame(client, frame)
            client.set_time("frame", sequence=frame, play_state="paused")
            if view_id is None:
                view_id = spatial_view_id(client)
            time.sleep(0.08)
            png = client.take_screenshot(view_id=view_id)
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError(f"Quadro {frame}: PNG inválido")
            if count == 0:
                preview.write_bytes(png)
                print(f"Preview: {preview}", flush=True)
            if count < 3:
                print(f"Quadro {frame}: sha256={hashlib.sha256(png).hexdigest()[:12]} "
                      f"| blocos 3D={len(scene)} | viewer={viewer_gb:.2f} GiB "
                      f"| livre={free_gb:.2f} GiB", flush=True)
                if args.save_first_frames:
                    output.with_name(f"{output.stem}.frame{frame:03}.png").write_bytes(png)
            assert encoder.stdin is not None
            encoder.stdin.write(png)
            count += 1
            viewer_gb, free_gb = memory_state(viewer)
            peak_viewer_gb = max(peak_viewer_gb, viewer_gb)
            min_free_gb = min(min_free_gb, free_gb)
            if free_gb < args.min_free_gb:
                raise MemoryError(f"RAM livre {free_gb:.2f} GiB após quadro {frame}")
            if count % 25 == 0:
                print(f"Capturados {count} quadros | pico viewer={peak_viewer_gb:.2f} GiB "
                      f"| mínima livre={min_free_gb:.2f} GiB", flush=True)
        if count == 0:
            raise RuntimeError("RRD não contém quadros")
        assert encoder.stdin is not None and encoder.stderr is not None
        encoder.stdin.close()
        errors = encoder.stderr.read().decode("utf-8", errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg falhou: {errors}")
        temporary.replace(output)
        if viewer is not None:
            viewer_gb, free_gb = memory_state(viewer)
            peak_viewer_gb = max(peak_viewer_gb, viewer_gb)
            min_free_gb = min(min_free_gb, free_gb)
        print(f"MP4 concluído: {output} | {count} quadros | "
              f"{count / args.fps:.2f}s a {args.fps}fps | "
              f"pico viewer={peak_viewer_gb:.2f}GiB | "
              f"mínima RAM livre={min_free_gb:.2f}GiB", flush=True)
    finally:
        stop_viewer(viewer)
        if encoder is not None and encoder.poll() is None:
            encoder.terminate()
            encoder.wait(timeout=10)


def main() -> None:
    local = Path(os.environ.get("LOCALAPPDATA", ".")) / "BevTesla"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=local / "av2_full_gta/reality.rrd")
    parser.add_argument("--output", type=Path,
                        default=local / "av2_full_gta/reality_gta_wide.mp4")
    parser.add_argument("--rerun", type=Path,
                        default=local / "viewer-venv311/Lib/site-packages/rerun_cli/rerun.exe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--eye", nargs=3, type=float, default=(0.0, -13.0, 6.0))
    parser.add_argument("--target", nargs=3, type=float, default=(0.0, 8.0, 0.0))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--camera", default=None,
                        help="Usa apenas os splats desta câmera, sem histórico ou caixas 360°")
    parser.add_argument("--segment-frames", type=int, default=12,
                        help="Reinicia somente o viewer de exportação após N quadros")
    parser.add_argument("--min-free-gb", type=float, default=2.0)
    parser.add_argument("--save-first-frames", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.eye = tuple(args.eye)
    args.target = tuple(args.target)
    export(args)


if __name__ == "__main__":
    main()
