"""Grava a Reality View nativa do Rerun como MP4, quadro a quadro."""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import shutil
import socket
import subprocess
import time
import uuid

import rerun as rr
import rerun.blueprint as rrb
from rerun.experimental import ViewerClient

from rerun_relay import iter_frames


FPS = 20


def blueprint(eye: tuple[float, float, float],
              target: tuple[float, float, float]) -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Spatial3DView(
            name="Reality View",
            origin="/world",
            background=[42, 50, 60],
            line_grid=rrb.LineGrid3D(visible=False),
            eye_controls=rrb.EyeControls3D(
                position=eye, look_target=target, eye_up=(0.0, 0.0, 1.0))),
        rrb.TimePanel(timeline="frame", play_state="paused", fps=float(FPS),
                      state=rrb.PanelState.Hidden),
        collapse_panels=True,
    )


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def connect_viewer(port: int, process: subprocess.Popen,
                   timeout: float = 45.0) -> ViewerClient:
    deadline = time.monotonic() + timeout
    url = f"rerun+http://127.0.0.1:{port}/proxy"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Rerun terminou com codigo {process.returncode}")
        try:
            return ViewerClient.connect(url)
        except Exception:
            time.sleep(0.3)
    raise TimeoutError("Viewer Rerun nao respondeu em 45 segundos")


def spatial_view_id(client: ViewerClient) -> uuid.UUID:
    for _ in range(100):
        views = client.get_state().views
        matches = [view for view in views
                   if view.view_class == "3D" and view.visible]
        if matches:
            return matches[0].view_id
        time.sleep(0.1)
    raise RuntimeError("Vista 3D nao apareceu no viewer")


def wait_for_frame(client: ViewerClient, frame: int,
                   timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get_state()
        for recording in state.recordings:
            for timeline in recording.timelines:
                if timeline.name == "frame" and timeline.end is not None:
                    if timeline.end >= frame:
                        return
        time.sleep(0.05)
    raise TimeoutError(f"Viewer nao recebeu o quadro {frame}")


def export(args: argparse.Namespace) -> None:
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    if not args.rerun.is_file():
        raise FileNotFoundError(args.rerun)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Saida ja existe: {args.output}")
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("FPS e dimensoes devem ser positivos")
    ffmpeg = shutil.which(args.ffmpeg)
    if ffmpeg is None:
        raise FileNotFoundError(f"ffmpeg nao encontrado: {args.ffmpeg}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".part.mp4")
    if temporary.exists():
        temporary.unlink()
    preview = args.output.with_suffix(".preview.png")
    port = free_port()
    viewer = subprocess.Popen(
        [str(args.rerun), "--headless", "--port", str(port),
         "--window-size", f"{args.width}x{args.height}",
         "--memory-limit", "2GiB", "--server-memory-limit", "1GiB"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    encoder: subprocess.Popen | None = None
    client: ViewerClient | None = None
    previous_toasts: bool | None = None
    try:
        client = connect_viewer(port, viewer)
        previous_toasts = bool(client.get_settings()["show_notification_toasts"])
        client.set_settings({"show_notification_toasts": False})
        rr.init("BevTesla Reality View MP4", recording_id=uuid.uuid4().hex)
        rr.set_sinks(rr.GrpcSink(client.url))
        rr.send_blueprint(
            blueprint((0.0, -11.5, 5.6), (0.0, 17.0, 0.0)),
            make_active=True,
        )
        encoder = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "image2pipe", "-vcodec", "png", "-framerate", str(args.fps),
             "-i", "pipe:0", "-an", "-vf",
             "crop=iw:ih-20:0:20,pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-c:v", "libx264", "-preset", "medium",
             "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             "-f", "mp4", str(temporary)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        count = 0
        view_id = None
        for frame, static, splats in iter_frames(args.source, args.max_frames):
            rr.send_chunks([*static, splats])
            stream = rr.get_data_recording()
            if stream is not None:
                stream.flush(timeout_sec=30.0)
            wait_for_frame(client, frame)
            client.set_time("frame", sequence=frame, play_state="paused")
            if view_id is None:
                view_id = spatial_view_id(client)
            png = client.take_screenshot(view_id=view_id)
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError(f"Quadro {frame}: screenshot PNG invalido")
            if frame == 0:
                preview.write_bytes(png)
                print(f"Preview: {preview}", flush=True)
            assert encoder.stdin is not None
            encoder.stdin.write(png)
            count += 1
            if count % 25 == 0:
                print(f"Capturados {count} quadros", flush=True)
        if count == 0:
            raise RuntimeError("RRD nao contem quadros")
        assert encoder.stdin is not None
        encoder.stdin.close()
        assert encoder.stderr is not None
        errors = encoder.stderr.read().decode("utf-8", errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg falhou: {errors}")
        temporary.replace(args.output)
        print(f"MP4 concluido: {args.output} | {count} quadros | "
              f"{count / args.fps:.2f} s a {args.fps} fps", flush=True)
    finally:
        try:
            rr.disconnect()
        except Exception:
            pass
        if client is not None and previous_toasts is not None:
            try:
                client.set_settings({"show_notification_toasts": previous_toasts})
            except Exception:
                pass
        if encoder is not None and encoder.poll() is None:
            encoder.terminate()
            encoder.wait(timeout=10)
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait(timeout=10)


def main() -> None:
    local_app = Path(os.environ.get("LOCALAPPDATA", ".")) / "BevTesla"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=local_app / "reality_full.rrd")
    parser.add_argument("--output", type=Path,
                        default=Path("pointclouds/av2_full_fast/tesla_height.mp4"))
    parser.add_argument("--rerun", type=Path,
                        default=local_app / "viewer-venv311/Lib/site-packages/"
                        "rerun_cli/rerun.exe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--overwrite", action="store_true")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
