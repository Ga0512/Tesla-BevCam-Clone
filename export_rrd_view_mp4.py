"""Exporta a vista 3D completa de um RRD para MP4, sem alterar a cena.

O viewer recebe o RRD original inteiro. Assim, caixas, carro, céu, histórico e
splats aparecem exatamente como na gravação, inclusive no último quadro.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

import rerun.blueprint as rrb
from rerun.experimental import ViewerClient


APP_ID = "BevTesla AV2 historico local visual sem fantasmas GTA completo"


def gta_blueprint(eye: tuple[float, float, float],
                  target: tuple[float, float, float]) -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Spatial3DView(
            name="Reality View GTA", origin="/world",
            background=[42, 50, 60],
            line_grid=rrb.LineGrid3D(visible=False),
            eye_controls=rrb.EyeControls3D(
                position=eye,
                look_target=target,
                eye_up=(0.0, 0.0, 1.0))),
        rrb.TimePanel(timeline="frame", play_state="paused",
                      state=rrb.PanelState.Hidden),
        collapse_panels=True,
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _connect(port: int, process: subprocess.Popen,
             timeout_s: float = 45.0) -> ViewerClient:
    deadline = time.monotonic() + timeout_s
    url = f"rerun+http://127.0.0.1:{port}/proxy"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Viewer Rerun encerrou com código {process.returncode}")
        try:
            return ViewerClient.connect(url)
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("Viewer Rerun não respondeu")


def _loaded_last_frame(client: ViewerClient, expected_last: int,
                       timeout_s: float = 120.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = client.get_state()
        for recording in state.recordings:
            for timeline in recording.timelines:
                if timeline.name == "frame" and timeline.end is not None:
                    last = int(timeline.end)
                    if last >= expected_last and not state.loading:
                        return last
        time.sleep(0.25)
    raise TimeoutError(f"RRD não carregou até o quadro {expected_last}")


def _view_id(client: ViewerClient):
    for _ in range(100):
        views = client.get_state().views
        matches = [view for view in views
                   if view.view_class == "3D" and view.visible]
        if matches:
            return matches[0].view_id
        time.sleep(0.1)
    raise RuntimeError("Vista 3D não apareceu no viewer")


def _wait_time(client: ViewerClient, frame: int,
               timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for recording in client.get_state().recordings:
            if (recording.current_timeline == "frame"
                    and recording.current_time == frame):
                return
        time.sleep(0.02)
    raise TimeoutError(f"Viewer não selecionou o quadro {frame}")


def export(args: argparse.Namespace) -> None:
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Saída já existe: {output}")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames deve ser positivo")
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("FPS e dimensões devem ser positivos")
    if not all(math.isfinite(value) for value in (*args.eye, *args.target)):
        raise ValueError("Coordenadas da câmera devem ser finitas")
    if args.eye == args.target:
        raise ValueError("A câmera deve estar afastada do alvo")
    ffmpeg = shutil.which(args.ffmpeg)
    if ffmpeg is None:
        raise FileNotFoundError(f"ffmpeg não encontrado: {args.ffmpeg}")
    viewer_exe = args.rerun.resolve()
    if not viewer_exe.is_file():
        raise FileNotFoundError(viewer_exe)

    output.parent.mkdir(parents=True, exist_ok=True)
    layout = output.with_suffix(".rbl")
    temporary = output.with_suffix(".part.mp4")
    preview = output.with_suffix(".preview.png")
    if temporary.exists():
        temporary.unlink()
    gta_blueprint(args.eye, args.target).save(args.app_id, layout)

    port = _free_port()
    viewer = subprocess.Popen(
        [str(viewer_exe), "--headless", "--port", str(port),
         "--window-size", f"{args.width}x{args.height}",
         "--memory-limit", "6GiB", "--server-memory-limit", "6GiB"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    client: ViewerClient | None = None
    encoder: subprocess.Popen | None = None
    try:
        client = _connect(port, viewer)
        client.set_settings({"show_notification_toasts": False})
        opened = client.open([str(layout), str(source)])
        if not opened.store_ids:
            raise RuntimeError("RRD não abriu no viewer")
        last = _loaded_last_frame(client, args.expected_frames - 1)
        count = last + 1 if args.max_frames is None else min(last + 1, args.max_frames)
        view_id = _view_id(client)
        # O índice já chegou ao fim, mas a primeira pintura pode vir atrasada.
        time.sleep(1.0)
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
        for frame in range(count):
            client.set_time("frame", sequence=frame, play_state="paused")
            _wait_time(client, frame)
            time.sleep(0.08)
            png = client.take_screenshot(view_id=view_id)
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError(f"Quadro {frame}: PNG inválido")
            if frame == 0:
                preview.write_bytes(png)
                print(f"Preview: {preview}", flush=True)
            if frame < 3:
                print(f"Quadro {frame}: sha256={hashlib.sha256(png).hexdigest()[:12]}",
                      flush=True)
            assert encoder.stdin is not None
            encoder.stdin.write(png)
            if (frame + 1) % 25 == 0 or frame + 1 == count:
                print(f"Capturados {frame + 1}/{count} quadros", flush=True)
        assert encoder.stdin is not None
        encoder.stdin.close()
        assert encoder.stderr is not None
        errors = encoder.stderr.read().decode("utf-8", errors="replace")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg falhou: {errors}")
        temporary.replace(output)
        print(f"MP4 concluído: {output} | {count} quadros | "
              f"{count / args.fps:.2f} s a {args.fps} fps", flush=True)
    finally:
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
                        default=local_app / "av2_full_gta/reality.rrd")
    parser.add_argument("--output", type=Path,
                        default=local_app / "av2_full_gta/reality_gta.mp4")
    parser.add_argument("--rerun", type=Path,
                        default=local_app / "viewer-venv311/Scripts/rerun.exe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--app-id", default=APP_ID)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--eye", nargs=3, type=float, default=(0.0, -8.0, 4.2),
                        metavar=("X", "Y", "Z"),
                        help="Posição da câmera virtual em metros")
    parser.add_argument("--target", nargs=3, type=float, default=(0.0, 14.0, 0.0),
                        metavar=("X", "Y", "Z"),
                        help="Ponto para o qual a câmera olha em metros")
    parser.add_argument("--expected-frames", type=int, default=319)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.eye = tuple(args.eye)
    args.target = tuple(args.target)
    export(args)


if __name__ == "__main__":
    main()
