"""Reproduz os splats originais no Rerun, um quadro completo por vez."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, urlsplit

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
from rerun.chunk import Chunk, RrdReader


APP_ID = "BevTesla AV2 todos os quadros"
SPLAT_PREFIX = "/world/splats/"
SPLAT_EXTRA = {"/world/estimated_near_ground", "/world/observed_history"}
STATIC_PATHS = {"/world", "/world/sky", "/world/ego", "/world/ego/model"}
SPLAT_FIELDS = (
    "GaussianSplats3D:centers", "GaussianSplats3D:colors",
    "GaussianSplats3D:quaternions", "GaussianSplats3D:scales",
)


def blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Spatial3DView(
            name="Reality View 360°", origin="/world",
            background=[42, 50, 60],
            line_grid=rrb.LineGrid3D(visible=False),
            eye_controls=rrb.EyeControls3D(
                position=(0.0, -6.0, 3.5),
                look_target=(0.0, 14.0, 0.0),
                eye_up=(0.0, 0.0, 1.0))),
        rrb.TimePanel(timeline="frame", fps=20.0, play_state="following",
                      loop_mode="off"),
        collapse_panels=True,
    )


def no_log_time(chunk: Chunk) -> Chunk:
    """Remove o relógio de processamento, que tem lacunas de horas."""
    batch = chunk.to_record_batch()
    index = batch.schema.get_field_index("log_time")
    if index < 0:
        return chunk
    return Chunk.from_record_batch(batch.remove_column(index))[0]


def merge_splats(chunks: list[Chunk]) -> Chunk:
    """Junta as oito câmeras e fusão em uma atualização Rerun atômica."""
    camera_chunks = [chunk for chunk in chunks
                     if chunk.entity_path.startswith(SPLAT_PREFIX)]
    if len(camera_chunks) != 8:
        raise ValueError(f"Esperadas oito câmeras; recebidas {len(camera_chunks)}")
    ordered = camera_chunks + [chunk for chunk in chunks
                               if chunk.entity_path in SPLAT_EXTRA
                               and "GaussianSplats3D:centers"
                               in chunk.to_record_batch().schema.names]
    template = camera_chunks[0].to_record_batch()
    fields = [template.schema.field(name) for name in
              ("rerun.controls.RowId", "frame", "video", *SPLAT_FIELDS)]
    arrays = [template.column(name) for name in
              ("rerun.controls.RowId", "frame", "video")]
    for name in SPLAT_FIELDS:
        parts = []
        for chunk in ordered:
            batch = chunk.to_record_batch()
            if name in batch.schema.names:
                parts.append(batch.column(name)[0].values)
            elif name == "GaussianSplats3D:quaternions":
                count = len(batch.column("GaussianSplats3D:centers")[0].values)
                identity = np.tile(np.array([0, 0, 0, 1], np.float32), count)
                parts.append(pa.FixedSizeListArray.from_arrays(
                    pa.array(identity), type=template.schema.field(name).type.value_type))
            else:
                raise ValueError(f"{chunk.entity_path} sem {name}")
        values = pa.concat_arrays(parts)
        arrays.append(pa.ListArray.from_arrays(
            pa.array([0, len(values)], type=pa.int32()), values,
            type=template.schema.field(name).type))
    metadata = dict(template.schema.metadata or {})
    metadata[b"rerun:entity_path"] = b"/world/splats_live"
    schema = pa.schema(fields, metadata=metadata)
    merged = pa.RecordBatch.from_arrays(arrays, schema=schema)
    return Chunk.from_record_batch(merged)[0]


def iter_frames(source: Path, max_frames: int | None = None):
    """Lê o arquivo sequencialmente sem carregar os 5 GB na memória."""
    static = []
    current_frame = None
    current_chunks = []
    current_paths = set()
    for chunk in RrdReader(source).stream():
        path = chunk.entity_path
        if path in STATIC_PATHS:
            static.append(no_log_time(chunk))
            continue
        if not path.startswith(SPLAT_PREFIX) and path not in SPLAT_EXTRA:
            continue
        batch = chunk.to_record_batch()
        if "frame" not in batch.schema.names:
            continue
        frame = int(batch.column("frame")[0].as_py())
        if max_frames is not None and frame >= max_frames:
            break
        if current_frame is None:
            if frame != 0:
                raise ValueError(f"Primeiro quadro é {frame}, esperado zero")
            current_frame = frame
        if frame != current_frame:
            if frame != current_frame + 1:
                raise ValueError(f"Lacuna de {current_frame} para {frame}")
            yield current_frame, static if current_frame == 0 else [], merge_splats(current_chunks)
            current_frame = frame
            current_chunks = []
            current_paths = set()
        if path not in current_paths:
            current_chunks.append(chunk)
            current_paths.add(path)
    if current_frame is not None:
        yield current_frame, static if current_frame == 0 else [], merge_splats(current_chunks)


def wait_for_port(port: int, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"Porta {port} não abriu")


class ViewerServer:
    """Mantém o viewer em processo próprio para limpar a gravação ao reiniciar."""

    def __init__(self, executable: Path, layout: Path,
                 grpc_port: int, web_port: int, memory_limit: str):
        self.executable = executable
        self.layout = layout
        self.grpc_port = grpc_port
        self.web_port = web_port
        self.memory_limit = memory_limit
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()

    def start(self) -> None:
        with self.lock:
            self.process = subprocess.Popen(
                [str(self.executable), "--serve-web", str(self.layout),
                 "--port", str(self.grpc_port), "--web-viewer-port", str(self.web_port),
                 "--server-memory-limit", self.memory_limit],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                wait_for_port(self.grpc_port)
                wait_for_port(self.web_port)
            except Exception:
                self.process.terminate()
                self.process.wait(timeout=5)
                self.process = None
                raise

    def stop(self) -> None:
        with self.lock:
            process = self.process
            self.process = None
            if process is None or process.poll() is not None:
                return
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

    def restart(self) -> None:
        self.stop()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            self.grpc_port = probe.getsockname()[1]
        self.start()


class ControlHandler(BaseHTTPRequestHandler):
    relay = None
    viewer_url = ""
    web_dir = Path(__file__).resolve().parent / "rerun_live_web"

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/status":
            payload = json.dumps(self.relay.status()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path == "/config.json":
            payload = json.dumps({"viewer_url": self.relay.viewer_url()}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/style.css": ("style.css", "text/css; charset=utf-8")}
        if path not in static:
            self.send_error(404)
            return
        filename, mime = static[path]
        data = (self.web_dir / filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path == "/restart":
            if not self.relay.restart():
                self.send_error(409, "Reinicio em andamento")
                return
            self.send_response(204)
            self.end_headers()
            return
        if path != "/start":
            self.send_error(404)
            return
        if not self.relay.start():
            self.send_error(409, "Já iniciado")
            return
        self.send_response(204)
        self.end_headers()


class Relay:
    def __init__(self, source: Path, url: str, fps: float, max_frames: int | None,
                 viewer: ViewerServer):
        self.source = source
        self.url = url
        self.fps = fps
        self.max_frames = max_frames
        self.viewer = viewer
        self.frame = -1
        self.state = "Aguardando"
        self.error = ""
        self.generation = 0
        self.thread: threading.Thread | None = None
        self.stop_event: threading.Event | None = None
        self.lock = threading.Lock()

    def status(self) -> dict:
        with self.lock:
            return {"state": self.state, "frame": self.frame,
                    "error": self.error, "generation": self.generation}

    def viewer_url(self) -> str:
        source = quote(self.url, safe="")
        return f"http://127.0.0.1:{self.viewer.web_port}/?url={source}"

    def start(self) -> bool:
        with self.lock:
            if self.state != "Aguardando":
                return False
            self.state = "Enviando"
            self.frame = -1
            self.error = ""
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self.run,
                                           args=(self.stop_event,), daemon=True)
            worker = self.thread
        worker.start()
        return True

    def restart(self) -> bool:
        """Interrompe o envio e libera um novo inicio apos o viewer recarregar."""
        with self.lock:
            if self.state == "Reiniciando":
                return False
            self.state = "Reiniciando"
            worker = self.thread
            stop_event = self.stop_event
            if stop_event is not None:
                stop_event.set()
        threading.Thread(target=self._finish_restart,
                         args=(worker,), daemon=True).start()
        return True

    def _finish_restart(self, worker: threading.Thread | None) -> None:
        try:
            if worker is not None:
                worker.join()
            self.viewer.restart()
            with self.lock:
                self.url = f"rerun+http://127.0.0.1:{self.viewer.grpc_port}/proxy"
                self.thread = None
                self.stop_event = None
                self.frame = -1
                self.error = ""
                self.generation += 1
                self.state = "Aguardando"
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.state = "Erro"
            print(f"Reinicio do viewer falhou: {exc}", flush=True)

    def run(self, stop_event: threading.Event) -> None:
        try:
            # Um identificador novo impede misturar indices com a reproducao anterior.
            rr.init(APP_ID, recording_id=uuid.uuid4().hex)
            rr.set_sinks(rr.GrpcSink(self.url))
            rr.send_blueprint(blueprint(), make_active=True)
            last_sent = None
            for frame, static, merged in iter_frames(self.source, self.max_frames):
                if stop_event.is_set():
                    break
                if last_sent is not None:
                    delay = last_sent + 1.0 / self.fps - time.monotonic()
                    if delay > 0 and stop_event.wait(delay):
                        break
                if stop_event.is_set():
                    break
                rr.send_chunks([*static, merged])
                stream = rr.get_data_recording()
                if stream is not None:
                    stream.flush(timeout_sec=30.0)
                if stop_event.is_set():
                    break
                last_sent = time.monotonic()
                with self.lock:
                    self.frame = frame
            if not stop_event.is_set():
                with self.lock:
                    self.state = "Concluído"
        except Exception as exc:
            if not stop_event.is_set():
                with self.lock:
                    self.error = str(exc)
                    self.state = "Erro"
                print(f"Relay falhou: {exc}", flush=True)
        finally:
            try:
                rr.disconnect()
            except Exception as exc:
                print(f"Desconexao do relay falhou: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(os.environ.get("LOCALAPPDATA", ""))
                        / "BevTesla/reality_full.rrd")
    parser.add_argument("--rerun", type=Path, default=Path(os.environ.get("LOCALAPPDATA", ""))
                        / "BevTesla/viewer-venv311/Lib/site-packages/rerun_cli/rerun.exe")
    parser.add_argument("--grpc-port", type=int, default=9885)
    parser.add_argument("--web-port", type=int, default=9097)
    parser.add_argument("--control-port", type=int, default=9098)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--server-memory-limit", default="1GiB",
                        help="Limite de memoria do proxy Rerun ao vivo.")
    parser.add_argument("--test-rrd", type=Path,
                        help="Valida a junção gravando um trecho, sem servidor.")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Fonte ausente: {args.source}")
    if args.fps <= 0:
        parser.error("FPS precisa ser positivo")
    if args.test_rrd:
        rr.init(APP_ID)
        rr.save(str(args.test_rrd))
        rr.send_blueprint(blueprint(), make_active=True)
        for frame, static, merged in iter_frames(args.source, args.max_frames):
            rr.send_chunks([*static, merged])
            print(f"Quadro {frame}: {len(merged.to_record_batch().column(SPLAT_FIELDS[0])[0].values):,} splats")
        stream = rr.get_data_recording()
        if stream is not None:
            stream.flush(timeout_sec=120)
        return
    if not args.rerun.is_file():
        parser.error(f"Rerun ausente: {args.rerun}")
    layout = (Path(os.environ.get("LOCALAPPDATA", "."))
              / f"BevTesla/relay_viewer_{args.web_port}.rbl")
    blueprint().save(APP_ID, layout)
    viewer_exe = args.rerun
    if viewer_exe.parent.name.lower() == "scripts":
        native = (viewer_exe.parent.parent / "Lib/site-packages/rerun_cli/rerun.exe")
        if native.is_file():
            viewer_exe = native
    viewer = ViewerServer(viewer_exe, layout, args.grpc_port, args.web_port,
                          args.server_memory_limit)
    viewer.start()
    try:
        grpc_url = f"rerun+http://127.0.0.1:{args.grpc_port}/proxy"
        web_source = quote(grpc_url, safe="")
        ControlHandler.viewer_url = f"http://127.0.0.1:{args.web_port}/?url={web_source}"
        ControlHandler.relay = Relay(args.source, grpc_url, args.fps, args.max_frames, viewer)
        with ThreadingHTTPServer(("127.0.0.1", args.control_port), ControlHandler) as server:
            server.daemon_threads = True
            print(f"Link: http://127.0.0.1:{args.control_port}/", flush=True)
            server.serve_forever()
    finally:
        viewer.stop()


if __name__ == "__main__":
    main()
