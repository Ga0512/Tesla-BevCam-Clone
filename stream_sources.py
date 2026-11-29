"""Entradas sincronizadas para uma a oito câmeras nomeadas.

Arquivos são lidos quadro a quadro, sem descarte. Dispositivos USB e fluxos de
rede mantêm apenas o quadro mais recente para evitar fila e atraso crescente.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any

import cv2
import numpy as np


INTRINSIC_KEYS = ("fx_px", "fy_px", "cx_px", "cy_px", "width_px", "height_px")
LIVE_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://", "udp://", "tcp://")
NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")


@dataclass(frozen=True)
class CaptureOptions:
    width_px: int | None = None
    height_px: int | None = None
    fps: float | None = None


@dataclass(frozen=True)
class CameraSpec:
    name: str
    source: int | str
    intrinsics: dict[str, float | int]
    rotation_world_from_camera_xyzw: tuple[float, float, float, float]
    translation_world_from_camera_m: tuple[float, float, float]
    hood_fraction: float | None = None
    capture: CaptureOptions | None = None

    @property
    def is_live(self) -> bool:
        return isinstance(self.source, int) or self.source.lower().startswith(LIVE_PREFIXES)


@dataclass(frozen=True)
class FrameSample:
    name: str
    frame: np.ndarray
    timestamp_s: float
    sequence: int


@dataclass(frozen=True)
class FrameBundle:
    index: int
    timestamp_s: float
    samples: dict[str, FrameSample]


def _numbers(values: Any, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{field} deve conter {length} números")
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} deve conter somente números") from exc
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{field} deve conter somente números finitos")
    return result


def _parse_capture(raw: Any, name: str, is_live: bool) -> CaptureOptions | None:
    if raw is None:
        return None
    if not is_live:
        raise ValueError(f"{name}: capture só se aplica a fontes USB ou de rede")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{name}: capture deve ser um objeto não vazio")
    unknown = set(raw) - {"width_px", "height_px", "fps"}
    if unknown:
        raise ValueError(f"{name}: capture contém campos desconhecidos: {', '.join(sorted(unknown))}")
    dimensions = {}
    for key in ("width_px", "height_px"):
        value = raw.get(key)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name}: capture.{key} deve ser inteiro positivo")
            dimensions[key] = value
    fps = raw.get("fps")
    if fps is not None:
        if (isinstance(fps, bool) or not isinstance(fps, (int, float))
                or not math.isfinite(fps) or fps <= 0):
            raise ValueError(f"{name}: capture.fps deve ser número positivo e finito")
        fps = float(fps)
    if not dimensions and fps is None:
        raise ValueError(f"{name}: capture deve informar width_px, height_px ou fps")
    return CaptureOptions(**dimensions, fps=fps)


def _parse_camera(raw: dict[str, Any], config_dir: Path) -> CameraSpec:
    if not isinstance(raw, dict):
        raise ValueError("Cada câmera deve ser um objeto JSON")
    name = raw.get("name")
    if not isinstance(name, str) or NAME_PATTERN.fullmatch(name) is None:
        raise ValueError("Nome de câmera deve começar com letra e usar letras, números ou _")

    source = raw.get("source")
    if isinstance(source, bool) or not isinstance(source, (int, str)):
        raise ValueError(f"{name}: source deve ser índice USB inteiro, caminho ou URL")
    if isinstance(source, int):
        if source < 0:
            raise ValueError(f"{name}: índice USB deve ser >= 0")
    elif source.lower().startswith(LIVE_PREFIXES):
        pass
    else:
        if not source.strip():
            raise ValueError(f"{name}: caminho de vídeo vazio")
        if source.isdecimal():
            raise ValueError(f"{name}: use {source} como inteiro JSON para câmera USB")
        path = Path(source)
        if not path.is_absolute():
            path = config_dir / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{name}: vídeo não encontrado: {path}")
        source = str(path)

    raw_intrinsics = raw.get("intrinsics")
    if not isinstance(raw_intrinsics, dict):
        raise ValueError(f"{name}: intrinsics deve ser um objeto")
    missing = [key for key in INTRINSIC_KEYS if key not in raw_intrinsics]
    if missing:
        raise ValueError(f"{name}: intrinsics sem {', '.join(missing)}")
    try:
        intrinsics = {key: float(raw_intrinsics[key]) for key in INTRINSIC_KEYS}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: intrinsics devem ser números") from exc
    if not all(math.isfinite(value) for value in intrinsics.values()):
        raise ValueError(f"{name}: intrinsics devem ser finitos")
    if intrinsics["fx_px"] <= 0 or intrinsics["fy_px"] <= 0:
        raise ValueError(f"{name}: fx_px e fy_px devem ser positivos")
    width = intrinsics["width_px"]
    height = intrinsics["height_px"]
    if width < 1 or height < 1 or not width.is_integer() or not height.is_integer():
        raise ValueError(f"{name}: width_px e height_px devem ser inteiros positivos")
    if not (0 <= intrinsics["cx_px"] < width and 0 <= intrinsics["cy_px"] < height):
        raise ValueError(f"{name}: centro óptico fora da imagem")
    intrinsics["width_px"] = int(width)
    intrinsics["height_px"] = int(height)

    quat = _numbers(raw.get("rotation_world_from_camera_xyzw"), 4,
                    f"{name}: rotation_world_from_camera_xyzw")
    norm = math.sqrt(sum(value * value for value in quat))
    if norm < 1e-6:
        raise ValueError(f"{name}: quaternion não pode ser zero")
    quat = tuple(value / norm for value in quat)
    translation = _numbers(raw.get("translation_world_from_camera_m"), 3,
                           f"{name}: translation_world_from_camera_m")
    hood = raw.get("hood_fraction")
    if hood is not None:
        try:
            hood = float(hood)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: hood_fraction deve ser número") from exc
        if not math.isfinite(hood) or not 0 < hood <= 1:
            raise ValueError(f"{name}: hood_fraction deve estar em (0, 1]")
    is_live = isinstance(source, int) or source.lower().startswith(LIVE_PREFIXES)
    capture = _parse_capture(raw.get("capture"), name, is_live)
    return CameraSpec(name, source, intrinsics, quat, translation, hood, capture)


def load_config(path: str | Path) -> list[CameraSpec]:
    """Lê a lista explícita de câmeras e resolve vídeos relativos ao JSON."""
    config_path = Path(path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = raw.get("cameras") if isinstance(raw, dict) else None
    if not isinstance(cameras, list) or not 1 <= len(cameras) <= 8:
        raise ValueError("Configuração deve conter de 1 a 8 câmeras em 'cameras'")
    specs = [_parse_camera(item, config_path.parent) for item in cameras]
    names = [spec.name for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError("Nomes de câmeras devem ser únicos")
    return specs


class MultiCameraSource:
    """Lê arquivos em conjunto ou captura o quadro recente de câmeras ao vivo."""

    def __init__(self, specs: list[CameraSpec], max_skew_ms: float = 100.0) -> None:
        if not 1 <= len(specs) <= 8:
            raise ValueError("São necessárias de 1 a 8 câmeras")
        names = [spec.name for spec in specs]
        if len(names) != len(set(names)):
            raise ValueError("Nomes de câmeras devem ser únicos")
        kinds = {spec.is_live for spec in specs}
        if len(kinds) != 1:
            raise ValueError("Não misture vídeos gravados e câmeras ao vivo na mesma execução")
        if not math.isfinite(max_skew_ms) or max_skew_ms < 0:
            raise ValueError("max_skew_ms deve ser não negativo e finito")
        self.specs = list(specs)
        self.mode = "live" if specs[0].is_live else "files"
        self.max_skew_s = max_skew_ms / 1000.0
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._fps: dict[str, float] = {}
        self._latest: dict[str, FrameSample] = {}
        self._last_read_sequence = {spec.name: 0 for spec in specs}
        self._sequence = {spec.name: 0 for spec in specs}
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._index = 0
        self._started_s = 0.0
        self._opened = False

    @staticmethod
    def _configure_live_capture(capture: cv2.VideoCapture,
                                spec: CameraSpec) -> None:
        options = spec.capture
        if options is not None:
            for value, prop in (
                (options.width_px, cv2.CAP_PROP_FRAME_WIDTH),
                (options.height_px, cv2.CAP_PROP_FRAME_HEIGHT),
                (options.fps, cv2.CAP_PROP_FPS),
            ):
                if value is not None:
                    capture.set(prop, value)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def __enter__(self) -> MultiCameraSource:
        if self._opened:
            raise RuntimeError("Fonte já aberta")
        try:
            for spec in self.specs:
                capture = cv2.VideoCapture(spec.source)
                if not capture.isOpened():
                    capture.release()
                    raise OSError(f"Não foi possível abrir {spec.name}: {spec.source}")
                self._captures[spec.name] = capture
                if self.mode == "live":
                    self._configure_live_capture(capture, spec)
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                self._fps[spec.name] = fps if math.isfinite(fps) and fps > 0 else 30.0
            self._started_s = time.monotonic()
            self._opened = True
            if self.mode == "live":
                for spec in self.specs:
                    thread = threading.Thread(target=self._capture_loop, args=(spec.name,),
                                              name=f"captura-{spec.name}", daemon=True)
                    self._threads.append(thread)
                    thread.start()
            return self
        except Exception:
            self.close()
            raise

    @property
    def elapsed_s(self) -> float:
        """Relógio relativo à abertura das fontes, usado na latência ao vivo."""
        return time.monotonic() - self._started_s if self._opened else 0.0

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        for capture in self._captures.values():
            capture.release()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._captures.clear()
        self._threads.clear()
        self._opened = False

    def _capture_loop(self, name: str) -> None:
        capture = self._captures[name]
        spec = next(spec for spec in self.specs if spec.name == name)
        while not self._stop.is_set():
            ok, frame = capture.read()
            if not ok:
                # Falha temporária de USB/RTSP: tenta reabrir sem acumular imagens.
                capture.release()
                if self._stop.wait(0.3):
                    return
                capture = cv2.VideoCapture(spec.source)
                if not capture.isOpened():
                    capture.release()
                    continue
                self._configure_live_capture(capture, spec)
                self._captures[name] = capture
                continue
            timestamp = time.monotonic() - self._started_s
            with self._condition:
                self._sequence[name] += 1
                self._latest[name] = FrameSample(name, frame, timestamp,
                                                 self._sequence[name])
                self._condition.notify_all()

    def read(self, timeout_s: float = 5.0) -> FrameBundle | None:
        """Retorna o próximo conjunto; None significa fim de arquivo ou fechamento."""
        if not self._opened:
            raise RuntimeError("Use MultiCameraSource dentro de 'with'")
        if self.mode == "files":
            samples = {}
            for spec in self.specs:
                ok, frame = self._captures[spec.name].read()
                if not ok:
                    return None
                self._sequence[spec.name] += 1
                sequence = self._sequence[spec.name]
                samples[spec.name] = FrameSample(spec.name, frame,
                    (sequence - 1) / self._fps[spec.name], sequence)
            times = [sample.timestamp_s for sample in samples.values()]
            if max(times) - min(times) > self.max_skew_s + 1e-9:
                raise ValueError("Vídeos fora de sincronismo; confira FPS e início "
                                 f"das gravações: {dict(zip(samples, times))}")
            bundle = FrameBundle(self._index, max(times), samples)
            self._index += 1
            return bundle

        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s deve ser positivo e finito")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while not self._stop.is_set():
                fresh = {name: self._latest.get(name) for name in self._last_read_sequence}
                if all(sample is not None and
                       sample.sequence > self._last_read_sequence[name]
                       for name, sample in fresh.items()):
                    timestamps = [sample.timestamp_s for sample in fresh.values()
                                  if sample is not None]
                    skew = max(timestamps) - min(timestamps)
                    if skew <= self.max_skew_s:
                        samples = {name: sample for name, sample in fresh.items()
                                   if sample is not None}
                        self._last_read_sequence.update(
                            {name: sample.sequence for name, sample in samples.items()})
                        bundle = FrameBundle(self._index, max(timestamps), samples)
                        self._index += 1
                        return bundle
                    # Descarta apenas o quadro atrasado e espera outro do mesmo sensor.
                    oldest = min(fresh, key=lambda name: fresh[name].timestamp_s)
                    self._last_read_sequence[oldest] = fresh[oldest].sequence
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    missing = [name for name, sample in fresh.items()
                               if sample is None or sample.sequence <=
                               self._last_read_sequence[name]]
                    raise TimeoutError("Sem conjunto sincronizado de câmeras ao vivo; "
                                       f"aguardando {missing or list(fresh)}")
                self._condition.wait(timeout=min(remaining, 0.2))
        return None
