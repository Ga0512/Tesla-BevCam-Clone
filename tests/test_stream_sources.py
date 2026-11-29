"""Valida captura de vídeos sincronizados e fontes ao vivo sem fila."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from stream_sources import CameraSpec, MultiCameraSource, load_config


INTRINSICS = {"fx_px": 55, "fy_px": 55, "cx_px": 32, "cy_px": 24,
              "width_px": 64, "height_px": 48}


def entry(name: str, source: int | str) -> dict:
    return {"name": name, "source": source, "intrinsics": INTRINSICS,
            "rotation_world_from_camera_xyzw": [0, 0, 0, 1],
            "translation_world_from_camera_m": [0, 0, 1.5]}


def write_video(path: Path, fps: float, frames: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                             fps, (64, 48))
    if not writer.isOpened():
        raise RuntimeError("OpenCV não conseguiu criar AVI para o teste")
    try:
        for index in range(frames):
            writer.write(np.full((48, 64, 3), index * 25, np.uint8))
    finally:
        writer.release()


class TestStreamSources(unittest.TestCase):
    def test_two_video_files_keep_every_frame_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_video(root / "front.avi", 10.0, 4)
            write_video(root / "rear.avi", 10.0, 4)
            config = root / "cameras.json"
            config.write_text(json.dumps({"cameras": [
                entry("front", "front.avi"), entry("rear", "rear.avi")]}),
                encoding="utf-8")
            specs = load_config(config)
            self.assertEqual([spec.name for spec in specs], ["front", "rear"])
            self.assertEqual(Path(specs[0].source), (root / "front.avi").resolve())
            with MultiCameraSource(specs) as source:
                self.assertEqual(source.mode, "files")
                bundles = [source.read() for _ in range(4)]
                self.assertIsNone(source.read())
            self.assertEqual([item.index for item in bundles], list(range(4)))
            self.assertEqual([round(item.timestamp_s, 2) for item in bundles],
                             [0.0, 0.1, 0.2, 0.3])
            for camera in ("front", "rear"):
                self.assertEqual([item.samples[camera].sequence for item in bundles],
                                 [1, 2, 3, 4])
                values = [int(item.samples[camera].frame.mean()) for item in bundles]
                self.assertEqual(values, sorted(values))

    def test_file_fps_mismatch_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_video(root / "front.avi", 10.0, 3)
            write_video(root / "rear.avi", 5.0, 3)
            config = root / "cameras.json"
            config.write_text(json.dumps({"cameras": [
                entry("front", "front.avi"), entry("rear", "rear.avi")]}),
                encoding="utf-8")
            with MultiCameraSource(load_config(config), max_skew_ms=40) as source:
                self.assertIsNotNone(source.read())
                with self.assertRaisesRegex(ValueError, "fora de sincronismo"):
                    source.read()

    def test_mapping_and_calibration_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "cameras.json"
            config.write_text(json.dumps({"cameras": [entry("front", 0),
                                                        entry("front", 1)]}),
                              encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "únicos"):
                load_config(config)
            invalid = entry("front", 0)
            invalid["intrinsics"] = dict(INTRINSICS)
            invalid["intrinsics"]["fx_px"] = -1
            config.write_text(json.dumps({"cameras": [invalid]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "positivos"):
                load_config(config)
            with self.assertRaisesRegex(ValueError, "misture"):
                MultiCameraSource([
                    CameraSpec("front", 0, INTRINSICS, (0, 0, 0, 1), (0, 0, 1.5)),
                    CameraSpec("rear", "video.mp4", INTRINSICS,
                               (0, 0, 0, 1), (0, 0, 1.5))])

    def test_live_returns_fresh_frames_without_repeating(self) -> None:
        class FakeCapture:
            def __init__(self, source: int) -> None:
                self.source = source
                self.closed = False
                self.sequence = 0

            def isOpened(self) -> bool:
                return True

            def get(self, _property: int) -> float:
                return 30.0

            def set(self, _property: int, _value: int) -> bool:
                return True

            def read(self) -> tuple[bool, np.ndarray | None]:
                time.sleep(0.006)
                if self.closed:
                    return False, None
                self.sequence += 1
                return True, np.full((48, 64, 3), self.source, np.uint8)

            def release(self) -> None:
                self.closed = True

        specs = [CameraSpec(name, device, INTRINSICS, (0, 0, 0, 1),
                            (0, 0, 1.5)) for name, device in
                 (("front", 0), ("rear", 1))]
        with patch("stream_sources.cv2.VideoCapture", FakeCapture):
            with MultiCameraSource(specs, max_skew_ms=100) as source:
                self.assertEqual(source.mode, "live")
                first = source.read(timeout_s=1.0)
                time.sleep(0.035)
                second = source.read(timeout_s=1.0)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(second.index, first.index + 1)
        for name in ("front", "rear"):
            self.assertGreater(second.samples[name].sequence,
                               first.samples[name].sequence)
        self.assertGreater(second.samples["front"].sequence,
                           first.samples["front"].sequence + 1)

    def test_capture_settings_are_reapplied_after_reconnect(self) -> None:
        class FakeCapture:
            instances: list[FakeCapture] = []

            def __init__(self, source: int) -> None:
                self.source = source
                self.index = len(self.instances)
                self.calls: list[tuple[int, float]] = []
                self.closed = False
                self.instances.append(self)

            def isOpened(self) -> bool:
                return True

            def set(self, prop: int, value: float) -> bool:
                self.calls.append((prop, value))
                return True

            def get(self, _prop: int) -> float:
                return 15.0

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self.index == 0 or self.closed:
                    return False, None
                time.sleep(0.01)
                return True, np.zeros((720, 1280, 3), np.uint8)

            def release(self) -> None:
                self.closed = True

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "cameras.json"
            camera = entry("front", 0)
            camera["capture"] = {"width_px": 1280, "height_px": 720,
                                 "fps": 15}
            config.write_text(json.dumps({"cameras": [camera]}), encoding="utf-8")
            specs = load_config(config)
            with patch("stream_sources.cv2.VideoCapture", FakeCapture):
                with MultiCameraSource(specs) as source:
                    self.assertIsNotNone(source.read(timeout_s=1.5))

        expected = [(cv2.CAP_PROP_FRAME_WIDTH, 1280),
                    (cv2.CAP_PROP_FRAME_HEIGHT, 720),
                    (cv2.CAP_PROP_FPS, 15.0),
                    (cv2.CAP_PROP_BUFFERSIZE, 1)]
        self.assertGreaterEqual(len(FakeCapture.instances), 2)
        for capture in FakeCapture.instances[:2]:
            self.assertEqual(capture.calls, expected)

    def test_invalid_capture_setting_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "cameras.json"
            camera = entry("front", 0)
            camera["capture"] = {"width_px": 0}
            config.write_text(json.dumps({"cameras": [camera]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "capture.width_px"):
                load_config(config)


if __name__ == "__main__":
    unittest.main()
