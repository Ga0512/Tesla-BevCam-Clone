import unittest
from types import SimpleNamespace

import numpy as np

from stream_detections import LiveDetector


FRONT_ROTATION = np.array([[1.0, 0.0, 0.0],
                           [0.0, 0.0, 1.0],
                           [0.0, -1.0, 0.0]])
REAR_ROTATION = np.array([[-1.0, 0.0, 0.0],
                          [0.0, 0.0, -1.0],
                          [0.0, -1.0, 0.0]])
INTRINSICS = {"fx_px": 100.0, "fy_px": 100.0,
              "cx_px": 64.0, "cy_px": 64.0,
              "width_px": 128, "height_px": 128}


class FakeYolo:
    names = {0: "car", 1: "dog"}

    def __init__(self):
        self.calls = []
        self.box = np.array([[40, 35, 88, 80]], np.float32)

    def predict(self, frames, **kwargs):
        self.calls.append(len(frames))
        return [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=self.box.copy(), cls=np.array([0]),
            conf=np.array([0.9], np.float32))) for _ in frames]


class StreamDetectionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((128, 128, 3), np.uint8)
        self.depth = np.full((64, 64), 10.0, np.float32)
        self.origin = np.array([0.0, 0.0, 1.5])
        self.yolo = FakeYolo()
        self.detector = LiveDetector(model=self.yolo, device="cpu")

    def item(self, name, rotation=FRONT_ROTATION, timestamp=0.0):
        return (self.frame, self.depth, INTRINSICS, rotation,
                self.origin, name, timestamp)

    def test_batch_runs_one_inference_and_uses_camera_extrinsics(self):
        results = self.detector.detect_batch([
            self.item("front"), self.item("rear", REAR_ROTATION)])
        self.assertEqual(self.yolo.calls, [2])
        self.assertEqual(set(results), {"front", "rear"})
        self.assertEqual(results["front"][0].track_id, 1)
        self.assertEqual(results["rear"][0].track_id, 1)
        self.assertGreater(results["front"][0].center_world[1], 0)
        self.assertLess(results["rear"][0].center_world[1], 0)
        self.assertAlmostEqual(results["front"][0].depth_m, 10.0)
        self.assertEqual(results["front"][0].half_sizes.shape, (3,))

    def test_kalman_keeps_id_and_never_returns_missing_box(self):
        first = self.detector.detect(*self.item("front"))
        self.assertEqual(first[0].track_id, 1)
        self.yolo.box = np.empty((0, 4), np.float32)
        missing = self.detector.detect(*self.item("front", timestamp=0.05))
        self.assertEqual(missing, [])
        self.yolo.box = np.array([[41, 35, 89, 80]], np.float32)
        again = self.detector.detect(*self.item("front", timestamp=0.10))
        self.assertEqual(again[0].track_id, 1)

    def test_depth_fallback_retains_detection(self):
        depth = np.full((64, 64), np.nan, np.float32)
        detected = self.detector.detect(
            self.frame, depth, INTRINSICS, FRONT_ROTATION,
            self.origin, "front", 0.0)
        self.assertEqual(len(detected), 1)
        self.assertTrue(detected[0].depth_estimated)
        self.assertIn("~", detected[0].label)


if __name__ == "__main__":
    unittest.main()
