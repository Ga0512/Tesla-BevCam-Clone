"""Confere a correção do piso sem alterar a projeção RGB."""

import unittest

import numpy as np

from av2_road import stabilize_road


class CalibrationForRoad:
    def __init__(self) -> None:
        self.rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]],
                                 np.float64)
        self.translation = np.array([0.0, 0.0, 1.4])
        self.intrinsics = {"ring_front_center": {
            "fx_px": 100.0, "fy_px": 100.0,
            "cx_px": 50.0, "cy_px": 50.0,
            "width_px": 100, "height_px": 100}}

    def camera_transform(self, camera, image_timestamp_ns, anchor_timestamp_ns):
        return self.rotation, self.translation


class RoadStabilizationTest(unittest.TestCase):
    def test_corrige_ondulacao_preservando_pixel_da_camera(self) -> None:
        calibration = CalibrationForRoad()
        xx, yy = np.meshgrid(np.linspace(-1.8, 1.8, 100),
                             np.linspace(6.0, 18.0, 100))
        zz = 0.19 * np.sin(yy * 2.4)
        original = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
        clouds = {"ring_front_center": {
            "points": original.astype(np.float32).copy(),
            "quats": np.tile([0, 0, 0, 1], (len(original), 1)).astype(np.float32)}}
        item = {"timestamp_ns": 1,
                "images": {"ring_front_center": {"timestamp_ns": 1}}}
        plane, count = stabilize_road(clouds, item, calibration, [], None)
        self.assertIsNotNone(plane)
        self.assertGreater(count, 3000)
        corrected = clouds["ring_front_center"]["points"]
        before = (original - calibration.translation) @ calibration.rotation
        after = (corrected - calibration.translation) @ calibration.rotation
        np.testing.assert_allclose(before[:, :2] / before[:, 2:3],
                                   after[:, :2] / after[:, 2:3], atol=1e-6)
        self.assertLess(np.std(corrected[:, 2]),
                        np.std(original[:, 2]) * 0.35)


if __name__ == "__main__":
    unittest.main()
