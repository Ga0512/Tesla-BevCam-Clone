"""Confere acabamento visual da estrada sem alterar a geometria de entrada."""

import unittest

import numpy as np

from visual_road import beautify_history_splats, beautify_road_splats


class _Calibration:
    intrinsics = {"ring_front_center": {
        "fx_px": 900.0, "fy_px": 900.0,
        "cx_px": 800.0, "cy_px": 600.0,
        "width_px": 1600, "height_px": 1200,
    }}

    def camera_transform(self, camera, image_stamp, anchor_stamp):
        # Óptica: X direita, Y baixo, Z frente; mundo: Z para cima.
        rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]],
                            np.float64)
        return rotation, np.array([0.0, 0.0, 1.6])


def _cloud():
    x = np.linspace(-3.0, 3.0, 100, dtype=np.float32)
    near_y = np.linspace(6.0, 26.0, 100, dtype=np.float32)
    far_y = np.linspace(30.0, 45.0, 50, dtype=np.float32)
    near_x, near_forward = np.meshgrid(x, near_y)
    far_x, far_forward = np.meshgrid(x, far_y)
    near = np.column_stack((near_x.ravel(), near_forward.ravel(),
                            np.zeros(near_x.size, np.float32)))
    far = np.column_stack((far_x.ravel(), far_forward.ravel(),
                           (0.28 * np.sin(far_forward.ravel() * 2.5)).astype(
                               np.float32)))
    wall = np.array([[0.0, 36.0, 1.5]], np.float32)
    points = np.concatenate((near, far, wall))
    count = len(points)
    return {"ring_front_center": {
        "points": points, "colors": np.tile(
            [130, 130, 135, 248], (count, 1)).astype(np.uint8),
        "scales": np.full((count, 3), 0.10, np.float32),
        "quats": np.tile([0, 0, 0, 1], (count, 1)).astype(np.float32),
    }}, len(near)


class VisualRoadTests(unittest.TestCase):
    def test_only_visual_far_road_changes_without_xy_stretch(self):
        clouds, near_count = _cloud()
        original = clouds["ring_front_center"]["points"].copy()
        item = {"timestamp_ns": 100,
                "images": {"ring_front_center": {"timestamp_ns": 100}}}
        visual, plane, corrected = beautify_road_splats(
            clouds, item, _Calibration(), boxes=[])
        self.assertIsNotNone(plane)
        self.assertGreater(corrected, 100)
        shown = visual["ring_front_center"]["points"]
        np.testing.assert_array_equal(clouds["ring_front_center"]["points"],
                                      original)
        np.testing.assert_array_equal(shown[:, :2], original[:, :2])
        np.testing.assert_array_equal(shown[:near_count], original[:near_count])
        np.testing.assert_array_equal(shown[-1], original[-1])
        self.assertLessEqual(float(np.max(np.abs(shown[:, 2] - original[:, 2]))),
                             0.350001)
        self.assertLess(float(np.mean(np.abs(shown[near_count:-1, 2]))),
                        float(np.mean(np.abs(original[near_count:-1, 2]))))
        np.testing.assert_array_equal(visual["ring_front_center"]["colors"],
                                      clouds["ring_front_center"]["colors"])

    def test_sparse_or_unreliable_road_is_left_unchanged(self):
        clouds, _ = _cloud()
        small = {"ring_front_center": {
            key: value[:100].copy() for key, value in
            clouds["ring_front_center"].items()}}
        item = {"timestamp_ns": 100,
                "images": {"ring_front_center": {"timestamp_ns": 100}}}
        visual, plane, corrected = beautify_road_splats(
            small, item, _Calibration(), boxes=[])
        self.assertIsNone(plane)
        self.assertEqual(corrected, 0)
        np.testing.assert_array_equal(visual["ring_front_center"]["points"],
                                      small["ring_front_center"]["points"])

    def test_history_is_copied_and_only_low_horizontal_points_change(self):
        points = np.array([[0.0, 35.0, 0.3], [0.0, 35.0, 2.0],
                           [0.0, 9.0, 0.3]], np.float32)
        colors = np.tile([100, 100, 100, 200], (3, 1)).astype(np.uint8)
        scales = np.full((3, 3), 0.1, np.float32)
        quats = np.tile([0, 0, 0, 1], (3, 1)).astype(np.float32)
        output, count = beautify_history_splats(
            (points, colors, scales, quats), np.array([0, 0, 0], np.float32))
        self.assertEqual(count, 1)
        self.assertLess(output[0][0, 2], points[0, 2])
        np.testing.assert_array_equal(output[0][1:], points[1:])
        np.testing.assert_allclose(points[:, 2], [0.3, 2.0, 0.3])


if __name__ == "__main__":
    unittest.main()
