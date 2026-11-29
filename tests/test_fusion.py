import unittest

import numpy as np

from fusion import TemporalFusion, select_history_points
from pointcloud import CameraIntrinsics


class SelectiveFusionTests(unittest.TestCase):
    def setUp(self):
        self.intr = CameraIntrinsics(20, 20, 16, 16)
        self.depth = np.full((32, 32), 4.0, np.float32)
        self.fill = np.zeros((32, 32), dtype=bool)
        self.objects = np.zeros((32, 32), dtype=bool)
        self.history = [
            (np.array([[0.0, 0.0, 6.0]], np.float32),
             np.array([[10, 20, 30]], np.uint8)),
            (np.array([[0.0, 0.0, 7.0]], np.float32),
             np.array([[40, 50, 60]], np.uint8)),
        ]

    def test_keeps_current_surface_without_old_overlay(self):
        points, _ = select_history_points(
            self.history, self.depth, self.intr,
            self.fill, self.objects, max_points=100)
        self.assertEqual(len(points), 0)

    def test_recovers_nearest_point_behind_detected_object(self):
        self.depth[16, 16] = 2.0
        self.objects[16, 16] = True
        points, colors = select_history_points(
            self.history, self.depth, self.intr,
            self.fill, self.objects, max_points=100)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0, 1], 6.0)
        np.testing.assert_array_equal(colors[0], [10, 20, 30])

    def test_fills_only_explicitly_allowed_missing_pixels(self):
        history = [(np.array([[0.0, 0.0, 4.2]], np.float32),
                    np.array([[10, 20, 30]], np.uint8))]
        self.depth[16, 16] = np.nan
        points, _ = select_history_points(
            history, self.depth, self.intr,
            self.fill, self.objects, max_points=100)
        self.assertEqual(len(points), 0)
        self.fill[16, 16] = True
        points, _ = select_history_points(
            history, self.depth, self.intr,
            self.fill, self.objects, max_points=100)
        self.assertEqual(len(points), 1)

    def test_rejects_old_point_at_wrong_depth_in_a_gap(self):
        self.depth[16, 16] = np.nan
        self.fill[16, 16] = True
        points, _ = select_history_points(
            self.history, self.depth, self.intr,
            self.fill, self.objects, max_points=100)
        self.assertEqual(len(points), 0)

    def test_single_pose_failure_keeps_history_for_next_alignment(self):
        fusion = TemporalFusion(max_history=3)
        fusion._motion = lambda gray, mask, intr: None
        frame = np.full((32, 32, 3), 70, np.uint8)
        depth = np.full((32, 32), 4.0, np.float32)
        points = np.array([[0.0, 4.0, 0.0]], np.float32)
        first = np.array([[10, 20, 30]], np.uint8)
        later = np.array([[40, 50, 60]], np.uint8)
        fusion.update(frame, depth, [], (32, 32), points, first, self.intr)
        fusion.update(frame, depth, [], (32, 32), points, later, self.intr)
        np.testing.assert_array_equal(fusion.history[0][1], first)
        fusion.update(frame, depth, [], (32, 32), points, later, self.intr)
        np.testing.assert_array_equal(fusion.history[0][1], later)


if __name__ == "__main__":
    unittest.main()
