"""Verifica memória limitada e remoção causal de splats contraditórios."""

import unittest

import numpy as np

from sparse_history import SparseHistory


class _Calibration:
    def pose_at(self, timestamp_ns):
        # O ego avança no eixo X do Argoverse a 1 m/s.
        return np.eye(3), np.array([timestamp_ns * 1e-9, 0.0, 0.0])


class _DepthView:
    def __init__(self, observed_m):
        self.depth = np.array([[observed_m]], np.float32)

    def project(self, points):
        count = len(points)
        return (np.zeros(count, np.int32), np.zeros(count, np.int32),
                points[:, 2], np.ones(count, bool))


def _samples(points):
    points = np.asarray(points, np.float32).reshape(-1, 3)
    count = len(points)
    return (points,
            np.tile(np.array([[120, 140, 160, 248]], np.uint8), (count, 1)),
            np.tile(np.array([[0.1, 0.1, 0.02]], np.float32), (count, 1)),
            np.tile(np.array([[0, 0, 0, 1]], np.float32), (count, 1)))


class SparseHistoryTest(unittest.TestCase):
    def test_pose_reprojects_old_surface_into_current_ego(self):
        history = SparseHistory(_Calibration())
        history.add(0, _samples([[0, 5, 0]]))
        result = history.visible_gaps(1_000_000_000, {}, {})
        self.assertEqual(len(result[0]), 1)
        np.testing.assert_allclose(result[0][0], [0, 4, 0], atol=1e-5)

    def test_depth_hides_duplicates_and_foreground_ghosts(self):
        history = SparseHistory(_Calibration())
        history.add(0, _samples([[0, 0, 6]]))
        self.assertEqual(len(history.visible_gaps(
            100_000_000, {}, {"front": _DepthView(4)})[0]), 1)
        self.assertEqual(len(history.visible_gaps(
            100_000_000, {}, {"front": _DepthView(6)})[0]), 0)
        self.assertEqual(len(history.visible_gaps(
            100_000_000, {}, {"front": _DepthView(8)})[0]), 0)

    def test_dynamic_box_is_not_stored(self):
        history = SparseHistory(_Calibration())
        box = (np.array([5, 0, 0]), np.array([1, 1, 1]), np.eye(3))
        history.add(0, _samples([[0, 5, 0], [3, 5, 0]]),
                    dynamic_boxes_av2=[box])
        self.assertEqual(history.stored_count, 1)
        np.testing.assert_allclose(history.visible_gaps(100_000_000, {}, {})[0],
                                   [[3, 4.9, 0]], atol=1e-5)

    def test_memory_and_render_limits(self):
        history = SparseHistory(_Calibration(), max_keyframes=2,
                                max_points_per_keyframe=2,
                                max_render_points=2, interval_s=0.1)
        for index in range(3):
            history.add(index * 200_000_000,
                        _samples([[index * 3, 5, 0],
                                  [index * 3 + 1, 5, 0],
                                  [index * 3 + 2, 5, 0]]))
        self.assertEqual(history.stored_count, 4)
        self.assertLessEqual(len(history.visible_gaps(
            500_000_000, {}, {})[0]), 2)

    def test_distant_depth_is_not_kept_in_static_memory(self):
        history = SparseHistory(_Calibration(), radius_m=10.0)
        history.add(0, _samples([[0, 8, 0], [0, 20, 0]]))
        self.assertEqual(history.stored_count, 1)


if __name__ == "__main__":
    unittest.main()
