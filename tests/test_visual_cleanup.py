"""Testes do acabamento visual de pontos altos sem apoio."""

import unittest

import numpy as np

from visual_cleanup import clean_high_splats, clean_splat_arrays


def _cloud(points: np.ndarray, marker: int) -> dict[str, np.ndarray]:
    count = len(points)
    return {
        "points": np.asarray(points, dtype=np.float32),
        "colors": np.full((count, 4), marker, dtype=np.uint8),
        "scales": np.full((count, 3), marker / 100, dtype=np.float32),
        "quats": np.tile([0, 0, 0, 1], (count, 1)).astype(np.float32),
    }


class VisualCleanupTests(unittest.TestCase):
    def test_remove_isolated_high_and_preserve_ground_tree_and_pole(self):
        tree = np.array([
            [x, y, z] for x in np.arange(0, 0.4, 0.08)
            for y in np.arange(0, 0.4, 0.08)
            for z in np.arange(4, 4.4, 0.08)
        ], dtype=np.float32)
        pole = np.column_stack((
            np.full(12, 3.0), np.zeros(12),
            3.6 + 0.15 * np.arange(12),
        )).astype(np.float32)
        ground = np.array([[20, 0, 0], [21, 1, 1]], np.float32)
        ghost = np.array([[10, 10, 7]], np.float32)
        original = np.concatenate((ground, tree, pole, ghost))
        cloud = _cloud(original, 123)

        cleaned, removed = clean_high_splats({"front": cloud})

        self.assertEqual(removed, 1)
        self.assertEqual(len(cleaned["front"]["points"]), len(original) - 1)
        np.testing.assert_array_equal(cleaned["front"]["points"][:2], ground)
        np.testing.assert_array_equal(
            cleaned["front"]["points"][-len(pole):], pole)
        np.testing.assert_array_equal(cloud["points"], original)
        self.assertFalse(np.shares_memory(
            cleaned["front"]["points"], cloud["points"]))

    def test_combines_cameras_and_preserves_attribute_alignment(self):
        shared = np.array([
            [x, y, 5] for x in (0.00, 0.10, 0.20, 0.30)
            for y in (0.00, 0.10)
        ], np.float32)
        first = _cloud(np.concatenate((shared[:4], [[8, 8, 8]])), 11)
        second = _cloud(shared[4:], 22)
        before_first = first["points"].copy()
        before_second = second["points"].copy()

        visual, removed = clean_high_splats({"front": first, "left": second})

        self.assertEqual(removed, 1)
        self.assertEqual(len(visual["front"]["points"]), 4)
        self.assertEqual(len(visual["left"]["points"]), 4)
        self.assertTrue(np.all(visual["front"]["colors"] == 11))
        self.assertTrue(np.all(visual["left"]["colors"] == 22))
        np.testing.assert_array_equal(first["points"], before_first)
        np.testing.assert_array_equal(second["points"], before_second)

    def test_history_arrays_and_length_validation(self):
        points = np.array([
            [0, 0, 0], [0, 0, 5], [10, 10, 5],
            [0.05, 0, 5], [0.1, 0, 5], [0.15, 0, 5],
            [0.2, 0, 5], [0.25, 0, 5],
        ], np.float32)
        cloud = _cloud(points, 200)
        arrays, removed = clean_splat_arrays(
            cloud["points"], cloud["colors"],
            cloud["scales"], cloud["quats"])
        self.assertEqual(removed, 1)
        self.assertEqual([len(array) for array in arrays], [7, 7, 7, 7])
        np.testing.assert_array_equal(cloud["points"], points)
        with self.assertRaises(ValueError):
            clean_splat_arrays(points, cloud["colors"][:-1],
                               cloud["scales"], cloud["quats"])


if __name__ == "__main__":
    unittest.main()
