"""Testes da rejeição visual por consistência entre câmeras."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from visual_cross_check import filter_high_cross_camera


def _cloud(points: np.ndarray) -> dict[str, np.ndarray]:
    count = len(points)
    return {
        "points": points.astype(np.float32),
        "colors": np.column_stack((np.arange(count, dtype=np.uint8),
                                    np.zeros((count, 2), np.uint8),
                                    np.full(count, 255, np.uint8))),
        "scales": np.full((count, 3), 0.1, np.float32),
        "quats": np.tile(np.array([0, 0, 0, 1], np.float32), (count, 1)),
    }


class VisualCrossCheckTests(unittest.TestCase):
    def test_only_high_conflicts_outside_boxes_are_removed(self) -> None:
        front = _cloud(np.array([
            [5, 10, 5],  # fantasma alto fora da caixa
            [0, 10, 4],  # veículo detectado
            [0, 10, 1],  # estrada
            [1, 10, 5],  # alto, mas consistente
        ], np.float32))
        side = _cloud(np.array([[0, 8, 6]], np.float32))
        clouds = {"ring_front_center": front, "ring_front_left": side}
        boxes = [(np.array([10, 0, 4], np.float32),
                  np.array([2, 1, 1], np.float32),
                  np.eye(3, dtype=np.float32))]
        with patch("visual_cross_check.cross_camera_conflicts", return_value={
            "ring_front_center": np.array([True, True, True, False]),
            "ring_front_left": np.array([False]),
        }):
            visual, removed = filter_high_cross_camera(clouds, {}, boxes)
        self.assertEqual(removed, 1)
        self.assertEqual(len(visual["ring_front_center"]["points"]), 3)
        np.testing.assert_array_equal(
            visual["ring_front_center"]["colors"][:, 0], [1, 2, 3])
        np.testing.assert_array_equal(front["colors"][:, 0], [0, 1, 2, 3])
        self.assertEqual(len(visual["ring_front_left"]["points"]), 1)

    def test_rejects_conflict_when_no_box_protects_it(self) -> None:
        cloud = _cloud(np.array([[0, 10, 4]], np.float32))
        with patch("visual_cross_check.cross_camera_conflicts", return_value={
            "ring_front_center": np.array([True]),
        }):
            visual, removed = filter_high_cross_camera(
                {"ring_front_center": cloud}, {})
        self.assertEqual(removed, 1)
        self.assertEqual(len(visual["ring_front_center"]["points"]), 0)
        self.assertEqual(len(cloud["points"]), 1)


if __name__ == "__main__":
    unittest.main()
