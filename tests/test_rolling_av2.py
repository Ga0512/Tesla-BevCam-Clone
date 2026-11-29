"""Confere que o mapa temporal só preenche lacunas grandes confirmadas."""

import unittest

import numpy as np

from rolling_av2 import RollingStaticMap


class SamePose:
    @staticmethod
    def pose_at(_):
        return np.eye(3), np.zeros(3)


class RollingMapTest(unittest.TestCase):
    def test_lacuna_grande_precisa_de_duas_observacoes(self) -> None:
        scene = RollingStaticMap(SamePose())
        colors = np.array([[100, 100, 100, 235]], np.uint8)
        scales = np.array([[0.1, 0.1, 0.02]], np.float32)
        quats = np.array([[0, 0, 0, 1]], np.float32)
        current = np.array([[0, 0, 10]], np.float32)
        scene.add(0, (np.array([[0, 0, 14]], np.float32),
                      colors, scales, quats))
        self.assertEqual(len(scene.visible_gaps(0, current, {})[0]), 0)
        scene.add(250_000_000, (
            np.array([[0.1, 0, 14.1]], np.float32),
            colors, scales, quats))
        recovered = scene.visible_gaps(250_000_000, current, {})[0]
        self.assertEqual(len(recovered), 1)
        self.assertGreater(recovered[0, 2], 13)


if __name__ == "__main__":
    unittest.main()
