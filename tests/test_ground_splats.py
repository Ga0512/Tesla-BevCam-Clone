"""Garante que piso estimado não cresce além de observações próximas."""

import unittest

import numpy as np
from scipy.spatial import cKDTree

from refine_av2 import estimate_near_ground


class GroundSplatTests(unittest.TestCase):
    def test_preenchimento_fica_perto_do_piso_observado(self) -> None:
        x, y = np.meshgrid(np.linspace(-1.0, 1.0, 15),
                           np.linspace(-1.0, 1.0, 15))
        observed = np.column_stack((x.ravel(), y.ravel(),
                                    np.zeros(x.size))).astype(np.float32)
        color = np.tile(np.array([95, 98, 101, 248], np.uint8),
                        (len(observed), 1))
        centers, rgba, scales = estimate_near_ground(observed, color)
        self.assertGreater(len(centers), 0)
        nearest, _ = cKDTree(observed[:, :2]).query(centers[:, :2])
        self.assertLess(float(nearest.max()), 0.501)
        self.assertEqual(len(rgba), len(centers))
        self.assertEqual(len(scales), len(centers))


if __name__ == "__main__":
    unittest.main()
