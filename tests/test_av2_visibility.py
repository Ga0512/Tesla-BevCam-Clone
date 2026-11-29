"""Verifica a remoção de fantasmas sem apagar superfícies ocluídas."""

import unittest
from collections import deque

import numpy as np

from av2_visibility import DepthView
from refine_av2 import history_splats


class DepthVisibilityTest(unittest.TestCase):
    def test_observacao_atual_mais_longe_rejeita_fantasma(self) -> None:
        intrinsics = {
            "width_px": 8, "height_px": 8,
            "fx_px": 8.0, "fy_px": 8.0,
            "cx_px": 4.0, "cy_px": 4.0,
        }
        view = DepthView.from_points(
            np.array([[0.0, 0.0, 10.0]], np.float32),
            np.eye(3), np.zeros(3), intrinsics, divisor=1)
        candidates = np.array([
            [0.0, 0.0, 7.0],   # Fantasma à frente do que a câmera vê.
            [0.0, 0.0, 14.0],  # Superfície antiga atrás da oclusão atual.
            [10.0, 0.0, 7.0],  # Fora do campo de visão.
        ], np.float32)
        np.testing.assert_array_equal(
            view.conflicts(candidates), [True, False, False])

    def test_historico_mantem_fundo_observado_atras_de_oclusao(self) -> None:
        intrinsics = {
            "width_px": 8, "height_px": 8,
            "fx_px": 8.0, "fy_px": 8.0,
            "cx_px": 4.0, "cy_px": 4.0,
        }
        current = np.array([[0.0, 0.0, 10.0]], np.float32)
        view = DepthView.from_points(
            current, np.eye(3), np.zeros(3), intrinsics, divisor=1)
        old_points = np.array([[0.0, 0.0, 8.5],
                               [0.0, 0.0, 11.0]], np.float32)
        old = deque([(0, old_points,
                      np.tile([100, 100, 100, 235], (2, 1)).astype(np.uint8),
                      np.tile([0.1, 0.1, 0.02], (2, 1)).astype(np.float32),
                      np.tile([0, 0, 0, 1], (2, 1)).astype(np.float32))])

        class SamePose:
            @staticmethod
            def pose_at(_):
                return np.eye(3), np.zeros(3)

        points, _, _, _ = history_splats(
            old, current, 1_000_000_000, SamePose(), {"front": view})
        np.testing.assert_allclose(points, [[0, 0, 11]])


if __name__ == "__main__":
    unittest.main()
