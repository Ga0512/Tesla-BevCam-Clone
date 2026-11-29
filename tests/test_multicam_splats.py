"""Verifica a orientação dos splats nas superfícies e nas oclusões."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from multicam_av2 import ego_hood_mask, make_camera_splats


class MultiCameraSplatsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.zeros((8, 8, 3), np.uint8)
        self.intrinsics = {
            "width_px": 8, "height_px": 8,
            "fx_px": 8.0, "fy_px": 8.0,
            "cx_px": 3.5, "cy_px": 3.5,
        }

    def splats(self, depth: np.ndarray):
        return make_camera_splats(
            self.frame, depth, self.intrinsics,
            np.eye(3), np.zeros(3), stride=1)

    def test_splat_alinha_com_superficie_inclinada(self) -> None:
        depth = (8.0 + 0.2 * np.arange(8, dtype=np.float32)[:, None]
                 + np.zeros((8, 8), np.float32))
        points, _, scales, quats = self.splats(depth)
        self.assertEqual(len(points), 64)
        normal = Rotation.from_quat(quats[4 * 8 + 4]).as_matrix()[:, 2]
        self.assertGreater(abs(normal[1]), 0.05)
        self.assertGreater(scales[4 * 8 + 4, 1], scales[4 * 8 + 4, 2])

    def test_splat_na_borda_nao_cruza_oclusao(self) -> None:
        depth = np.full((8, 8), 20.0, np.float32)
        depth[:, 3] = 3.0
        points, _, scales, quats = self.splats(depth)
        foreground = np.isclose(points[:, 2], 3.0)
        self.assertTrue(np.any(foreground))
        self.assertTrue(np.allclose(quats[foreground], [0, 0, 0, 1]))
        self.assertLessEqual(np.max(scales[foreground, 0]), 0.35)

    def test_borda_de_cor_fica_mais_nitida_que_area_uniforme(self) -> None:
        self.frame[:, 4:] = 255
        depth = np.full((8, 8), 8.0, np.float32)
        _, colors, scales, _ = self.splats(depth)
        self.assertLess(scales[4 * 8 + 3, 0], scales[4 * 8 + 1, 0])
        self.assertEqual(int(colors[4 * 8 + 3, 3]), 248)

    def test_rampa_brusca_de_depth_nao_vira_splat_esticado(self) -> None:
        depth = (8 + 0.5 * np.arange(8, dtype=np.float32)[None, :]
                 + np.zeros((8, 8), np.float32))
        _, _, _, quats = self.splats(depth)
        np.testing.assert_allclose(quats[4 * 8 + 4], [0, 0, 0, 1])

    def test_mascara_remove_capo_sem_cortar_cameras_laterais(self) -> None:
        front = ego_hood_mask("ring_front_center", 100, 100)
        self.assertFalse(front[80, 50])
        self.assertTrue(front[90, 50])
        self.assertFalse(front[90, 0])
        self.assertFalse(ego_hood_mask("ring_side_right", 100, 100).any())

    def test_ponto_solto_sai_mas_poste_fino_continua(self) -> None:
        depth = np.full((8, 8), np.nan, np.float32)
        depth[2:5, 4] = 8.0
        depth[6, 6] = 8.0
        points, _, _, _ = self.splats(depth)
        self.assertEqual(len(points), 1)
        np.testing.assert_allclose(points[0, 2], 8.0)


if __name__ == "__main__":
    unittest.main()
