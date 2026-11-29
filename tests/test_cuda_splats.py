"""Compara a geometria CUDA com a versão CPU já aprovada visualmente."""

import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cuda_splats import guided_depth_filter_cuda, make_camera_splats_cuda
from multicam_av2 import make_camera_splats


@unittest.skipUnless(torch.cuda.is_available(), "CUDA indisponível")
class CudaSplatsTest(unittest.TestCase):
    def test_suaviza_onda_sem_cruzar_borda_de_objeto(self) -> None:
        rng = np.random.default_rng(11)
        depth = (10 + rng.normal(0, 0.12, (32, 32))).astype(np.float32)
        depth[:, 16:] = 3.0
        frame = np.zeros((32, 32, 3), np.uint8)
        frame[:, 16:] = 220
        result = guided_depth_filter_cuda(depth, frame).cpu().numpy()
        self.assertLess(result[4:-4, 4:12].std(),
                        depth[4:-4, 4:12].std() * 0.8)
        self.assertGreater(np.median(result[:, 15]), 9.0)
        self.assertLess(np.median(result[:, 16]), 4.0)

    def test_conserva_pontos_escala_e_orientacao(self) -> None:
        h, w = 64, 96
        frame = np.random.default_rng(7).integers(
            0, 255, (h, w, 3), dtype=np.uint8)
        yy, xx = np.mgrid[:h, :w]
        depth = (8 + 0.02 * xx + 0.03 * yy).astype(np.float32)
        depth[:, 25:28] = 3.0
        depth[:8] = np.nan
        intr = {"width_px": w, "height_px": h,
                "fx_px": 90.0, "fy_px": 90.0,
                "cx_px": w / 2, "cy_px": h / 2}
        rotation = Rotation.from_euler(
            "xyz", [3, 7, 15], degrees=True).as_matrix()
        translation = np.array([0.2, 0.1, 1.5])
        cpu = make_camera_splats(frame, depth, intr, rotation, translation)
        gpu = make_camera_splats_cuda(
            frame, depth, intr, rotation, translation)
        np.testing.assert_allclose(cpu[0], gpu[0], atol=2e-5)
        np.testing.assert_array_equal(cpu[1], gpu[1])
        np.testing.assert_allclose(cpu[2], gpu[2], atol=2e-5)
        self.assertGreater(np.min(np.abs(np.sum(cpu[3] * gpu[3], axis=1))),
                           0.999)


if __name__ == "__main__":
    unittest.main()
