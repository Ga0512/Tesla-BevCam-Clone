"""Verifica a pose interpolada entre disparos das câmeras AV2."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from multicam_av2 import Av2Calibration


class Av2PoseTest(unittest.TestCase):
    def test_interpolacao_de_translacao_e_rotacao(self) -> None:
        calibration = object.__new__(Av2Calibration)
        calibration.pose_times = np.array([0, 1_000_000_000], np.int64)
        calibration.pose_seconds = np.array([0.0, 1.0])
        calibration.pose_positions = np.array([[0.0, 0.0, 0.0],
                                               [10.0, 0.0, 0.0]])
        calibration.pose_rotations = Slerp(
            calibration.pose_seconds,
            Rotation.from_euler("z", [[0], [90]], degrees=True))

        rotation, translation = calibration.pose_at(500_000_000)
        np.testing.assert_allclose(translation, [5, 0, 0])
        np.testing.assert_allclose(
            rotation @ [1, 0, 0], [2**-0.5, 2**-0.5, 0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
