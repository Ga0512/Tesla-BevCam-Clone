import tempfile
import unittest
from pathlib import Path

import numpy as np

from depth_lidar import depth_to_points_cuda, write_xyz_ply
from multicam_lidar import _vehicle_boxes


class DepthLidarTests(unittest.TestCase):
    def test_xyz_ply_contains_only_coordinates(self):
        points = np.array([[1.0, 2.0, 3.0], [-1.0, 4.0, 0.5]], np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.ply"
            write_xyz_ply(path, points)
            content = path.read_bytes()
        header, body = content.split(b"end_header\n", 1)
        self.assertIn(b"element vertex 2", header)
        self.assertNotIn(b"red", header)
        np.testing.assert_array_equal(
            np.frombuffer(body, dtype="<f4").reshape(-1, 3), points)

    def test_annotation_box_uses_world_axes(self):
        row = dict(category="REGULAR_VEHICLE", tx_m=10.0, ty_m=2.0,
                   tz_m=0.7, length_m=4.0, width_m=2.0, height_m=1.4,
                   qx=0.0, qy=0.0, qz=0.0, qw=1.0,
                   track_uuid="vehicle-123")
        centers, halves, quats, labels = _vehicle_boxes([row])
        np.testing.assert_allclose(centers[0], [-2.0, 10.0, 0.7])
        np.testing.assert_allclose(halves[0], [2.0, 1.0, 0.7])
        np.testing.assert_allclose(quats[0], [0.0, 0.0, 2 ** -0.5, 2 ** -0.5])
        self.assertIn("vehicle", labels[0])

    def test_depth_projection_on_cuda(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA indisponível")
        depth = np.full((8, 8), 10.0, np.float32)
        intr = dict(width_px=8, height_px=8, fx_px=8.0, fy_px=8.0,
                    cx_px=4.0, cy_px=4.0)
        points = depth_to_points_cuda(
            depth, intr, np.eye(3), np.zeros(3), stride=2)
        self.assertEqual(points.shape[1], 3)
        self.assertTrue(np.any(np.all(np.isclose(points, [0.0, 0.0, 10.0]),
                                      axis=1)))


if __name__ == "__main__":
    unittest.main()
