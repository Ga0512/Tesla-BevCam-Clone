import tempfile
import unittest
from pathlib import Path

import numpy as np

from pointcloud import CameraIntrinsics, make_cloud, write_ply, write_splat_ply


class PointCloudTests(unittest.TestCase):
    def test_acc_profile_scales_with_resolution(self):
        full = CameraIntrinsics.for_size(1280, 718, "acc")
        half = CameraIntrinsics.for_size(640, 359, "acc")
        self.assertEqual(full.height_m, 1.6)
        self.assertAlmostEqual(half.fx, full.fx / 2)
        self.assertAlmostEqual(half.cy, full.cy / 2)

    def test_pinhole_projection_and_color(self):
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        frame[:, :] = [10, 20, 30]  # BGR
        depth = np.full((3, 4), 2.0, dtype=np.float32)
        intr = CameraIntrinsics(2.0, 2.0, 1.0, 1.0, 1.2)
        points, colors = make_cloud(frame, depth, intr)
        self.assertEqual(points.shape, (8, 3))
        np.testing.assert_allclose(points[1], [0.0, 2.0, 1.2])
        np.testing.assert_allclose(points[6], [1.0, 2.0, 0.2])
        np.testing.assert_array_equal(colors[0], [30, 20, 10])

    def test_ply_binary_payload(self):
        points = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
        colors = np.array([[10, 20, 30], [40, 50, 60]], np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            write_ply(path, points, colors)
            data = path.read_bytes()
        header, body = data.split(b"end_header\n", 1)
        self.assertIn(b"element vertex 2", header)
        self.assertEqual(len(body), 2 * 15)
        self.assertEqual(body[12:15], bytes([10, 20, 30]))

    def test_splats_have_3dgs_fields(self):
        points = np.array([[i, j, 0] for i in range(3) for j in range(2)], np.float32)
        colors = np.full((6, 3), 128, np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "splat.ply"
            write_splat_ply(path, points, colors)
            data = path.read_bytes()
        header, body = data.split(b"end_header\n", 1)
        self.assertEqual(header.count(b"property float"), 62)
        self.assertEqual(len(body), 6 * 62 * 4)
        first = np.frombuffer(body, dtype="<f4").reshape(6, 62)[0]
        self.assertAlmostEqual(first[54], np.log(0.65 / 0.35))
        self.assertEqual(first[58], 1.0)


if __name__ == "__main__":
    unittest.main()
