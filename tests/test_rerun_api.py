import unittest

import numpy as np
import rerun as rr


class RerunApiTests(unittest.TestCase):
    def test_archetypes_used_by_pipeline(self):
        rr.Clear(recursive=False)
        rr.Radius.ui_points(3.0)
        splats = rr.GaussianSplats3D(
            centers=np.array([[0.0, 1.0, 0.0]], np.float32),
            scales=np.array([[0.2, 0.2, 0.1]], np.float32),
            colors=np.array([[100, 110, 120, 225]], np.uint8),
        )
        self.assertIsNotNone(splats)
        mesh = rr.Mesh3D(
            vertex_positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
            triangle_indices=np.array([[0, 1, 2]], np.uint32),
            vertex_colors=np.array([[15, 145, 245]] * 3, np.uint8),
            albedo_factor=[255, 255, 255, 175],
        )
        self.assertIsNotNone(mesh)
        boxes = rr.Boxes3D(
            centers=[[0.0, 10.0, 0.75]],
            half_sizes=[[0.95, 2.25, 0.75]],
            quaternions=[[0.0, 0.0, 0.3826834, 0.9238795]],
            colors=[[30, 160, 255, 255]],
            radii=rr.Radius.ui_points(1.5),
            fill_mode="MajorWireframe",
            labels=["car #1"],
        )
        self.assertIsNotNone(boxes)


if __name__ == "__main__":
    unittest.main()
