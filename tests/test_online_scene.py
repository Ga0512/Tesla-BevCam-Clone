import unittest

import numpy as np

from online_scene import OnlineSceneMap, advance_pose
from pointcloud import CameraIntrinsics


class OnlineSceneTests(unittest.TestCase):
    def test_camera_motion_moves_the_map_in_the_opposite_direction(self):
        current_from_previous = np.eye(4)
        current_from_previous[2, 3] = -1.0
        world_from_current = advance_pose(np.eye(4), current_from_previous)
        self.assertAlmostEqual(world_from_current[2, 3], 1.0)

        scene = OnlineSceneMap()
        scene.world_from_camera = world_from_current
        scene.world_points = np.array([[0.0, 0.0, 5.0]], np.float32)
        scene.colors = np.array([[10, 20, 30]], np.uint8)
        points, colors = scene._relative_map(CameraIntrinsics(20, 20, 16, 16))
        np.testing.assert_allclose(points[0], [0.0, 4.0, 1.2])
        np.testing.assert_array_equal(colors[0], [10, 20, 30])

    def test_map_fuses_static_points_and_keeps_box_points_separate(self):
        scene = OnlineSceneMap(max_points=1000, voxel_m=0.1, sample_stride=1)
        frame = np.full((32, 32, 3), 128, np.uint8)
        depth = np.full((32, 32), 3.0, np.float32)
        intr = CameraIntrinsics(20, 20, 16, 16)
        points, _, movers, _, stats = scene.update(
            frame, depth, [[12, 12, 20, 20]], (32, 32), intr, 0)
        self.assertTrue(stats.pose_valid)
        self.assertGreater(len(points), 0)
        self.assertGreater(len(movers), 0)
        count = len(points)

        scene._estimate_motion = lambda *_: (np.eye(4), 100)
        points, _, _, _, stats = scene.update(
            frame, depth, [[12, 12, 20, 20]], (32, 32), intr, 1)
        self.assertEqual(len(points), count)
        self.assertEqual(stats.inliers, 100)


if __name__ == "__main__":
    unittest.main()
