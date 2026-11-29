import unittest

import cv2
import numpy as np

from lane_path import LeadVehicleStop
from pointcloud import CameraIntrinsics
from road_surface import RoadSurface


class LanePathTests(unittest.TestCase):
    def setUp(self):
        forward = np.linspace(2.0, 32.0, 31, dtype=np.float32)
        self.path = np.column_stack((np.zeros_like(forward), forward,
                                     np.full_like(forward, -0.575)))
        self.intr = CameraIntrinsics.for_size(640, 360)

    def test_stops_before_car_in_our_lane(self):
        result = LeadVehicleStop().update(
            self.path, [[800, 620, 1120, 900]], ["car"],
            self.intr, (1920, 1080), -0.6)
        self.assertIsNotNone(result)
        self.assertLess(result[-1, 1], 18.0)
        self.assertGreater(result[-1, 1], 15.0)

    def test_ignores_car_in_adjacent_lane(self):
        result = LeadVehicleStop().update(
            self.path, [[400, 620, 700, 900]], ["car"],
            self.intr, (1920, 1080), -0.6)
        self.assertEqual(result[-1, 1], 32.0)

    def test_road_mesh_keeps_objects_above_ground(self):
        road = RoadSurface()
        road.height = np.full(len(road.forward), -0.6, np.float32)
        points = np.array([[0, 10, -0.6], [0, 10, 0.4],
                           [8, 10, -0.6]], np.float32)
        self.assertEqual(road.covers_road_points(points).tolist(),
                         [True, False, False])

    def test_drivable_mesh_follows_observed_ground_width(self):
        intr = CameraIntrinsics.for_size(640, 359, "acc")
        h, w = 359, 640
        yy, xx = np.mgrid[:h, :w]
        depth = np.full((h, w), np.nan, np.float32)
        below = yy > intr.cy + 1
        depth[below] = intr.fy * intr.height_m / (yy[below] - intr.cy)
        lateral = (xx - intr.cx) * depth / intr.fx
        depth[np.abs(lateral) > 3.4] = np.nan
        frame = cv2.cvtColor(np.full((h, w), 50, np.uint8), cv2.COLOR_GRAY2BGR)
        road = RoadSurface(0.78, segment_drivable=True)
        vertices, _, _, _ = road.update(frame, depth, intr, [], (w, h))
        self.assertTrue(np.isfinite(vertices).all())
        self.assertGreater(float(np.median(road.right - road.left)), 5.0)
        self.assertLess(float(np.median(road.right - road.left)), 7.0)


if __name__ == "__main__":
    unittest.main()
