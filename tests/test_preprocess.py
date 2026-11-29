import unittest

import cv2
import numpy as np

from fusion import edge_aware_splat_scales, fill_small_depth_holes, splat_scales
from pointcloud import CameraIntrinsics
from preprocess import DepthStabilizer, filter_sky_and_hood, sky_mask


class PreprocessTests(unittest.TestCase):
    def test_acc_hood_is_removed_without_hiding_road_above_it(self):
        frame = np.full((100, 100, 3), 30, np.uint8)
        depth = np.full((100, 100), 5.0, np.float32)
        filtered = filter_sky_and_hood(frame, depth, hood_fraction=0.78)
        self.assertTrue(np.isfinite(filtered[77, 50]))
        self.assertTrue(np.isnan(filtered[78, 50]))

    def test_sky_mask_keeps_dark_objects_and_road(self):
        frame = np.full((100, 100, 3), 190, np.uint8)
        frame[65:] = 60
        frame[:65, 45:49] = 20
        mask = sky_mask(frame)
        self.assertTrue(mask[10, 10])
        self.assertFalse(mask[30, 46])
        self.assertFalse(mask[80, 10])

    def test_small_holes_only_between_compatible_neighbors(self):
        depth = np.full((5, 5), 2.0, np.float32)
        depth[2, 2] = np.nan
        self.assertAlmostEqual(fill_small_depth_holes(depth)[2, 2], 2.0)
        depth[1, 2] = 8.0
        self.assertTrue(np.isnan(fill_small_depth_holes(depth)[2, 2]))

    def test_depth_stabilization_reduces_frame_to_frame_jump(self):
        rng = np.random.default_rng(3)
        gray = rng.integers(0, 255, (64, 64), dtype=np.uint8)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        stabilizer = DepthStabilizer()
        stabilizer.update(frame, np.full((64, 64), 2.0, np.float32))
        smoothed = stabilizer.update(frame, np.full((64, 64), 2.2, np.float32))
        self.assertLess(float(smoothed[32, 32]), 2.2)
        self.assertGreater(float(smoothed[32, 32]), 2.0)

    def test_splat_footprint_grows_with_distance(self):
        points = np.array([[0, 5, 0], [0, 30, 0]], np.float32)
        intr = CameraIntrinsics(440, 440, 320, 258)
        scales = splat_scales(points, intr, pixel_stride=2)
        self.assertGreater(scales[1, 0], scales[0, 0])

    def test_splats_shrink_at_depth_discontinuity(self):
        depth = np.full((10, 10), 5.0, np.float32)
        depth[:, 5:] = 10.0
        intr = CameraIntrinsics(10, 10, 5, 5)
        points = np.array([[-2.0, 5.0, 1.2], [-0.5, 5.0, 1.2]], np.float32)
        scales = edge_aware_splat_scales(points, depth, intr, pixel_stride=1)
        self.assertLess(scales[1, 0], scales[0, 0])


if __name__ == "__main__":
    unittest.main()
