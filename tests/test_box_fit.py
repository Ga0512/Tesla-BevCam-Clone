import unittest

import numpy as np

from box_fit import box_iou, fit_box, project_box
from pointcloud import CameraIntrinsics


class BoxFitTests(unittest.TestCase):
    def setUp(self):
        self.intr = CameraIntrinsics.for_size(960, 539, "acc")
        self.half = np.array([0.95, 2.25, 0.75], np.float32)

    def test_projected_box_changes_with_orientation(self):
        center = np.array([1.5, 16.0, 0.75], np.float32)
        straight = project_box(center, self.half, 0.0, self.intr)
        turned = project_box(center, self.half, np.deg2rad(50), self.intr)
        self.assertGreater(turned[2] - turned[0], straight[2] - straight[0])
        self.assertAlmostEqual(box_iou(straight, straight), 1.0)

    def test_fit_uses_depth_and_reprojects_to_detection(self):
        center = np.array([0.8, 15.0, 0.75], np.float32)
        target = project_box(center, self.half, 0.0, self.intr)
        depth = np.full((539, 960), np.nan, np.float32)
        x1, y1, x2, y2 = np.rint(target).astype(int)
        depth[max(0, y1):min(539, y2), max(0, x1):min(960, x2)] = 12.75
        fit = fit_box(target, depth, self.intr, (1.9, 1.5, 4.5), (960, 539))
        self.assertIsNotNone(fit)
        self.assertGreater(fit.iou, 0.6)
        self.assertLess(abs(fit.center[1] - center[1]), 3.0)


if __name__ == "__main__":
    unittest.main()
