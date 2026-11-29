import unittest
from dataclasses import replace

import numpy as np

from dynamic_retention import (DynamicObjectObservation, DynamicRetention,
                               DynamicSplatMemory)
from stream_detections import TrackedDetection


def detection(camera="front", track_id=1, class_name="car",
              center=(0.0, 10.0, 0.8), confidence=0.9):
    return TrackedDetection(
        camera_name=camera,
        track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        box_xyxy=np.array([0, 0, 20, 20], np.float32),
        center_world=np.array(center, np.float32),
        half_sizes=np.array([0.95, 2.25, 0.75], np.float32),
        yaw=0.0,
        depth_m=10.0,
    )


def pose(y=0.0):
    result = np.eye(4)
    result[1, 3] = y
    return result


def splat_observation(key="car-1", center_y=10.0, n=2):
    centers = np.zeros((n, 3), np.float32)
    centers[:, 1] = center_y + np.arange(n) * 0.5
    return DynamicObjectObservation(
        key=key, class_name="car",
        center_ego=np.array([0.0, center_y, 0.8], np.float32),
        half_sizes=np.array([0.95, 2.25, 0.75], np.float32),
        yaw_ego=0.0,
        splat_centers_ego=centers,
        splat_colors=np.tile([120, 180, 210, 248], (n, 1)).astype(np.uint8),
        splat_scales=np.full((n, 3), 0.1, np.float32),
        splat_quaternions=np.tile([0, 0, 0, 1], (n, 1)).astype(np.float32),
    )


class DynamicRetentionTests(unittest.TestCase):
    def test_ego_motion_moves_retained_box_in_local_view(self):
        memory = DynamicRetention(vehicle_ttl_s=1.8)
        current = memory.update([detection()], 0.0, pose())
        self.assertEqual(len(current), 1)
        self.assertFalse(current[0].stale)
        hidden = memory.update([], 0.5, pose(y=2.0))
        self.assertEqual(len(hidden), 1)
        self.assertTrue(hidden[0].stale)
        np.testing.assert_allclose(hidden[0].center_global, [0, 10, 0.8])
        np.testing.assert_allclose(hidden[0].center_ego, [0, 8, 0.8])
        self.assertEqual(memory.update([], 1.81, pose(y=3.0)), [])

    def test_current_multiview_and_history_are_not_drawn_twice(self):
        memory = DynamicRetention()
        front = detection(camera="front", center=(0, 10, 0.8))
        side = detection(camera="side", center=(0.3, 10.1, 0.8),
                         confidence=0.85)
        same_instant = memory.update([front, side], 0.0, pose())
        self.assertEqual(len(same_instant), 1)
        self.assertEqual(same_instant[0].camera_name, "front")
        # O histórico lateral deve ceder lugar ao rastreio frontal atual.
        later = memory.update([detection(center=(0, 11.0, 0.8))],
                              0.2, pose())
        self.assertEqual(len(later), 1)
        self.assertFalse(later[0].stale)

    def test_pedestrian_expires_before_vehicle_and_memory_is_bounded(self):
        memory = DynamicRetention(vehicle_ttl_s=2.0,
                                  pedestrian_ttl_s=0.7, max_tracks=2)
        memory.update([
            detection(track_id=1),
            detection(track_id=2, class_name="person", center=(4, 10, 0.8)),
        ], 0.0, pose())
        after = memory.update([], 0.8, pose())
        self.assertEqual([item.class_name for item in after], ["car"])
        memory.update([detection(track_id=3, center=(8, 10, 0.8)),
                       detection(track_id=4, center=(12, 10, 0.8))],
                      0.9, pose())
        self.assertLessEqual(memory.stored_count, 2)

    def test_pose_is_required_and_timestamp_must_increase(self):
        memory = DynamicRetention()
        with self.assertRaises(ValueError):
            memory.update([], 0.0, np.zeros((4, 4)))
        memory.update([], 1.0, pose())
        with self.assertRaises(ValueError):
            memory.update([], 0.5, pose())


class DynamicSplatMemoryTests(unittest.TestCase):
    def test_reprojects_cached_splats_after_ego_moves(self):
        memory = DynamicSplatMemory()
        memory.update([splat_observation()], 0.0, pose())
        hidden = memory.update([], 0.5, pose(y=2.0))
        self.assertEqual(len(hidden), 1)
        self.assertTrue(hidden[0].stale)
        np.testing.assert_allclose(hidden[0].center_ego, [0, 8, 0.8])
        np.testing.assert_allclose(hidden[0].splat_centers_ego[:, 1],
                                   [8.0, 8.5])
        np.testing.assert_allclose(hidden[0].splat_quaternions,
                                   np.tile([0, 0, 0, 1], (2, 1)), atol=1e-6)

    def test_short_velocity_prediction_and_expiry(self):
        memory = DynamicSplatMemory(vehicle_ttl_s=1.5,
                                    prediction_horizon_s=0.8)
        memory.update([splat_observation(center_y=10.0)], 0.0, pose())
        memory.update([splat_observation(center_y=11.0)], 0.5, pose())
        hidden = memory.update([], 1.0, pose())
        self.assertAlmostEqual(float(hidden[0].center_ego[1]), 12.0)
        self.assertAlmostEqual(float(hidden[0].splat_centers_ego[0, 1]), 12.0)
        held = memory.update([], 1.5, pose())
        self.assertAlmostEqual(float(held[0].center_ego[1]), 12.6, places=5)
        self.assertEqual(memory.update([], 2.01, pose()), [])

    def test_cached_geometry_rotates_into_new_ego_view(self):
        memory = DynamicSplatMemory()
        memory.update([splat_observation()], 0.0, pose())
        turned = np.eye(4)
        turned[:2, :2] = [[0, -1], [1, 0]]
        hidden = memory.update([], 0.1, turned)[0]
        np.testing.assert_allclose(hidden.center_ego, [10, 0, 0.8], atol=1e-6)
        np.testing.assert_allclose(hidden.splat_centers_ego[:, :2],
                                   [[10, 0], [10.5, 0]], atol=1e-6)

    def test_cached_geometry_follows_object_turn(self):
        memory = DynamicSplatMemory()
        memory.update([splat_observation()], 0.0, pose())
        turned = replace(
            splat_observation(), yaw_ego=np.pi / 2,
            splat_centers_ego=np.empty((0, 3), np.float32),
            splat_colors=np.empty((0, 4), np.uint8),
            splat_scales=np.empty((0, 3), np.float32),
            splat_quaternions=np.empty((0, 4), np.float32))
        result = memory.update([turned], 0.1, pose())[0]
        np.testing.assert_allclose(result.splat_centers_ego[1, :2],
                                   [-0.5, 10.0], atol=1e-6)

    def test_splat_caps_bound_cache(self):
        memory = DynamicSplatMemory(max_objects=2, max_splats_per_object=3,
                                    max_total_splats=5)
        memory.update([splat_observation("a", n=20),
                       splat_observation("b", center_y=20, n=20)],
                      0.0, pose())
        self.assertEqual(memory.stored_count, 2)
        self.assertLessEqual(memory.stored_splats, 5)
        self.assertTrue(all(item.splat_centers_ego.shape[0] <= 3 for item in
                            memory.update([], 0.1, pose())))


if __name__ == "__main__":
    unittest.main()
