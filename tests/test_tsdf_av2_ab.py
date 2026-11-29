import types
import unittest

import numpy as np

from tsdf_av2_ab import (annotation_rectangle_mask, bounded_block_coordinates,
                        boxes_in_anchor, intrinsic_matrix,
                        splat_quaternions_from_normals, world_to_camera)


class TsdfAv2AbTests(unittest.TestCase):
    def test_intrinsic_resize_and_pose_inverse(self):
        intr = {"width_px": 640, "height_px": 480,
                "fx_px": 400, "fy_px": 420,
                "cx_px": 320, "cy_px": 240}
        np.testing.assert_allclose(intrinsic_matrix(intr, 320, 240),
                                   [[200, 0, 160], [0, 210, 120], [0, 0, 1]])
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        translation = np.array([3, 4, 5])
        extrinsic = world_to_camera(rotation, translation)
        local = extrinsic[:3, :3] @ translation + extrinsic[:3, 3]
        np.testing.assert_allclose(local, [0, 0, 0])

    def test_annotation_box_mask_excludes_projected_vehicle(self):
        intrinsic = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
        box = ({}, np.array([0, 0, 5]), np.array([1, 1, 1]), np.eye(3))
        mask = annotation_rectangle_mask([box], np.eye(3), np.zeros(3),
                                         intrinsic, (100, 100), padding_px=0)
        self.assertTrue(mask[50, 50])
        self.assertFalse(mask[5, 5])
        behind = ({}, np.array([0, 0, -5]), np.ones(3), np.eye(3))
        self.assertFalse(annotation_rectangle_mask(
            [behind], np.eye(3), np.zeros(3), intrinsic, (100, 100)).any())

    def test_box_alignment_matches_camera_anchor_and_near_plane(self):
        # O ego atual avançou 2 m: a caixa atual a 3 m fica a 5 m do anchor.
        box_current = ({}, np.array([0, 0, 3]), np.ones(3), np.eye(3))
        aligned = boxes_in_anchor([box_current], np.eye(3),
                                  np.array([0, 0, 2]))
        np.testing.assert_allclose(aligned[0][1], [0, 0, 5])
        intrinsic = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
        mask = annotation_rectangle_mask(aligned, np.eye(3), np.zeros(3),
                                         intrinsic, (100, 100), padding_px=0)
        self.assertTrue(mask[50, 50])
        # Uma caixa que cruza a câmera deve incluir arestas cortadas no near.
        crossing = ({}, np.array([0, 0, 0.4]), np.array([0.2, 0.2, 0.5]),
                    np.eye(3))
        near_mask = annotation_rectangle_mask(
            [crossing], np.eye(3), np.zeros(3), intrinsic, (100, 100))
        self.assertTrue(near_mask[50, 50])

    def test_splat_normal_rotation(self):
        normals = np.array([[0, 0, 1], [1, 0, 0], [0, 0, -1]], np.float32)
        quats = splat_quaternions_from_normals(normals)
        self.assertAlmostEqual(float(np.linalg.norm(quats[1])), 1.0,
                               places=6)
        np.testing.assert_allclose(quats[0], [0, 0, 0, 1])
        np.testing.assert_allclose(quats[2], [1, 0, 0, 0])

    def test_block_budget_never_exceeds_cap(self):
        class Tensor:
            def __init__(self, values, **_kwargs):
                self.values = np.asarray(values)

            def cpu(self):
                return self

            def numpy(self):
                return self.values

        class Grid:
            def compute_unique_block_coordinates(self, *_args):
                return Tensor([[x, 0, 0] for x in range(10)])

        fake_o3d = types.SimpleNamespace(core=types.SimpleNamespace(
            Tensor=Tensor, int32=np.int32))
        known = set()
        coords, rejected = bounded_block_coordinates(
            Grid(), None, None, None, o3d=fake_o3d, device="CPU:0",
            voxel_m=0.2, block_resolution=8, block_cap=3,
            radius_m=35, depth_max_m=35, truncation_voxels=3,
            known=known)
        self.assertEqual(coords.values.shape, (3, 3))
        self.assertEqual(len(known), 3)
        self.assertEqual(rejected, 7)


if __name__ == "__main__":
    unittest.main()
