"""Mapa 3D incremental com odometria visual RGB-D leve."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pointcloud import CameraIntrinsics, make_cloud


@dataclass(frozen=True)
class SceneStats:
    pose_valid: bool
    inliers: int
    map_points: int
    resets: int


def advance_pose(world_from_camera: np.ndarray,
                 current_from_previous: np.ndarray) -> np.ndarray:
    """Acumula o movimento estimado sem transformar repetidamente o mapa."""
    return world_from_camera @ np.linalg.inv(current_from_previous)


class OnlineSceneMap:
    """Funde apenas observações passadas em um mapa de voxels limitado."""

    def __init__(self, max_points: int = 120_000, voxel_m: float = 0.18,
                 max_age_frames: int = 180, sample_stride: int = 3):
        self.max_points = max_points
        self.voxel_m = voxel_m
        self.max_age_frames = max_age_frames
        self.sample_stride = sample_stride
        self.world_from_camera = np.eye(4, dtype=np.float64)
        self.world_points = np.empty((0, 3), np.float32)
        self.colors = np.empty((0, 3), np.uint8)
        self.seen_at = np.empty(0, np.int32)
        self.prev_gray: np.ndarray | None = None
        self.prev_depth: np.ndarray | None = None
        self.prev_mask: np.ndarray | None = None
        self.failures = 0
        self.resets = 0

    @staticmethod
    def _static_mask(depth: np.ndarray, boxes: list[list[float]],
                     source_size: tuple[int, int]) -> np.ndarray:
        h, w = depth.shape
        source_w, source_h = source_size
        mask = (np.isfinite(depth) & (depth > 0.5) & (depth < 78.0)).astype(np.uint8) * 255
        for x1, y1, x2, y2 in boxes:
            a = (max(0, int(x1 * w / source_w) - 4),
                 max(0, int(y1 * h / source_h) - 4))
            b = (min(w - 1, int(x2 * w / source_w) + 4),
                 min(h - 1, int(y2 * h / source_h) + 4))
            cv2.rectangle(mask, a, b, 0, -1)
        return mask

    def _estimate_motion(self, gray: np.ndarray, mask: np.ndarray,
                         intr: CameraIntrinsics) -> tuple[np.ndarray, int] | None:
        if self.prev_gray is None or self.prev_depth is None or self.prev_mask is None:
            return None
        features = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=700,
                                            qualityLevel=0.008, minDistance=7,
                                            mask=self.prev_mask)
        if features is None or len(features) < 40:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, features, None, winSize=(21, 21), maxLevel=3)
        if moved is None or status is None:
            return None
        old, new = features.reshape(-1, 2), moved.reshape(-1, 2)
        h, w = gray.shape
        ix, iy = np.rint(old).astype(np.int32).T
        jx, jy = np.rint(new).astype(np.int32).T
        inside = ((status.ravel() != 0) & (ix >= 0) & (ix < w)
                  & (iy >= 0) & (iy < h) & (jx >= 0) & (jx < w)
                  & (jy >= 0) & (jy < h))
        indices = np.flatnonzero(inside)
        if len(indices) < 40:
            return None
        indices = indices[mask[jy[indices], jx[indices]] > 0]
        d = self.prev_depth[iy[indices], ix[indices]]
        indices = indices[np.isfinite(d) & (d > 0.5) & (d < 78.0)]
        if len(indices) < 40:
            return None
        d = self.prev_depth[iy[indices], ix[indices]].astype(np.float64)
        xyz = np.column_stack(((old[indices, 0] - intr.cx) * d / intr.fx,
                               (old[indices, 1] - intr.cy) * d / intr.fy, d))
        pixels = new[indices].astype(np.float64)
        camera_matrix = np.array([[intr.fx, 0, intr.cx],
                                  [0, intr.fy, intr.cy], [0, 0, 1]], np.float64)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                xyz, pixels, camera_matrix, None, iterationsCount=100,
                reprojectionError=2.5, confidence=0.99,
                flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return None
        if not ok or inliers is None or len(inliers) < 25:
            return None
        if np.linalg.norm(tvec) > 3.0 or np.linalg.norm(rvec) > 0.18:
            return None
        rotation, _ = cv2.Rodrigues(rvec)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = tvec.ravel()
        return transform, len(inliers)

    def _merge(self, points: np.ndarray, colors: np.ndarray,
               intr: CameraIntrinsics, frame_idx: int) -> None:
        if not len(points):
            return
        # A geometria no mapa permanece fixa; somente novos pontos são adicionados.
        camera_points = np.column_stack((points[:, 0],
                                         intr.height_m - points[:, 2],
                                         points[:, 1])).astype(np.float32)
        rotation = self.world_from_camera[:3, :3]
        translation = self.world_from_camera[:3, 3]
        world = (camera_points @ rotation.T + translation).astype(np.float32)
        recent = self.seen_at >= frame_idx - self.max_age_frames
        old_points = self.world_points[recent]
        old_colors = self.colors[recent]
        old_seen = self.seen_at[recent]
        combined = np.concatenate((world, old_points))
        all_colors = np.concatenate((colors, old_colors))
        seen = np.concatenate((np.full(len(world), frame_idx, np.int32), old_seen))
        voxel = np.ascontiguousarray(np.floor(combined / self.voxel_m).astype(np.int32))
        packed = voxel.view(np.dtype((np.void, voxel.dtype.itemsize * 3))).ravel()
        _, keep = np.unique(packed, return_index=True)
        if len(keep) > self.max_points:
            distance = np.linalg.norm(combined[keep] - translation, axis=1)
            priority = (frame_idx - seen[keep]) * 0.04 + distance * 0.01
            keep = keep[np.argpartition(priority, self.max_points - 1)[:self.max_points]]
        self.world_points = combined[keep]
        self.colors = all_colors[keep]
        self.seen_at = seen[keep]

    def _relative_map(self, intr: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.world_points):
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
        rotation = self.world_from_camera[:3, :3]
        translation = self.world_from_camera[:3, 3]
        camera = (self.world_points - translation) @ rotation
        ego = np.column_stack((camera[:, 0], camera[:, 2],
                               intr.height_m - camera[:, 1])).astype(np.float32)
        visible = ((ego[:, 1] > -15.0) & (ego[:, 1] < 78.0)
                   & (np.abs(ego[:, 0]) < 45.0)
                   & (ego[:, 2] > -5.0) & (ego[:, 2] < 35.0))
        return ego[visible], self.colors[visible]

    def update(self, frame_bgr: np.ndarray, depth: np.ndarray,
               boxes: list[list[float]], source_size: tuple[int, int],
               intr: CameraIntrinsics, frame_idx: int,
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, SceneStats]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        mask = self._static_mask(depth, boxes, source_size)
        first = self.prev_gray is None
        motion = self._estimate_motion(gray, mask, intr)
        inliers = 0
        pose_valid = first or motion is not None
        if motion is not None:
            transform, inliers = motion
            self.world_from_camera = advance_pose(self.world_from_camera, transform)
            self.failures = 0
        elif not first:
            self.failures += 1
            if self.failures >= 3:
                # Recomeça o mapa se a câmera perdeu a localização por vários frames.
                self.world_points = np.empty((0, 3), np.float32)
                self.colors = np.empty((0, 3), np.uint8)
                self.seen_at = np.empty(0, np.int32)
                self.world_from_camera = np.eye(4, dtype=np.float64)
                self.failures = 0
                self.resets += 1
                pose_valid = True

        static_depth = depth.copy()
        static_depth[mask == 0] = np.nan
        static_points, static_colors = make_cloud(
            frame_bgr, static_depth, intr, stride=self.sample_stride)
        moving_depth = depth.copy()
        moving_depth[mask != 0] = np.nan
        moving_points, moving_colors = make_cloud(
            frame_bgr, moving_depth, intr, stride=self.sample_stride)
        if pose_valid:
            self._merge(static_points, static_colors, intr, frame_idx)
        self.prev_gray, self.prev_depth, self.prev_mask = gray, depth.copy(), mask
        points, colors = self._relative_map(intr)
        stats = SceneStats(pose_valid, inliers, len(points), self.resets)
        return points, colors, moving_points, moving_colors, stats
