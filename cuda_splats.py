"""Desprojeção e orientação dos splats AV2 na GPU CUDA."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=16)
def _sample_grid(h: int, w: int, stride: int, device_index: int
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Reutiliza a grade CUDA de cada resoluÃ§Ã£o sem recalculÃ¡-la a cada quadro."""
    device = torch.device("cuda", device_index)
    return torch.meshgrid(
        torch.arange(0, h, stride, device=device, dtype=torch.float32),
        torch.arange(0, w, stride, device=device, dtype=torch.float32),
        indexing="ij")


def _matrix_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    """Converte matrizes de rotação em quatérnios XYZW na GPU."""
    m00, m11, m22 = matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 2, 2]
    q = torch.stack((
        torch.copysign(torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=0)) * 0.5,
                       matrix[:, 2, 1] - matrix[:, 1, 2]),
        torch.copysign(torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=0)) * 0.5,
                       matrix[:, 0, 2] - matrix[:, 2, 0]),
        torch.copysign(torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=0)) * 0.5,
                       matrix[:, 1, 0] - matrix[:, 0, 1]),
        torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=0)) * 0.5,
    ), dim=1)
    return torch.nn.functional.normalize(q, dim=1)


@torch.no_grad()
def guided_depth_filter_cuda(depth: np.ndarray, frame: np.ndarray) -> torch.Tensor:
    """Reduz ondulações locais sem misturar lados de uma oclusão."""
    device = torch.device("cuda")
    original = torch.as_tensor(depth, device=device, dtype=torch.float32)
    valid = torch.isfinite(original) & (original > 0.7) & (original < 60)
    safe = torch.where(valid, original, 0.0)
    bgr = torch.as_tensor(frame, device=device, dtype=torch.float32)
    gray = 0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]
    sigma_depth = torch.maximum(torch.full_like(safe, 0.15), 0.025 * safe)
    total = safe.clone()
    weights = torch.ones_like(safe)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == 0 and dx == 0:
                continue
            neighbor = torch.roll(safe, (dy, dx), dims=(0, 1))
            neighbor_valid = torch.roll(valid, (dy, dx), dims=(0, 1))
            neighbor_gray = torch.roll(gray, (dy, dx), dims=(0, 1))
            compatible = valid & neighbor_valid
            if dy > 0:
                compatible[:dy] = False
            elif dy < 0:
                compatible[dy:] = False
            if dx > 0:
                compatible[:, :dx] = False
            elif dx < 0:
                compatible[:, dx:] = False
            distance = ((neighbor - safe) / sigma_depth).square()
            color = ((neighbor_gray - gray) / 50.0).square()
            spatial = math.exp(-(dx * dx + dy * dy) / 4.5)
            weight = torch.where(compatible,
                                 torch.exp(-0.5 * (distance + color)) * spatial,
                                 0.0)
            total += neighbor * weight
            weights += weight
    filtered = total / weights
    limit = torch.maximum(torch.full_like(safe, 0.20), 0.025 * safe)
    filtered = torch.minimum(torch.maximum(filtered, safe - limit), safe + limit)
    return torch.where(valid, filtered, original)


@torch.no_grad()
def make_camera_splats_cuda(
        frame: np.ndarray, depth: np.ndarray, intrinsics: dict,
        rotation: np.ndarray, translation: np.ndarray,
        stride: int = 2, max_depth_m: float = 60.0,
        scale_multiplier: float = 0.86,
        smooth_depth: bool = False,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mantém a geometria do caminho CPU, inclusive as bordas de oclusão."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível")
    device = torch.device("cuda")
    h, w = depth.shape
    source_w, source_h = intrinsics["width_px"], intrinsics["height_px"]
    fx = intrinsics["fx_px"] * w / source_w
    fy = intrinsics["fy_px"] * h / source_h
    cx = intrinsics["cx_px"] * w / source_w
    cy = intrinsics["cy_px"] * h / source_h
    if smooth_depth:
        d = guided_depth_filter_cuda(depth, frame)[::stride, ::stride].contiguous()
    else:
        d = torch.as_tensor(np.ascontiguousarray(depth[::stride, ::stride]),
                            device=device, dtype=torch.float32)
    bgr = torch.as_tensor(np.ascontiguousarray(frame[::stride, ::stride]),
                          device=device, dtype=torch.uint8)
    yy, xx = _sample_grid(h, w, stride, torch.cuda.current_device())
    valid = torch.isfinite(d) & (d > 0.7) & (d < max_depth_m)
    support = torch.zeros_like(d, dtype=torch.uint8)
    tolerance = torch.maximum(torch.full_like(d, 0.18), 0.03 * d)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor_depth = torch.roll(d, (dy, dx), dims=(0, 1))
            neighbor_valid = torch.roll(valid, (dy, dx), dims=(0, 1))
            compatible = neighbor_valid & ((neighbor_depth - d).abs() < tolerance)
            if dy > 0:
                compatible[:dy] = False
            elif dy < 0:
                compatible[dy:] = False
            if dx > 0:
                compatible[:, :dx] = False
            elif dx < 0:
                compatible[:, dx:] = False
            support += compatible.to(torch.uint8)
    valid &= support >= 2
    local = torch.stack(((xx - cx) * d / fx,
                         (yy - cy) * d / fy, d), dim=-1)
    rot = torch.as_tensor(rotation, device=device, dtype=torch.float32)
    trans = torch.as_tensor(translation, device=device, dtype=torch.float32)
    points = local[valid] @ rot.T + trans
    rgb = bgr[..., [2, 1, 0]][valid]
    colors = torch.cat((rgb, torch.full((len(rgb), 1), 248,
                                       device=device, dtype=torch.uint8)), dim=1)
    bgr16 = bgr.to(torch.int16)
    contrast = torch.zeros_like(d)
    for axis in (0, 1):
        for shift in (-1, 1):
            difference = (bgr16 - torch.roll(bgr16, shift, dims=axis)).abs()
            difference = difference.amax(dim=2).to(torch.float32)
            if axis == 0:
                difference[0 if shift == 1 else -1] = 0
            else:
                difference[:, 0 if shift == 1 else -1] = 0
            contrast = torch.maximum(contrast, difference)
    detail_factor = 1.0 - 0.18 * ((contrast - 18.0) / 72.0).clamp(0, 1)
    footprint = (d[valid] * stride * scale_multiplier
                 * detail_factor[valid] / min(fx, fy))
    radius = footprint.clamp(0.018, 0.35)
    scales = torch.stack((radius, radius, radius * 0.25), dim=1)
    base_quat = torch.as_tensor(Rotation.from_matrix(rotation).as_quat(),
                                device=device, dtype=torch.float32)
    quats = base_quat.expand(len(points), 4).clone()

    def tangent(axis: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        next_xyz = torch.roll(local, -1, dims=axis)
        prev_xyz = torch.roll(local, 1, dims=axis)
        next_depth = torch.roll(d, -1, dims=axis)
        prev_depth = torch.roll(d, 1, dims=axis)
        next_valid = torch.roll(valid, -1, dims=axis)
        prev_valid = torch.roll(valid, 1, dims=axis)
        tolerance = torch.maximum(torch.full_like(d, 0.18), 0.03 * d)
        next_ok = valid & next_valid & ((next_depth - d).abs() < tolerance)
        prev_ok = valid & prev_valid & ((prev_depth - d).abs() < tolerance)
        if axis == 0:
            next_ok[-1] = False
            prev_ok[0] = False
        else:
            next_ok[:, -1] = False
            prev_ok[:, 0] = False
        forward = next_xyz - local
        backward = local - prev_xyz
        both = next_ok & prev_ok
        direction = torch.where(both[..., None], 0.5 * (forward + backward),
                                torch.where(next_ok[..., None], forward, backward))
        return direction, next_ok | prev_ok, both

    tx, x_ok, x_both = tangent(1)
    ty, y_ok, y_both = tangent(0)
    sx = torch.linalg.norm(tx, dim=-1)
    ty_length = torch.linalg.norm(ty, dim=-1)
    ex = tx / sx.clamp_min(1e-6)[..., None]
    normal = torch.cross(ex, ty, dim=-1)
    sy = torch.linalg.norm(normal, dim=-1)
    footprint_x = d * stride / fx
    footprint_y = d * stride / fy
    surface_ok = (valid & x_ok & y_ok & (sx > 0.015) & (sy > 0.015)
                  & (sx < 2.2 * footprint_x)
                  & (ty_length < 2.2 * footprint_y))
    if bool(surface_ok.any()):
        normal = normal / sy.clamp_min(1e-6)[..., None]
        ey = torch.cross(normal, ex, dim=-1)
        basis = torch.stack((ex[surface_ok], ey[surface_ok],
                             normal[surface_ok]), dim=-1)
        world_basis = rot @ basis
        selected = surface_ok[valid]
        quats[selected] = _matrix_to_quat(world_basis)
        sx_ok, sy_ok = sx[surface_ok], sy[surface_ok]
        edge_factor = torch.where(x_both & y_both, 1.0, 0.85)
        adaptive = (scale_multiplier * detail_factor[surface_ok]
                    * edge_factor[surface_ok])
        scales[selected] = torch.stack((
            (sx_ok * adaptive).clamp(0.018, 0.75),
            (sy_ok * adaptive).clamp(0.018, 0.75),
            (torch.minimum(sx_ok, sy_ok) * 0.055).clamp(0.008, 0.045)), dim=1)
    return (points.cpu().numpy(), colors.cpu().numpy(),
            scales.cpu().numpy(), quats.cpu().numpy())
