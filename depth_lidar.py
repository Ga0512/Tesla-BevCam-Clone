"""Desprojeção CUDA de depth métrico para uma nuvem XYZ sem RGB."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def depth_to_points_cuda(depth: np.ndarray, intrinsics: dict,
                         rotation: np.ndarray, translation: np.ndarray,
                         stride: int = 4, max_depth_m: float = 60.0,
                         ) -> np.ndarray:
    """Amostra depth e remove pixels isolados nas bordas de oclusão."""
    if not torch.cuda.is_available():
        raise RuntimeError("O modo LiDAR leve requer CUDA")
    if stride < 1:
        raise ValueError("stride deve ser positivo")
    height, width = depth.shape
    device = torch.device("cuda")
    sampled = np.ascontiguousarray(depth[::stride, ::stride])
    d = torch.as_tensor(sampled, device=device, dtype=torch.float32)
    valid = torch.isfinite(d) & (d > 0.7) & (d < max_depth_m)
    tolerance = torch.maximum(torch.full_like(d, 0.18), 0.03 * d)
    support = torch.zeros_like(d, dtype=torch.uint8)
    for axis in (0, 1):
        for shift in (-1, 1):
            adjacent = torch.roll(d, shift, dims=axis)
            good = (torch.roll(valid, shift, dims=axis)
                    & ((adjacent - d).abs() < tolerance))
            if axis == 0:
                good[0 if shift == 1 else -1] = False
            else:
                good[:, 0 if shift == 1 else -1] = False
            support += good.to(torch.uint8)
    valid &= support >= 2
    yy, xx = torch.meshgrid(
        torch.arange(0, height, stride, device=device, dtype=torch.float32),
        torch.arange(0, width, stride, device=device, dtype=torch.float32),
        indexing="ij")
    source_w = float(intrinsics["width_px"])
    source_h = float(intrinsics["height_px"])
    fx = float(intrinsics["fx_px"]) * width / source_w
    fy = float(intrinsics["fy_px"]) * height / source_h
    cx = float(intrinsics["cx_px"]) * width / source_w
    cy = float(intrinsics["cy_px"]) * height / source_h
    local = torch.stack(((xx[valid] - cx) * d[valid] / fx,
                         (yy[valid] - cy) * d[valid] / fy,
                         d[valid]), dim=1)
    rot = torch.as_tensor(rotation, device=device, dtype=torch.float32)
    origin = torch.as_tensor(translation, device=device, dtype=torch.float32)
    return (local @ rot.T + origin).cpu().numpy()


def write_xyz_ply(path: Path, points: np.ndarray) -> None:
    """Salva uma amostra binária XYZ sem cor para ferramentas de nuvem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(points, dtype="<f4")
    with path.open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\n"
                      f"element vertex {len(xyz)}\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "end_header\n").encode("ascii"))
        xyz.tofile(stream)
