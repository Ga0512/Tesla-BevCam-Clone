"""Geometria e exportação da nuvem de pontos do BevTesla."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float = 1.2

    @classmethod
    def for_size(cls, width: int, height: int,
                 profile: str = "dash") -> "CameraIntrinsics":
        # Perfis aproximados dos dois vídeos frontais usados no projeto.
        if profile == "acc":
            return cls(
                fx=900.0 * width / 1280.0,
                fy=900.0 * height / 718.0,
                cx=width / 2.0,
                cy=258.0 * height / 718.0,
                height_m=1.6,
            )
        if profile != "dash":
            raise ValueError(f"perfil de câmera desconhecido: {profile}")
        # Escalar cada eixo evita deformação ao mudar a resolução de amostragem.
        return cls(
            fx=440.0 * width / 640.0,
            fy=440.0 * height / 360.0,
            cx=width / 2.0,
            cy=258.0 * height / 360.0,
        )


def make_cloud(frame_bgr: np.ndarray, depth_m: np.ndarray,
               intr: CameraIntrinsics, stride: int = 1,
               max_depth_m: float = 78.0) -> tuple[np.ndarray, np.ndarray]:
    """Desprojeta depth axial para ego XYZ: direita, frente, cima."""
    if stride < 1:
        raise ValueError("stride precisa ser >= 1")
    if frame_bgr.shape[:2] != depth_m.shape:
        raise ValueError("frame e depth precisam ter a mesma resolução")
    h, w = depth_m.shape
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    d = depth_m[::stride, ::stride]
    # O DA2 métrico satura perto de 80 m; a faixa alta é sobretudo céu.
    valid = (np.isfinite(d) & (d >= 0.5) & (d < max_depth_m)
             & (yy >= intr.cy - 0.25 * h))
    x = (xx[valid] - intr.cx) * d[valid] / intr.fx
    y = d[valid]
    z = intr.height_m - (yy[valid] - intr.cy) * d[valid] / intr.fy
    points = np.column_stack((x, y, z)).astype(np.float32, copy=False)
    colors = cv2.cvtColor(frame_bgr[::stride, ::stride], cv2.COLOR_BGR2RGB)[valid]
    return points, colors


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Escreve PLY binário RGB compacto, sem arredondar as coordenadas."""
    if len(points) != len(colors):
        raise ValueError("points e colors têm tamanhos diferentes")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    vertices = np.empty(len(points), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = points[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, i]
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        vertices.tofile(file)


def write_splat_ply(path: Path, points: np.ndarray, colors: np.ndarray,
                    k: int = 4, opacity: float = 0.65,
                    scale_multiplier: float = 1.4) -> None:
    """Inicializa um Gaussian por ponto no formato PLY 3DGS (SH grau 3).

    Escala isotrópica por vizinhos, rotação identidade e cor SH-DC.
    A opacidade visual é maior que a inicialização de treino: não há treino.
    """
    if len(points) != len(colors):
        raise ValueError("points e colors têm tamanhos diferentes")
    if len(points) < k + 1:
        raise ValueError("a nuvem precisa de pelo menos k+1 pontos")
    if not 0 < opacity < 1 or scale_multiplier <= 0:
        raise ValueError("opacity precisa estar entre 0 e 1 e escala > 0")
    path.parent.mkdir(parents=True, exist_ok=True)
    distances, _ = cKDTree(points).query(points, k=k + 1, workers=-1)
    scale = np.log(np.maximum(distances[:, 1:].mean(axis=1) * scale_multiplier, 1e-4))
    names = (["x", "y", "z", "nx", "ny", "nz"]
             + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(45)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)]
             + [f"rot_{i}" for i in range(4)])
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              + "".join(f"property float {name}\n" for name in names)
              + "end_header\n")
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        # Blocos limitam a memória mesmo em snapshots densos.
        for start in range(0, len(points), 100_000):
            end = min(start + 100_000, len(points))
            data = np.zeros((end - start, len(names)), dtype="<f4")
            data[:, :3] = points[start:end]
            data[:, 6:9] = ((colors[start:end].astype(np.float32) / 255.0 - 0.5)
                            / 0.28209479177387814)
            data[:, 54] = np.log(opacity / (1.0 - opacity))
            data[:, 55:58] = scale[start:end, None]
            data[:, 58] = 1.0  # quaternion wxyz
            data.tofile(file)
