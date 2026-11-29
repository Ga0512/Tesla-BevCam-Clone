"""Remove pontos altos sem apoio local apenas da cópia visual dos splats.

O filtro não altera depth, poses ou a nuvem original. A busca espacial usa
somente os pontos altos, que são uma fração da nuvem multicâmera.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.spatial import cKDTree


SplatArrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _keep_mask(
    points: np.ndarray,
    *,
    min_height_m: float,
    sixth_neighbor_m: float,
    second_neighbor_m: float,
) -> np.ndarray:
    """Mantém estruturas densas e traços verticais finos observados."""
    keep = np.ones(len(points), dtype=bool)
    high = np.flatnonzero(
        np.isfinite(points).all(axis=1) & (points[:, 2] > min_height_m)
    )
    if len(high) < 6:
        return keep

    elevated = np.asarray(points[high], dtype=np.float32)
    tree = cKDTree(elevated, compact_nodes=True)
    # k=[2, 6] evita materializar as seis distâncias por ponto.
    distances = tree.query(elevated, k=[2, 6], workers=-1)[0]
    sparse = ((distances[:, 0] > second_neighbor_m)
              & (distances[:, 1] > sixth_neighbor_m))
    if not np.any(sparse):
        return keep

    # Postes distantes podem ter amostras esparsas, mas alinhadas em Z.
    suspects = np.flatnonzero(sparse)
    _, neighbor_indices = tree.query(
        elevated[suspects], k=min(8, len(elevated)), workers=-1)
    neighbors = elevated[neighbor_indices]
    delta = neighbors - elevated[suspects, None, :]
    vertical = ((np.linalg.norm(delta[:, :, :2], axis=2) < 0.18)
                & (np.abs(delta[:, :, 2]) < 0.95))
    z_min = np.min(np.where(vertical, neighbors[:, :, 2], np.inf), axis=1)
    z_max = np.max(np.where(vertical, neighbors[:, :, 2], -np.inf), axis=1)
    pole_like = (vertical.sum(axis=1) >= 6) & ((z_max - z_min) > 0.4)
    sparse[suspects[pole_like]] = False

    keep[high[sparse]] = False
    return keep


def clean_splat_arrays(
    points: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    *,
    min_height_m: float = 3.5,
    sixth_neighbor_m: float = 0.30,
    second_neighbor_m: float = 0.08,
) -> tuple[SplatArrays, int]:
    """Devolve cópias alinhadas para renderização e a contagem removida.

    Os limites são conservadores: splats próximos ao piso ficam intactos e
    pontos altos só saem quando faltam vizinhos imediatos e apoio volumétrico.
    """
    arrays = (points, colors, scales, quats)
    if any(len(array) != len(points) for array in arrays):
        raise ValueError("Arrays de splats com comprimentos diferentes")
    keep = _keep_mask(
        points, min_height_m=min_height_m,
        sixth_neighbor_m=sixth_neighbor_m,
        second_neighbor_m=second_neighbor_m,
    )
    removed = len(points) - int(keep.sum())
    return tuple(array[keep] for array in arrays), removed  # type: ignore[return-value]


def clean_high_splats(
    clouds: Mapping[str, Mapping[str, np.ndarray]],
    *,
    min_height_m: float = 3.5,
    sixth_neighbor_m: float = 0.30,
    second_neighbor_m: float = 0.08,
) -> tuple[dict[str, dict[str, np.ndarray]], int]:
    """Limpa nuvens de várias câmeras sem modificar nenhum array de entrada.

    A densidade é estimada no conjunto das câmeras, preservando superfícies
    vistas por mais de uma câmera. A seleção final mantém os atributos de
    cada câmera na mesma ordem.
    """
    if not clouds:
        return {}, 0
    names = list(clouds)
    lengths = [len(clouds[name]["points"]) for name in names]
    points = np.concatenate([clouds[name]["points"] for name in names])
    keep = _keep_mask(
        points, min_height_m=min_height_m,
        sixth_neighbor_m=sixth_neighbor_m,
        second_neighbor_m=second_neighbor_m,
    )
    visual: dict[str, dict[str, np.ndarray]] = {}
    offset = 0
    for name, size in zip(names, lengths):
        selected = keep[offset:offset + size]
        cloud = clouds[name]
        if any(len(value) != size for value in cloud.values()):
            raise ValueError(f"Arrays de splats com comprimentos diferentes: {name}")
        visual[name] = {key: value[selected] for key, value in cloud.items()}
        offset += size
    return visual, len(points) - int(keep.sum())
