"""Converte um PLY RGB do BevTesla para PLY de Gaussian splats."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pointcloud import write_splat_ply


RGB_VERTEX = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
])


def read_rgb_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as file:
        header = []
        for _ in range(128):
            line = file.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        else:
            raise ValueError("cabeçalho PLY ausente ou longo demais")
        if "format binary_little_endian 1.0" not in header:
            raise ValueError("o conversor aceita PLY RGB binário little-endian")
        count_line = next((line for line in header if line.startswith("element vertex ")), None)
        if count_line is None:
            raise ValueError("PLY sem vértices")
        expected = [f"property {kind} {name}" for kind, name in (
            ("float", "x"), ("float", "y"), ("float", "z"),
            ("uchar", "red"), ("uchar", "green"), ("uchar", "blue"))]
        properties = [line for line in header if line.startswith("property ")]
        if properties != expected:
            raise ValueError("layout PLY esperado: x y z red green blue")
        count = int(count_line.split()[-1])
        vertices = np.fromfile(file, dtype=RGB_VERTEX, count=count)
    if len(vertices) != count:
        raise ValueError("PLY truncado")
    points = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
    colors = np.column_stack((vertices["red"], vertices["green"], vertices["blue"]))
    return points, colors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--opacity", type=float, default=0.65)
    parser.add_argument("--scale", type=float, default=1.4)
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + "_splat.ply")
    points, colors = read_rgb_ply(args.input)
    write_splat_ply(output, points, colors, opacity=args.opacity,
                    scale_multiplier=args.scale)
    print(f"{len(points):,} splats -> {output}")


if __name__ == "__main__":
    main()
