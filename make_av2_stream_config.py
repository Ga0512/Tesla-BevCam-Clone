"""Gera configuração de vídeos nomeados usando a calibração do Argoverse 2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scipy.spatial.transform import Rotation

from multicam_av2 import Av2Calibration


INTRINSIC_KEYS = ("fx_px", "fy_px", "cx_px", "cy_px", "width_px", "height_px")


def camera_mapping(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise ValueError("Use --camera nome=arquivo.mp4")
    name, source = text.split("=", 1)
    if not name or not source:
        raise ValueError("Use --camera nome=arquivo.mp4")
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Vídeo da câmera {name} não encontrado: {path}")
    return name, path


def build_config(root: Path, output: Path,
                 mappings: list[tuple[str, Path]]) -> dict:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    known_cameras = set(manifest["cameras"])
    if not manifest["frames"]:
        raise ValueError("Manifesto AV2 sem quadros")
    anchor_ns = int(manifest["frames"][0]["timestamp_ns"])
    calibration = Av2Calibration(root)

    if not 1 <= len(mappings) <= 8:
        raise ValueError("Informe de 1 a 8 argumentos --camera")
    names = [name for name, _ in mappings]
    if len(set(names)) != len(names):
        raise ValueError("Nomes de câmera duplicados")

    cameras: list[dict] = []
    output_dir = output.parent.resolve()
    for name, video in mappings:
        if name not in known_cameras:
            raise ValueError(f"Câmera AV2 desconhecida: {name}. "
                             f"Válidas: {', '.join(manifest['cameras'])}")
        if name not in calibration.intrinsics or name not in calibration.extrinsics:
            raise ValueError(f"Calibração AV2 ausente para {name}")
        intrinsics = calibration.intrinsics[name]
        rotation, translation = calibration.camera_transform(
            name, anchor_ns, anchor_ns)
        quaternion = Rotation.from_matrix(rotation).as_quat()
        try:
            source = os.path.relpath(video, output_dir).replace("\\", "/")
        except ValueError:
            # Unidades diferentes no Windows exigem caminho absoluto.
            source = str(video)
        cameras.append({
            "name": name,
            "source": source,
            "intrinsics": {
                key: (int(intrinsics[key]) if key in ("width_px", "height_px")
                      else float(intrinsics[key]))
                for key in INTRINSIC_KEYS
            },
            "rotation_world_from_camera_xyzw": quaternion.tolist(),
            "translation_world_from_camera_m": translation.tolist(),
        })
    return {"cameras": cameras}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("datasets/av2_eight_full"),
                        help="Pasta AV2 com manifest.json e calibration/")
    parser.add_argument("--output", type=Path,
                        default=Path("configs/av2_stream.json"),
                        help="Arquivo JSON a criar")
    parser.add_argument("--camera", action="append", required=True,
                        metavar="NOME=VIDEO",
                        help="Associe cada nome AV2 ao seu MP4; repita até 8 vezes")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f"Saída existente: {args.output}; use --overwrite")
    try:
        mappings = [camera_mapping(value) for value in args.camera]
        config = build_config(args.input, args.output, mappings)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Configuração: {args.output}")
    for camera in config["cameras"]:
        print(f"  {camera['name']} <- {camera['source']}")


if __name__ == "__main__":
    main()
