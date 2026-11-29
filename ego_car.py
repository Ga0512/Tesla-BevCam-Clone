"""Adiciona um sedan 3D realista e estático ao referencial do veículo ego."""

from __future__ import annotations

import argparse
from pathlib import Path


MODEL_PATH = Path(__file__).resolve().parent / "models/ego_graphite_sedan.glb"

# No GLB: -X aponta para a frente, +Y para cima e +Z para a esquerda.
# Na cena: +X direita, +Y frente e +Z cima.
MODEL_TO_WORLD = [
    [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
]


def log_ego_car(rr, model_path: Path = MODEL_PATH) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    rr.log("world/ego", rr.Transform3D(mat3x3=MODEL_TO_WORLD), static=True)
    rr.log("world/ego/model", rr.Asset3D(path=model_path), static=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--grpc-url", default="rerun+http://127.0.0.1:9882/proxy")
    parser.add_argument("--rrd", type=Path,
                        default=Path("pointclouds/av2_eight_full/ego_overlay.rrd"))
    args = parser.parse_args()
    import rerun as rr

    args.rrd.parent.mkdir(parents=True, exist_ok=True)
    rr.init("BevTesla AV2 todos os quadros", recording_id=args.recording_id,
            send_properties=False)
    rr.set_sinks(rr.GrpcSink(args.grpc_url), rr.FileSink(str(args.rrd)))
    log_ego_car(rr)
    stream = rr.get_data_recording()
    if stream is not None:
        stream.flush(timeout_sec=30.0)
    print(f"Sedan ego enviado ao Rerun e salvo em {args.rrd}", flush=True)


if __name__ == "__main__":
    main()
