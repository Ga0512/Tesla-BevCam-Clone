"""Baixa um trecho curto e sincronizado de oito câmeras do Argoverse 2."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


LOG_ID = "02678d04-cc9f-3148-9f95-1ba66347dff9"
CAMERAS = (
    "ring_front_center", "ring_front_left", "ring_front_right",
    "ring_side_left", "ring_side_right", "ring_rear_left",
    "ring_rear_right", "stereo_front_left",
)
S3 = "https://argoverse.s3.amazonaws.com/"


def list_keys(prefix: str) -> list[str]:
    query = urllib.parse.urlencode({"list-type": "2", "prefix": prefix,
                                    "max-keys": "1000"})
    with urllib.request.urlopen(S3 + "?" + query, timeout=30) as response:
        root = ET.fromstring(response.read())
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return [node.text for node in root.findall("s:Contents/s:Key", ns)
            if node.text]


def download(key: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = S3 + urllib.parse.quote(key, safe="/")
    temp = destination.with_suffix(destination.suffix + ".part")
    urllib.request.urlretrieve(url, temp)
    temp.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--all-frames", action="store_true",
                        help="Usa todos os quadros da câmera frontal (~20 fps).")
    parser.add_argument("--output", type=Path, default=Path("datasets/av2_eight"))
    args = parser.parse_args()
    if args.seconds <= 0 or args.fps <= 0:
        parser.error("seconds e fps precisam ser positivos")

    base = f"datasets/av2/sensor/val/{LOG_ID}/"
    timestamps: dict[str, list[tuple[int, str]]] = {}
    for camera in CAMERAS:
        prefix = base + f"sensors/cameras/{camera}/"
        keys = list_keys(prefix)
        timestamps[camera] = sorted((int(Path(key).stem), key) for key in keys)
        if not timestamps[camera]:
            raise RuntimeError(f"Nenhuma imagem encontrada para {camera}")
        print(f"{camera}: {len(keys)} imagens disponíveis", flush=True)

    anchors = timestamps["ring_front_center"]
    start = anchors[0][0]
    if args.all_frames:
        targets = [stamp for stamp, _ in anchors]
    else:
        interval_ns = round(1e9 / args.fps)
        count = round(args.seconds * args.fps) + 1
        targets = [start + index * interval_ns for index in range(count)]
    frames = []
    jobs: dict[str, tuple[str, Path]] = {}
    for index, target in enumerate(targets):
        images = {}
        for camera in CAMERAS:
            stamp, key = min(timestamps[camera],
                             key=lambda item: abs(item[0] - target))
            if abs(stamp - target) > 40_000_000:
                raise RuntimeError(f"Sincronização >40 ms: {camera} no frame {index}")
            relative = f"images/{camera}/{stamp}.jpg"
            images[camera] = {"path": relative, "timestamp_ns": stamp,
                              "delta_ms": (stamp - target) / 1e6}
            jobs[key] = (key, args.output / relative)
        frames.append({"index": index, "timestamp_ns": target,
                       "time_s": (target - start) / 1e9, "images": images})

    for suffix in ("calibration/egovehicle_SE3_sensor.feather",
                   "calibration/intrinsics.feather",
                   "city_SE3_egovehicle.feather", "annotations.feather"):
        key = base + suffix
        jobs[key] = (key, args.output / suffix)

    print(f"Baixando {len(jobs)} arquivos de {len(targets)} quadros...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download, key, path) for key, path in jobs.values()]
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 25 == 0 or index == len(futures):
                print(f"{index}/{len(futures)} arquivos", flush=True)

    manifest = {"source": "Argoverse 2 Sensor val", "log_id": LOG_ID,
                "cameras": list(CAMERAS),
                "fps": 20.0 if args.all_frames else args.fps, "frames": frames}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Pronto: {args.output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
