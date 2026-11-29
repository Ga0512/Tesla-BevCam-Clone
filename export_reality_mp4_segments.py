"""Exporta um RRD longo em processos isolados, com limite de RAM.

Cada processo renderiza um trecho curto e termina, liberando o leitor RRD,
o SDK e o viewer. No fim, ffmpeg concatena os trechos sem recodificação.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil


def video_info(ffprobe: str, path: Path) -> tuple[int, str, int, int]:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=nb_frames,r_frame_rate,width,height",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    stream = json.loads(result.stdout)["streams"][0]
    return (int(stream["nb_frames"]), stream["r_frame_rate"],
            int(stream["width"]), int(stream["height"]))


def wait_for_ram(min_free_gb: float, timeout_s: float) -> None:
    """Espera a RAM do Windows voltar antes de abrir outro viewer."""
    deadline = time.monotonic() + timeout_s
    last_report = 0.0
    while True:
        free_gb = psutil.virtual_memory().available / 2**30
        if free_gb >= min_free_gb:
            return
        now = time.monotonic()
        if now >= deadline:
            raise MemoryError(f"RAM livre {free_gb:.2f} GiB; "
                              f"não recuperou {min_free_gb:.2f} GiB")
        if now - last_report >= 10.0:
            print(f"Aguardando RAM: {free_gb:.2f}/{min_free_gb:.2f} GiB livres",
                  flush=True)
            last_report = now
        time.sleep(0.5)


def run_worker(command: list[str], min_free_gb: float) -> None:
    process = subprocess.Popen(command)
    lowest = float("inf")

    def stop_own_tree() -> None:
        # O launcher python.exe do Windows pode deixar filhos se só ele parar.
        try:
            parent = psutil.Process(process.pid)
            children = parent.children(recursive=True)
            for child in reversed(children):
                try:
                    child.terminate()
                except psutil.Error:
                    pass
            parent.terminate()
            _, alive = psutil.wait_procs([*children, parent], timeout=10)
            for child in alive:
                try:
                    child.kill()
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        process.wait(timeout=10)

    try:
        while process.poll() is None:
            free_gb = psutil.virtual_memory().available / 2**30
            lowest = min(lowest, free_gb)
            if free_gb < min_free_gb:
                stop_own_tree()
                raise MemoryError(f"Worker encerrado: RAM livre {free_gb:.2f} GiB")
            time.sleep(0.25)
        if process.returncode != 0:
            raise RuntimeError(f"Worker encerrou com código {process.returncode}")
        print(f"Trecho concluído | mínima RAM livre={lowest:.2f} GiB", flush=True)
    finally:
        if process.poll() is None:
            stop_own_tree()


def export(args: argparse.Namespace) -> None:
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.overwrite:
        raise FileExistsError(output)
    if args.total_frames < 1 or args.segment_frames < 1 or args.fps < 1:
        raise ValueError("Quadros e FPS devem ser positivos")
    if args.min_free_gb <= 0 or args.ready_free_gb <= args.min_free_gb:
        raise ValueError("A RAM inicial exigida deve superar o limite de corte")
    ffmpeg = shutil.which(args.ffmpeg)
    if ffmpeg is None:
        raise FileNotFoundError(args.ffmpeg)
    ffprobe_path = Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt"
                                          else "ffprobe")
    ffprobe = str(ffprobe_path) if ffprobe_path.is_file() else shutil.which("ffprobe")
    if ffprobe is None:
        raise FileNotFoundError("ffprobe")
    if not args.rerun.is_file():
        raise FileNotFoundError(args.rerun)

    output.parent.mkdir(parents=True, exist_ok=True)
    recipe = {
        "source": str(source), "size": source.stat().st_size,
        "mtime_ns": source.stat().st_mtime_ns,
        "total_frames": args.total_frames, "segment_frames": args.segment_frames,
        "fps": args.fps, "width": args.width, "height": args.height,
        "eye": args.eye, "target": args.target,
        "camera": args.camera,
    }
    recipe_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:10]
    parts_dir = output.with_name(output.stem + "_parts_" + recipe_hash)
    parts_dir.mkdir(exist_ok=True)
    expected_parts: list[Path] = []
    script = Path(__file__).with_name("export_reality_mp4_lowram.py")

    for start in range(0, args.total_frames, args.segment_frames):
        end = min(start + args.segment_frames, args.total_frames)
        part = parts_dir / f"part_{start:04d}_{end:04d}.mp4"
        expected_parts.append(part)
        if part.is_file():
            try:
                info = video_info(ffprobe, part)
                if info[0] == end - start and info[1] == f"{args.fps}/1":
                    print(f"Reutilizando trecho validado {start}–{end - 1}", flush=True)
                    continue
            except (OSError, ValueError, KeyError, IndexError,
                    subprocess.CalledProcessError):
                pass

        wait_for_ram(args.ready_free_gb, args.ready_timeout_s)
        print(f"Renderizando quadros {start}–{end - 1} | "
              f"RAM livre={psutil.virtual_memory().available / 2**30:.2f} GiB",
              flush=True)
        command = [
            sys.executable, str(script), "--source", str(source),
            "--output", str(part), "--rerun", str(args.rerun),
            "--ffmpeg", ffmpeg, "--fps", str(args.fps),
            "--width", str(args.width), "--height", str(args.height),
            "--eye", *(str(v) for v in args.eye),
            "--target", *(str(v) for v in args.target),
            "--start-frame", str(start), "--max-frames", str(end),
            "--segment-frames", str(args.segment_frames + 1),
            "--min-free-gb", str(args.min_free_gb), "--overwrite",
        ]
        if args.camera:
            command.extend(("--camera", args.camera))
        run_worker(command, args.min_free_gb)
        info = video_info(ffprobe, part)
        if info[0] != end - start or info[1] != f"{args.fps}/1":
            raise RuntimeError(f"Trecho {part.name} inválido: {info}")

    infos = [video_info(ffprobe, part) for part in expected_parts]
    if sum(info[0] for info in infos) != args.total_frames:
        raise RuntimeError("Total de quadros dos trechos não confere")
    if len({info[1:] for info in infos}) != 1:
        raise RuntimeError("Codec, FPS ou dimensões divergentes entre trechos")

    concat_list = parts_dir / "concat.txt"
    concat_list.write_text("".join(f"file '{part.name}'\n" for part in expected_parts),
                           encoding="utf-8")
    temporary = output.with_name(output.stem + ".concat.part.mp4")
    if temporary.exists():
        temporary.unlink()
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "concat", "-safe", "0", "-i", str(concat_list),
         "-c", "copy", "-movflags", "+faststart", str(temporary)],
        check=True,
    )
    final_info = video_info(ffprobe, temporary)
    if final_info[0] != args.total_frames or final_info[1] != f"{args.fps}/1":
        raise RuntimeError(f"MP4 final inválido: {final_info}")
    temporary.replace(output)
    print(f"MP4 completo: {output} | {final_info[0]} quadros | "
          f"{final_info[0] / args.fps:.2f}s | "
          f"partes para retomada em {parts_dir}", flush=True)


def main() -> None:
    local = Path(os.environ.get("LOCALAPPDATA", ".")) / "BevTesla"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=local / "av2_full_gta/reality.rrd")
    parser.add_argument("--output", type=Path,
                        default=local / "av2_full_gta/reality_gta_wide.mp4")
    parser.add_argument("--rerun", type=Path,
                        default=local / "viewer-venv311/Lib/site-packages/rerun_cli/rerun.exe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--total-frames", type=int, default=319)
    parser.add_argument("--segment-frames", type=int, default=24)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--eye", nargs=3, type=float, default=(0.0, -13.0, 6.0))
    parser.add_argument("--target", nargs=3, type=float, default=(0.0, 8.0, 0.0))
    parser.add_argument("--camera", default=None,
                        help="Exporta somente uma câmera, sem histórico ou caixas 360°")
    parser.add_argument("--min-free-gb", type=float, default=2.0)
    parser.add_argument("--ready-free-gb", type=float, default=4.0)
    parser.add_argument("--ready-timeout-s", type=float, default=180.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.eye = tuple(args.eye)
    args.target = tuple(args.target)
    export(args)


if __name__ == "__main__":
    main()
