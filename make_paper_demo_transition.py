"""Monta uma demo AV2 com transição sincronizada de uma para oito câmeras.

Usa os MP4s existentes em resolução nativa e processa os quadros em fluxo.
O FPS do arquivo final é apenas a taxa de reprodução.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageDraw, ImageFont
import psutil


TRANSITION_START = 5.0
TRANSITION_SECONDS = 0.9
FONT_PAIRS = (
    (Path("C:/Windows/Fonts/segoeui.ttf"),
     Path("C:/Windows/Fonts/seguisb.ttf")),
    (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
     Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
    (Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
     Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")),
)


def probe(ffprobe: Path, path: Path) -> dict:
    result = subprocess.run(
        [str(ffprobe), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)["streams"][0]


def banner(width: int, label: str, destination: Path) -> None:
    """Desenha uma faixa discreta sobre o céu, sem reduzir a imagem 3D."""
    image = Image.new("RGBA", (width, 58), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 57), fill=(11, 16, 20, 157))
    draw.line((0, 57, width, 57), fill=(255, 255, 255, 72), width=1)
    fonts = next(((regular, bold) for regular, bold in FONT_PAIRS
                  if regular.is_file() and bold.is_file()), None)
    if fonts is None:
        raise FileNotFoundError("Fonte Arial, Segoe UI ou DejaVu Sans não encontrada")
    regular = ImageFont.truetype(str(fonts[0]), 19)
    semibold = ImageFont.truetype(str(fonts[1]), 20)
    draw.text((26, 15), "BEVTESLA", font=semibold, fill=(247, 247, 247, 255))
    draw.line((151, 16, 151, 42), fill=(205, 209, 211, 130), width=1)
    draw.text((169, 16), "AV2 REPLAY", font=regular, fill=(215, 219, 221, 255))
    bounds = draw.textbbox((0, 0), label, font=semibold)
    draw.text((width - 27 - (bounds[2] - bounds[0]), 15), label,
              font=semibold, fill=(247, 247, 247, 255))
    image.save(destination)


def render(front: Path, surround: Path, output: Path, ffmpeg: Path) -> None:
    ffprobe = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
    for path in (front, surround, ffmpeg, ffprobe):
        if not path.is_file():
            raise FileNotFoundError(path)
    first, second = probe(ffprobe, front), probe(ffprobe, surround)
    keys = ("width", "height", "r_frame_rate", "nb_frames")
    if any(first[key] != second[key] for key in keys):
        raise ValueError(f"Os vídeos precisam estar sincronizados: {first} / {second}")
    fps_num, fps_den = map(int, first["r_frame_rate"].split("/"))
    fps = fps_num / fps_den
    frames = int(first["nb_frames"])
    if fps != 20 or frames <= (TRANSITION_START + TRANSITION_SECONDS) * fps:
        raise ValueError(f"Fonte inesperada: {frames} quadros a {fps:g} fps")
    if psutil.virtual_memory().available < 2 * 1024**3:
        raise MemoryError("Menos de 2 GiB de RAM livre antes da edição")

    output.parent.mkdir(parents=True, exist_ok=True)
    start_frame = round(TRANSITION_START * fps)
    label_change = TRANSITION_START + TRANSITION_SECONDS / 2
    with tempfile.TemporaryDirectory(prefix="bevt_demo_", dir=output.parent) as tmp:
        temp_dir = Path(tmp)
        front_label = temp_dir / "front.png"
        surround_label = temp_dir / "surround.png"
        banner(int(first["width"]), "FRONT  /  1 CAMERA", front_label)
        banner(int(first["width"]), "SURROUND  /  8 CAMERAS", surround_label)

        # A segunda entrada começa no mesmo instante do vídeo frontal. Assim,
        # o wipe revela outra observação do mesmo quadro, sem salto temporal.
        graph = (
            f"[0:v]trim=end_frame={frames},setpts=PTS-STARTPTS,"
            "setsar=1,format=yuv420p[front];"
            f"[1:v]trim=start_frame={start_frame}:end_frame={frames},"
            "setpts=PTS-STARTPTS,setsar=1,format=yuv420p[eight];"
            f"[front][eight]xfade=transition=wipeleft:"
            f"duration={TRANSITION_SECONDS}:offset={TRANSITION_START}[scene];"
            f"[scene][2:v]overlay=0:0:enable='lt(t,{label_change})'[labeled];"
            f"[labeled][3:v]overlay=0:0:enable='gte(t,{label_change})',"
            f"fade=t=out:st={(frames / fps) - 0.3}:d=0.3,"
            "format=yuv420p[out]"
        )
        temporary = output.with_name(output.stem + ".part.mp4")
        command = [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-stats", "-y",
            "-filter_complex_threads", "2", "-threads", "4",
            "-i", str(front), "-i", str(surround),
            "-loop", "1", "-framerate", str(fps), "-i", str(front_label),
            "-loop", "1", "-framerate", str(fps), "-i", str(surround_label),
            "-filter_complex", graph, "-map", "[out]", "-an", "-r", str(fps),
            "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "17", "-x264-params", "threads=4", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(temporary),
        ]
        process = subprocess.Popen(command)
        minimum_free = float("inf")
        while process.poll() is None:
            free = psutil.virtual_memory().available / 2**30
            minimum_free = min(minimum_free, free)
            if free < 1.5:
                process.terminate()
                process.wait(timeout=10)
                raise MemoryError(f"Edição interrompida: {free:.2f} GiB livres")
            time.sleep(0.25)
        if process.returncode:
            raise RuntimeError(f"FFmpeg encerrou com código {process.returncode}")

        result = probe(ffprobe, temporary)
        if int(result["nb_frames"]) != frames:
            raise RuntimeError(f"Contagem de quadros incorreta: {result}")
        temporary.replace(output)
        print(f"MP4: {output} | {frames} quadros | {frames / fps:.2f} s "
              f"| RAM livre mínima {minimum_free:.2f} GiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True,
                        help="MP4 com a vista frontal isolada")
    parser.add_argument("--surround", type=Path, required=True,
                        help="MP4 de oito câmeras, alinhado ao frontal")
    parser.add_argument("--output", type=Path,
                        default=Path("pointclouds/demo_transition.mp4"))
    parser.add_argument("--ffmpeg", type=Path,
                        default=Path(shutil.which("ffmpeg") or "ffmpeg"))
    args = parser.parse_args()
    render(args.front, args.surround, args.output, args.ffmpeg)


if __name__ == "__main__":
    main()
