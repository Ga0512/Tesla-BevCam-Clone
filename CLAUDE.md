# BevTesla contributor notes

The current architecture and project constraints are in [AGENTS.md](AGENTS.md). The public setup paths are in [README.md](README.md), [docs/cameras.md](docs/cameras.md), and [docs/av2.md](docs/av2.md). These files supersede the older DA3/telemetry description previously kept here.

The primary entry point is `live_reality.py` for one to eight named MP4, USB, or RTSP sources with explicit camera calibration. `main.py` is the earlier front-dashcam pipeline. `multicam_reality.py` and `temporal_av2.py` are AV2 experiments that use dataset calibration, ego poses, and annotations.

```bash
python live_reality.py --config configs/front.example.json --check-inputs
python live_reality.py --config configs/front.example.json --max-frames 10
python -m unittest discover -s tests -v
```

Provide `videos/front.mp4` and replace the placeholder calibration before the first command. Use the repository virtual environment. Write new code comments in English. Do not treat AV2 replay playback FPS as reconstruction throughput or its annotation boxes as live detections.
