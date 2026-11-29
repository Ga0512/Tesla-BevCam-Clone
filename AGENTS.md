# BevTesla agent guide

## Current scope

`live_reality.py` is the main path: it accepts one to eight named MP4, USB, or RTSP sources with camera intrinsics and extrinsics in JSON. It runs Depth Anything V2 Metric Outdoor Small, renders Gaussian splats in Rerun, and shows YOLOv8 nano detections with per-camera Kalman IDs. `main.py` is the earlier single-dashcam path. `multicam_reality.py` and `temporal_av2.py` are dataset-assisted Argoverse 2 experiments.

The repository does not include the input videos, dataset, model weights, or generated RRDs. `configs/front.example.json` contains placeholder calibration and expects `videos/front.mp4`. Read [README.md](README.md), [docs/cameras.md](docs/cameras.md), and [docs/av2.md](docs/av2.md) before changing startup instructions.

## Useful commands

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python live_reality.py --config configs/front.example.json --check-inputs
python live_reality.py --config configs/front.example.json --max-frames 10
python -m unittest discover -s tests -v
```

`--check-inputs` opens the configured sources and reads one bundle before loading DA2 or YOLO. File sources are read to their end without dropping frames. Live sources retain the newest frame, with a 100 ms skew limit by default. USB/RTSP configs may request width, height, and FPS with `capture`; drivers can ignore those requests. Live timestamps are host arrival times, not hardware exposure times. Do not imply that camera names provide calibration.

`main.py` starts the Rerun web viewer, streams frames during processing, and writes `pointclouds/reality.rrd` and `pointclouds/viewer.rbl` by default. Its old dashcam input is not included in a clone. `--rrd FILE` records without opening that viewer. The `--scene-map rolling` path is experimental and was visually less sharp than the default short fusion.

## Code map

- `stream_sources.py`: JSON validation, file/live capture, sync, and reconnect behavior.
- `stream_detections.py`: batched YOLO and per-camera Kalman tracking; approximate 3D boxes.
- `live_reality.py`: current 1–8-camera loop, Rerun viewer, splats, and detections.
- `main.py`: earlier front-dashcam loop and DA2 estimator. DA2 Metric returns meters; never apply the old DA3 conversion formula.
- `pointcloud.py`, `preprocess.py`, `fusion.py`: projection, PLY, sky/hood masking, depth stabilization, and short front-camera fusion.
- `multicam_av2.py`, `multicam_reality.py`, `cuda_splats.py`: calibrated AV2 splats and CUDA geometry.
- `temporal_av2.py`, `sparse_history.py`, `dynamic_retention.py`: AV2 replay with dataset poses, annotations, and bounded observed history.
- `visual_road.py`, `visual_cleanup.py`: display-only AV2 splat adjustments.
- `make_av2_stream_config.py`: maps named AV2 videos to the dataset calibration.
- `export_reality_mp4_segments.py`, `make_paper_demo_transition.py`: optional video export and an English front-to-surround edit. MP4 FPS is playback rate, not reconstruction throughput.
- `models/ego_graphite_sedan.glb`: CC0 ego model required by the default live and AV2 views; see `models/README.md`.
- `tests/`: geometry, capture, tracking, fusion, visual filters, and Rerun API checks.

## Geometry and limits

The vehicle frame uses X right, Y forward, Z up, in meters. Each live camera uses its configured fixed transform in that frame. The current live mode does not have AV2's ego odometry or aligned temporal map. The AV2 replay uses exact dataset ego poses and annotation IDs; do not present those boxes as live detections or the replay as live throughput. DA2 depth is an estimate, not measured LiDAR. Larger PLY files and splats do not create new metric detail, and never-observed surfaces have no verified geometry.

`temporal_av2.py` uses a short static history and brief retention for tracked objects. `--trusted-depth-m 35` bounds the history; AV2 splats are cut at 60 m. Its default `--visual-road` moves selected displayed road splats by at most 35 cm, and `--visual-cleanup` removes isolated high displayed splats. Both modify copies sent to Rerun, leaving source depth and history inputs intact. Visual cleanup cannot remove every dense artifact or complete unseen surfaces.

The RTX 3060 Laptop did not demonstrate 20 FPS for eight live cameras. A cached-depth post-processing measurement was about 1.29 camera sets/s; DA2 adds work. Treat the output as experimental visualization, not validated vehicle-control geometry.

## Maintenance

The tested Rerun SDK is 0.44; check the installed version before changing calls such as `rr.Clear(recursive=False)`. Use the project virtual environment. Write new code comments in English. Preserve existing user videos and unrelated local changes. Do not commit generated MP4, RRD, PLY, datasets, or model weights.
