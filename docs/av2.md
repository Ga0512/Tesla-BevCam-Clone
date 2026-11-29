# Argoverse 2 replay and comparison demo

The AV2 path is a dataset-assisted experiment. It uses seven color ring cameras plus one monochrome stereo camera, with camera calibration and ego poses from the [AV2 Sensor dataset](https://argoverse.github.io/user-guide/datasets/sensor.html). Splats come from DA2 depth, not AV2 LiDAR. Object boxes and IDs in the temporal replay use AV2 annotations.

## Small AV2 sample

Download five synchronized instants (eight images per instant), then run a short Rerun reconstruction:

```bash
python download_av2_eight.py --seconds 2 --fps 2
python multicam_av2.py --max-frames 5
```

The download creates `datasets/av2_eight/manifest.json` and calibration files. The reconstruction writes `pointclouds/av2_eight/reality.rrd` and prints a local Rerun URL. This is a sampled dataset replay, not a measurement of live eight-camera throughput.

## Full sequence and temporal replay

The selected AV2 log has 319 instants at 20 FPS, about 15.95 seconds. Its images and RRD recordings need substantial disk space. Run the following in Linux/WSL with a CUDA-enabled environment for the tested fast path:

```bash
python download_av2_eight.py --all-frames --output datasets/av2_eight_full
python multicam_reality.py --input datasets/av2_eight_full --geometry-device cuda --stabilize-road --output-dir pointclouds/av2_full_fast
python temporal_av2.py --input datasets/av2_eight_full --source-rrd pointclouds/av2_full_fast/reality.rrd --max-frames 10
```

Remove `--max-frames 10` from the last command to process the complete temporal replay. It writes `pointclouds/av2_temporal/reality.rrd`. The temporal stage reads an existing RRD; it does not rerun DA2. Its short history can bring back previously observed static surfaces and briefly retain tracked objects. It cannot recover geometry no camera has observed.

`temporal_av2.py` enables `--visual-road` and `--visual-cleanup` by default. These adjust only the splats sent to Rerun; they do not change the original depth, PLY, or geometry stored as history. Use `--no-visual-road` and `--no-visual-cleanup` to compare the rendering. The AV2 sequence supplies exact ego poses and annotations, so this replay does not validate the live mode's odometry or tracking.

## Make the English comparison video

[make_paper_demo_transition.py](../make_paper_demo_transition.py) edits **two already-rendered, frame-aligned MP4s**. The first shows the front camera's splats; the second shows all eight camera views from the same virtual camera. Both inputs must have matching dimensions, frame count, and 20 FPS. Install FFmpeg and make `ffmpeg` and `ffprobe` available on `PATH`, or pass `--ffmpeg` explicitly.

```bash
python make_paper_demo_transition.py --front path/to/front_view.mp4 --surround path/to/eight_camera_view.mp4 --output pointclouds/demo_transition.mp4
```

The edit keeps native video resolution and wipes from front to surround using frames at the same timestamp. The front-only MP4 in the project demo isolated rendered front splats from a multi-camera-processed RRD; it is a **visualization comparison**, not an independent monocular benchmark. The MP4's 20 FPS is playback speed, not reconstruction speed.

The Windows-only [segmented Rerun exporter](../export_reality_mp4_segments.py) can create matching views from a prepared AV2 RRD. It requires the Rerun viewer executable and FFmpeg; use `--source`, `--output`, `--rerun`, and `--ffmpeg` to point it at your installation. Run it once for the eight-camera view and once with `--camera ring_front_center` for the isolated front view. See `--help` for frame count, resolution, and viewpoint controls.
