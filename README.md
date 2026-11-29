# BevTesla

BevTesla turns one to eight calibrated video streams into an interactive 3D view in Rerun. It estimates depth with Depth Anything V2 Metric Outdoor Small, projects the observations into the vehicle frame, renders oriented Gaussian splats, and shows YOLOv8 nano detections with per-camera Kalman IDs.

The main entry point is `live_reality.py`. It accepts MP4 files, USB cameras, or RTSP streams. The Argoverse 2 (AV2) replay is a separate, dataset-assisted experiment.

## Requirements

- Python 3.11 or 3.12. The project has been run in WSL/Linux; the live script also resolves the Rerun executable in a Windows virtual environment.
- An NVIDIA GPU with a CUDA-enabled PyTorch installation for the default live command. CPU is supported with `--geometry-device cpu` and FP32 depth, but will be slower. Use the [PyTorch install selector](https://pytorch.org/get-started/locally/) for your system.
- Your own video and camera calibration. Videos, model weights, RRD recordings, and AV2 data are not included in the repository. DA2 and YOLO weights download on first use.

FFmpeg is only needed for MP4 export and the comparison demo.

## Install

Clone the repository (or download its ZIP), then run one of these from the repository root:

```bash
git clone https://github.com/Ga0512/Tesla-BevCam-Clone.git
cd Tesla-BevCam-Clone
```

**Linux or WSL**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If you expect CUDA, check it before running the pipeline:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Start with an MP4

1. Put an MP4 at `videos/front.mp4` (create `videos/` if needed).
2. Open [configs/front.example.json](configs/front.example.json). Its **1280 × 720 lens values and 1.6 m camera pose are placeholders**. Replace them with your camera's intrinsic and extrinsic calibration for meaningful geometry.
3. Confirm the video opens and see its actual image size before loading any model:

```bash
python live_reality.py --config configs/front.example.json --check-inputs
```

4. Run a ten-frame preview:

```bash
python live_reality.py --config configs/front.example.json --max-frames 10 --rrd pointclouds/first/reality.rrd
```

The program prints the local Rerun URL after loading the models. Open it to orbit the 3D view and inspect the camera image. It writes the recording to `pointclouds/first/reality.rrd` and the viewer layout to `pointclouds/live/viewer.rbl`. Omit `--max-frames 10` to process a file to its end. Omit `--rrd` if you only want the live viewer.

On a machine without CUDA, add `--geometry-device cpu`; DA2 will also select CPU there. On a CUDA machine, this flag moves geometry and YOLO to CPU while DA2 still selects CUDA. To skip YOLO while checking the camera setup, add `--no-detections`.

## Connect cameras on a vehicle

Use [configs/front_usb.example.json](configs/front_usb.example.json) for a first USB camera (`"source": 0`). Replace the source with another USB index or an RTSP URL, set the measured calibration, then add up to seven more named cameras. Save the result as `configs/car.local.json`.

```bash
python live_reality.py --config configs/car.local.json --check-inputs
python live_reality.py --config configs/car.local.json --rrd pointclouds/car_drive/reality.rrd
```

`--check-inputs` opens every device, reads a synchronized set, and reports the delivered dimensions and initial skew. The full command processes arriving frames and prints its measured FPS and capture delay; stop with `Ctrl+C`. USB/RTSP cameras need real intrinsics, extrinsics, and suitable upstream synchronization. Host arrival times are not exposure timestamps. See [the vehicle camera guide](docs/cameras.md) for capture mode requests, calibration, and RTSP setup.

## Add cameras or live sources

Copy the camera object in the JSON for each source, up to eight. Each one needs a unique `name`, a `source`, intrinsics (`fx_px`, `fy_px`, `cx_px`, `cy_px`, `width_px`, `height_px`), and its fixed pose in the vehicle (`rotation_world_from_camera_xyzw`, `translation_world_from_camera_m`). Coordinates are **X right, Y forward, Z up**, in meters. A camera name does not determine its pose.

| `source` value | Input |
| --- | --- |
| `"../videos/front.mp4"` | File path relative to the JSON file |
| `0` | USB camera index |
| `"rtsp://..."` | Network camera stream |

File sources are read frame by frame, with no frame skipping. They must start together and have compatible frame rates; the loader does not correct capture offsets. Live sources keep only the latest frame and accept up to 100 ms of skew by default. Files and live devices cannot be mixed in one run. See [camera setup](docs/cameras.md) for the full JSON contract.

## Choose a mode

| Command | Use |
| --- | --- |
| `python live_reality.py --config configs/front.example.json` | Current one-to-eight-camera MP4/USB/RTSP pipeline |
| `python main.py --video videos/front.mp4 --max-frames 10` | Earlier front-dashcam pipeline with PLY snapshots and short temporal fusion |
| `python multicam_reality.py --input datasets/av2_eight_full` | AV2 eight-camera reconstruction with dataset calibration and poses |
| `python temporal_av2.py` | AV2 replay from an existing RRD, with short static and dynamic history |

The AV2 modes need downloaded dataset files and can be storage-intensive. See [AV2 replay and video demo](docs/av2.md) for the commands and the distinction between live output and dataset-assisted replay.

## What the output means

- DA2 depth is an estimate in meters, not a LiDAR measurement. More PLY vertices or larger splats do not add depth detail.
- The live mode uses the configured fixed camera poses. Its 3D boxes are estimated from YOLO and depth, with IDs tracked per camera. It does not have the AV2 replay's ego poses or temporal scene history.
- Previously observed surfaces can be reused in the AV2 replay. Geometry behind an object that no camera has seen remains unknown.
- MP4 frame rate is playback rate. It does not measure reconstruction throughput. Check the per-frame timing printed by `live_reality.py` for your hardware.
- The geometry is experimental and has not been validated for vehicle control.

## Tests and code map

```bash
python -m unittest discover -s tests -v
```

`stream_sources.py` handles capture and synchronization; `stream_detections.py` handles YOLO and per-camera tracking; `multicam_av2.py` and `cuda_splats.py` build splats; `temporal_av2.py`, `sparse_history.py`, and `dynamic_retention.py` are AV2 replay components.
