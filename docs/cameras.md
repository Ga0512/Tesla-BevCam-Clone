# Camera setup: MP4 files or cameras on a vehicle

`live_reality.py` uses the same configuration format for recorded files and live USB/RTSP sources. It accepts one to eight named cameras. Run the commands from the repository root.

## Recorded MP4s

1. Place your files in `videos/`. Start with `videos/front.mp4` and [configs/front.example.json](../configs/front.example.json).
2. Replace the example intrinsics and pose with values measured for your camera. Change each `source` if your filenames differ. File paths in the JSON are relative to the JSON file.
3. Check that all configured videos open and their image shapes match the calibration:

```bash
python live_reality.py --config configs/front.example.json --check-inputs
```

4. Run the reconstruction:

```bash
python live_reality.py --config configs/front.example.json --rrd pointclouds/my_drive/reality.rrd
```

With multiple files, give each camera its own JSON object. All files must start at the same moment and have compatible FPS. They are read by frame index; the pipeline does not search for time offsets. Processing can take longer than the video duration, but it does not skip file frames.

## USB or RTSP cameras on a vehicle

Start with [configs/front_usb.example.json](../configs/front_usb.example.json). The `source` is a USB index such as `0`. For a network camera, replace it with a URL such as `"rtsp://192.0.2.10/stream"`. Add up to seven more camera objects, each with its own `name`, source, intrinsics, and measured pose. Save your local configuration as `configs/car.local.json` so credentials and private addresses stay out of Git.

```bash
python live_reality.py --config configs/car.local.json --check-inputs
python live_reality.py --config configs/car.local.json --rrd pointclouds/car_drive/reality.rrd
```

The first command opens every source, reads a synchronized bundle, prints actual image dimensions and initial skew, then exits **without loading DA2 or YOLO**. It checks connectivity and basic timing; it cannot establish whether the camera calibration is correct. The second command prints the local Rerun URL. Stop it with `Ctrl+C`. Use `--max-frames 10` for a short test.

For USB/RTSP, the optional `capture` object can request a mode from OpenCV:

```json
"capture": {"width_px": 1280, "height_px": 720, "fps": 30}
```

Some drivers or RTSP devices ignore these requests. Use `--check-inputs` to see the delivered dimensions, and calibrate the mode you actually receive. The live reader keeps the newest frame instead of building a queue; its default maximum inter-camera skew is 100 ms (`--max-skew-ms`). It timestamps frames **when they arrive at the host**, not with hardware exposure timestamps. A multi-camera rig that needs accurate fusion should synchronize capture upstream and check its actual timing. The pipeline cannot mix MP4 files and live devices in one run.

## Calibration fields

| Field | Meaning |
| --- | --- |
| `name` | Unique identifier for this source, for example `front_center` or `rear_left` |
| `source` | MP4 path, USB integer, or stream URL |
| `intrinsics.fx_px`, `fy_px` | Focal lengths in pixels at the calibration resolution |
| `intrinsics.cx_px`, `cy_px` | Optical center in pixels |
| `intrinsics.width_px`, `height_px` | Image size used for those intrinsics |
| `rotation_world_from_camera_xyzw` | Quaternion rotating camera axes into vehicle axes, in XYZW order |
| `translation_world_from_camera_m` | Camera position in the vehicle frame, in meters |
| `hood_fraction` | Optional image fraction below which the vehicle hood is masked |
| `capture` | Optional requested live width, height, and FPS |

The vehicle frame is **X right, Y forward, Z up**. Camera pixel coordinates are right and down; the optical axis points forward. The included front camera rotation represents a level forward-facing camera. Its focal length, height, and hood crop are examples, not a calibration for another vehicle. Measure each camera's intrinsics and its rigid pose relative to the same vehicle origin. Names such as `rear_left` do not create the corresponding rotation automatically.

The code does not model lens distortion. Supply rectified images or video if the lens has noticeable distortion. A change in aspect ratio between the measured calibration and the incoming frame triggers a warning in `--check-inputs`; using guessed intrinsics or extrinsics can visibly misplace surfaces and boxes.

## Compute and output

The default uses CUDA for geometry and FP32 DA2 depth. `--depth-precision fp16` can lower depth inference time on a supported NVIDIA GPU. `--geometry-device cpu` moves geometry and YOLO to CPU; DA2 still uses CUDA when it is available. The log reports actual processing time, average processed FPS, and live capture age. Eight incoming 30 FPS streams do not imply 30 FPS reconstruction.

YOLOv8 nano detections and Kalman IDs are maintained **per camera**. The 3D boxes use estimated depth and approximate class dimensions. The scene is in the current vehicle frame; the live mode does not maintain a globally aligned map using ego odometry. This viewer is an experimental visualization, not a vehicle control or collision-avoidance system.
