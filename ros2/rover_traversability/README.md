# rover_traversability

Live traversability map from the ZED 2i, to watch while driving. It runs the fine-tuned WayFASTER model in the
rover container and publishes a top-down cost map in front of the rover. It is not used by Nav2.

- **Inputs** (under the `rover` namespace): `zed2i/rgb/image_rect_color`, `zed2i/depth/depth_registered`,
  `zed2i/rgb/camera_info`, `odom` (EKF, `odom -> base_footprint`), `/tf` and `/tf_static`.
- **Outputs**:
  - `/rover/traversability/costmap` (`nav_msgs/OccupancyGrid`): in `base_footprint` at the newest image time;
    0 = smooth, 100 = rough, -1 = not seen by the camera (outside its view or beyond 0.3–8 m; occlusion is not
    considered; `mark_unobserved: false` turns this off). It covers x −2..8 m and y −5..5 m, 100×100 cells.
  - `/rover/traversability/costmap_nu`: only for a (μ, ν) model, where `costmap` is 1 − μ (linear) and this is
    1 − ν (angular). Not published for the vibration model.
  - `/rover/traversability/image`: the camera next to the cost map(s), forward up and left on the left.
    Green = smooth, red = rough, grey = not seen by the camera, white circle = rover.
  - `/rover/traversability/image/compressed`: the same as JPEG, for the laptop over Wi-Fi.
  - `/rover/traversability/status` (`std_msgs/String`): the speed used and the latency, or why there is no map.
  - All five names are parameters (`costmap_topic`, `costmap_nu_topic`, `image_topic`, `compressed_image_topic`,
    `status_topic`); relative names resolve under `/rover`.
- **Model**: detected from the checkpoint. The vibration model (`cost_head`) gives one cost per cell at a speed
  and turn rate. The older (μ, ν) model is shown as 1 − μ and 1 − ν.
- **Speed for the vibration model**: the current |linear speed| from odometry, clamped to 0.3–1.0 m/s (the
  recorded speeds). While stopped (below 0.2 m/s) it keeps the last driving speed; until the rover
  has driven for the first time that is `min_speed`.
  - Turn rate: 0 (driving straight) unless `turn_rate_source: odom`.
- **Parameters**: [`config/traversability.yaml`](config/traversability.yaml); each line is commented.

## Inputs as in training

The node rebuilds the inputs the way training built them. It reuses the repository's own code where possible.

| Step | Live | Training reference |
|---|---|---|
| RGB/depth pairing | identical header stamps (`sync_tolerance_ms: 0`) | `preprocess_wayfaster.py convert` default |
| RGB | RGB order, `INTER_AREA` resize to 320×180, intrinsics scaled | `train/dataloader.py` |
| Depth | metres to uint16 mm, then voxelized at full resolution with the original intrinsics | `base.save_depth_png`, `make_npz.voxelize_mm` (tested equal) |
| Camera pose per frame | `/rover/odom` interpolated at image time, relative to the newest frame | `make_npz.get_extrinsics_original` (imported, not copied) |
| Camera to base | TF `base_footprint <- optical frame` at image time, including the IMU tilt edge | `convert` with `--tf-policy prefer-static`. **Not the same for the calibrated model**: it was trained with a fixed camera pose from `config/camera_calibration/<session>.json` (`--cam2base-json`), which the node does not read yet, so its maps can be shifted by the difference between that pose and the rover's TF |
| Window | 6 consecutive frames; a gap > `max_frame_gap` (0.5 s as in training) restarts it. On the Jetson `max_frame_gap:=1.0` avoids restarts after late frames, at the price of a slightly different time spacing than in training | `TIME_LENGTH`, `ValidationLimits.max_frame_gap` |

Every RGB-D pair enters the window. The model runs on the newest window whenever it is free, so slow inference
skips windows, never frames. Poses and TF are interpolated, never extrapolated: the node waits until odometry
and TF reach the newest image. The model code (`wayfaster/`) and the pose code (`preprocessing/src`) are imported
from the deployed copy of this repository (`repo_root`). If you change them, deploy again.

## Setup on the rover (once per container)

1. **PyTorch** (verified on the rover: L4T R36.5.2, CUDA 12.6.0, Python 3.10, NumPy 2.2.6). The default
   `pip install torch` and PyPI's `torch` for aarch64 are CPU-only builds; with PyPI as an extra index pip even
   prefers them over the Jetson wheel of the same version. Install from the Jetson index only, without
   dependencies (a plain install pulls dependencies from PyPI and may upgrade setuptools), as root in the container:
   ```bash
   pip3 install --no-cache-dir --force-reinstall --no-deps --index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple \
       torch==2.9.1 torchvision==0.24.1
   pip3 install --no-cache-dir 'sympy>=1.13.3' networkx jinja2 filelock fsspec typing-extensions
   pip3 install --no-cache-dir --no-deps nvidia-cudss-cu12==0.7.1.6      # libcudss.so.0, which torch 2.9+ needs
   echo /usr/local/lib/python3.10/dist-packages/nvidia/cu12/lib > /etc/ld.so.conf.d/cudss.conf && ldconfig
   ```
   Why these versions: `cu126` matches the container's CUDA 12.6; torch 2.8.0 imports but was built for NumPy 1
   (`from_numpy` fails with the image's NumPy 2); cuDSS 1.0 has the wrong file name (`.so.1`). The container's
   cuSOLVER is older than torch 2.9 expects, so the GPU `torch.inverse` fails; the node notices at start-up and
   inverts the few 3x3 rotations on the CPU (one warning, no effect on the maps).
   **OpenCV:** the image's apt `cv2` (4.5.4) was built for NumPy 1 and crashes with its NumPy 2, and the node
   imports it: `pip3 install --no-cache-dir --no-deps opencv-python-headless==4.12.0.88`.
   Check: `python3 -c "import torch, cv2; print(torch.__version__, torch.cuda.is_available(), cv2.__version__)"`
   prints `True`; `deploy_traversability.sh check` shows the GPU name.
2. **Check setuptools.** Run `python3 -c "import setuptools; print(setuptools.__version__)"`. PyTorch depends on
   setuptools, and pip may install a newer one into `/usr/local`. With Ubuntu's old `packaging` that breaks
   **every** colcon build in the container, the rover's own workspace included
   (`canonicalize_version() got an unexpected keyword argument`). If it is not 59.6.0, run
   `pip3 uninstall -y setuptools`, which brings back Ubuntu's 59.6. PyTorch still works when installed with `--no-deps` as above.
3. Both are lost when the container is re-created. To make them permanent, they would have to go into
   indomitus-rover-core's Dockerfile (ask the rover team).

## Deploy and run (from the laptop, repository root)

```bash
scripts/deploy_traversability.sh deploy --checkpoint path/to/model.ckpt   # copy code + weights, build
scripts/deploy_traversability.sh check                                     # PyTorch/CUDA, checkpoint, topics
scripts/deploy_traversability.sh run                                       # until Ctrl+C
scripts/deploy_traversability.sh run checkpoint:=checkpoints/other.ckpt     # launch arguments are passed on
scripts/deploy_traversability.sh run precision:=fp16                         # mixed precision on the GPU: faster, same checkpoint
scripts/deploy_traversability.sh run precision:=fp16 max_frame_gap:=1.0 pixel_step:=2   # fastest measured on the Jetson, see below
```

Before `run`, the rover needs `rover.launch.py` (odometry, TF) and the ZED in **record** mode, the mode the
training data was recorded in: `ros2 launch rover_bringup cameras.launch.py zed2i_mode:=record`.
The script uses the same connection options as `record_bag.sh` (`--eth`, `--no-wifi`, `--ip`, `--local`, ...).
`deploy` copies into the container (`/opt/traversability`) and builds an overlay workspace there; nothing in
indomitus-rover-core changes. Deploy again after the container is re-created.

Inside the container directly:
`source /opt/traversability/install/setup.bash && ros2 launch rover_traversability traversability.launch.py`

## Watching

The laptop must use the rover's `ROS_DOMAIN_ID` (90).

- **Image**: `ros2 run rqt_image_view rqt_image_view /rover/traversability/image/compressed`. Use the compressed
  topic over Wi-Fi; the raw one is about 1–1.5 MB per frame.
- **RViz**: add a Map display on `/rover/traversability/costmap`, color scheme `costmap`, fixed frame `odom`.

## Saving a video of the live picture

With the node running, from the repository root:

```bash
scripts/deploy_traversability.sh video --seconds 120   # or without --seconds: until Ctrl+C; add --out-dir DIR / --out NAME.mp4
```

It records `/rover/traversability/image/compressed` (the camera next to the cost map) in the rover container
(`scripts/record_traversability_video.py`) and copies the files to this computer, into its own folder `recordings/traversability_<date>/` (change with `--out-dir`), as `traversability_<date>.mp4` (10 fps, real time:
the picture is held until the next map arrives) and next to it `.summary.txt`, `.metrics.csv`, `.resources.csv`, `.tegrastats.txt`, `.status.txt` (every status line) and
`.model.txt` (which models ran: checkpoint files with size and hash, fp16/fp32, device, config, torch version). `--local` and `--container` work as for the other commands.

## Replaying a recorded bag

A bag has only the compressed images (`.../image_rect_color/compressed`, `.../depth_registered/compressedDepth`),
so the node reads those with `input_compressed: true` and takes its time from the bag. Launch with `replay:=true`
(it sets both), then play the bag with its clock:

```
ros2 launch rover_traversability traversability.launch.py replay:=true device:=cpu
ros2 bag play <bag directory> --clock
```

The bag must contain `/rover/odom`, `/tf`, `/tf_static`, the camera info and both image topics; the recorder stores
them. On a CPU one map takes seconds, so the maps update less often than the bag's 7 frames per second; every frame
still goes into the 6-frame window. Use `--rate 0.5` or lower if frames are dropped ("frame gap" warnings).

## Tests

ROS-free unit tests: live inputs equal the converter and training loader, the checkpoint loads, and the map
layout matches training. They need numpy, scipy, OpenCV, PyTorch and pytest:

```bash
PYTHONPATH=ros2/rover_traversability python3 -m pytest ros2/rover_traversability/test
```

## Not done

- **Measured on the Jetson Orin Nano** (ZED running, rover nearly standing, vibration model, one 40–140 s
  recording each; read `.summary.txt` of a `video` run): the model takes about 220 ms per map with fp16
  (about 320 ms with fp32) and 0.8 GB of GPU memory. With `precision:=fp16 max_frame_gap:=1.0 pixel_step:=2` the node
  made about 2.6 maps/s for a camera of 7 frames/s, each map about 0.6 s old (95th percentile 1.0 s). The default
  settings (fp32, no pixel step) gave 1–2 maps/s with freezes of several seconds, mostly waiting for TF and
  odometry while the CPU is busy. Not measured: driving faster than 0.5 m/s, how `pixel_step: 2` changes the maps.
- **No replay check yet**: comparing the live maps on a recorded bag with `scripts/infer_wayfaster.py` on the
  same frames is the end-to-end proof that the inputs match.
- No TensorRT. Not a Nav2 costmap layer.
