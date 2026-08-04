# Real-Time Traffic Perception System

An industry-partnered undergraduate capstone for vehicle detection, multi-object tracking, monocular distance and speed estimation, and rear-end collision warning in dashcam video.

## Method

The public implementation follows the method described in the thesis:

1. detect traffic participants with a lightweight detector;
2. strengthen neck feature fusion with `GSConv` and `VoVGSCSP`;
3. apply parameter-free `SimAM` attention;
4. optimize bounding-box regression with Wise-IoU v3 dynamic focusing;
5. track detections with DeepSORT, using CIoU for the spatial association stage;
6. estimate distance using the calibrated pinhole-camera relationship;
7. estimate relative speed from tracked displacement and calculate time to collision.

The warning visualization uses green for normal conditions, yellow for low risk, and red for high risk. The research prototype uses a three-second time-to-collision threshold, with high risk at 1.5 seconds or less.

## What is reproducible

The repository includes the model modules, model configuration, loss implementation, training and validation entry points, tracking evaluation, geometry calculations, and automated tests. A one-epoch synthetic smoke run verifies that model construction, forward and backward passes, Wise-IoU training, validation, checkpoint writing, and curve generation work together.

The partner-provided recordings, annotations, dataset splits, production detector weights, and DeepSORT ReID checkpoint are not publicly distributed because they are governed by the industry collaboration agreement. Therefore:

- the software and experiment procedure are reproducible;
- authorized users can retrain and evaluate with the restricted artifacts;
- the exact thesis metrics cannot be independently regenerated from this public repository alone.

The archived training stack uses an anchor-based YOLO implementation. The thesis-era name “Improved YOLOv8” is retained for correspondence with the report, but this code should not be interpreted as a drop-in configuration for current Ultralytics YOLOv8 releases.

## Reported thesis results

These aggregate results are transcribed from the completed capstone experiments on the restricted industry dataset.

| Model | Precision | Recall | mAP | FPS | Parameters (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5 | 92.5% | 91.2% | 96.3% | 34.1 | 21.9 |
| YOLOv7 | 93.2% | 92.4% | 95.2% | 45.8 | 37.4 |
| YOLOv8 | 95.4% | 95.2% | 95.8% | 46.2 | 32.6 |
| Improved YOLOv8 | 96.9% | 96.3% | 97.5% | 48.2 | 17.2 |

The reported optimized detector and optimized DeepSORT pipeline reached 93.64% MOTA and 94.68% MOTP.

![Improved detector training and validation curves](results/assets/improved_yolov8_training_curves.png)

The curves show selected training results from the restricted dataset. Source data and raw experiment logs remain private. See [`results/README.md`](results/README.md) for metric definitions and reporting scope.

## Repository structure

```text
.
├── detect.py                              # Video inference and warning pipeline
├── train.py                               # Detector training
├── test.py                                # Detector validation
├── evaluate_tracking.py                   # MOT-format MOTA/MOTP evaluation
├── models/improved_yolov8s_slimneck.yaml  # Thesis architecture configuration
├── models/common.py                       # GSConv, VoVGSCSP, and SimAM
├── utils/loss.py                          # Wise-IoU and training losses
├── utils/distance.py                      # Distance, speed, TTC, and risk equations
├── deep_sort/                             # DeepSORT with CIoU association
├── data/traffic_restricted.yaml           # Private-dataset path template
├── tests/                                 # Public deterministic tests
└── results/                               # Selected reported results
```

## Installation

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDA is optional. CPU execution is supported but slower.

## Dataset layout

Prepare YOLO-format images and labels in a sibling directory outside the repository:

```text
├── real-time-traffic-perception/
└── datasets/traffic/
    ├── images/train
    ├── images/val
    ├── images/test
    └── labels/
        ├── train
        ├── val
        └── test
```

Update the paths and class names in `data/traffic_restricted.yaml` if the authorized dataset uses a different layout.

## Train and validate

```bash
python train.py \
  --data data/traffic_restricted.yaml \
  --cfg models/improved_yolov8s_slimneck.yaml \
  --hyp data/hyp.scratch.yaml \
  --weights '' \
  --img-size 640 \
  --epochs 300
```

Validate a trained checkpoint:

```bash
python test.py \
  --data data/traffic_restricted.yaml \
  --weights runs/train/exp/weights/best.pt \
  --img-size 640
```

Training writes checkpoints and `results.png` under `runs/train/`. These generated artifacts are ignored by Git.

## Run the perception pipeline

Place authorized compatible files at `weights/best.pt` and `checkpoints/ckpt.t7`, then run:

```bash
python detect.py \
  --weights weights/best.pt \
  --source path/to/dashcam.mp4 \
  --config_deepsort deep_sort/configs/deep_sort.yaml \
  --device 0
```

Use `--device cpu` without CUDA. Annotated video, tracking records, and speed records are written under `runs/detect/`.

## Evaluate tracking

Ground truth and predictions must use standard MOTChallenge text format. Store ground truth at `<data-root>/<sequence>/gt/gt.txt` and predictions at `<results-root>/<sequence>.txt`.

```bash
python evaluate_tracking.py \
  --data-root path/to/mot-dataset \
  --results-root path/to/tracker-results \
  --sequence sequence-name
```

The CSV, JSON, and text reports include raw `motmetrics` values plus `MOTA_percent` and `MOTP_overlap_percent`, matching the higher-is-better percentage convention used in the thesis.

## Verify the code

```bash
python -m pytest -q
python train.py --help
python test.py --help
python evaluate_tracking.py --help
```

## Core equations

```text
distance_m = reference_height_m * focal_length_px / bounding_box_height_px

speed_kmh = pixel_displacement * reference_width_m / bounding_box_width_px
            * frames_per_second / sampled_frame_interval
            * perspective_scale * 3.6

time_to_collision_s = distance_m / closing_speed_mps
```

Reference dimensions and focal length in `utils/distance.py` are prototype defaults. They must be calibrated for the camera, mounting geometry, road perspective, and target vehicle population.

## Limitations

Monocular estimates are sensitive to camera pitch, focal calibration, road slope, occlusion, and vehicle-size variation. Speed is an approximation derived from image motion rather than a direct sensor measurement. This project is a research prototype and is not a certified driver-assistance or safety system.

## License and acknowledgments

This project is distributed under GPL-3.0. It builds on GPL-compatible YOLO and DeepSORT research implementations; upstream notices are retained where applicable.

The capstone was completed at South China University of Technology under the supervision of Professor Pengpeng Xu.
