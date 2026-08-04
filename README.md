# Real-Time Traffic Perception System

An undergraduate capstone project for detecting and tracking road vehicles in dashcam video, estimating their speed and monocular distance, and visualizing rear-end collision risk in real time.

The system combines a YOLO-based detector with DeepSORT multi-object tracking. It was developed and evaluated on highway-freight dashcam footage collected in Guizhou, China.

## System pipeline

1. Detect road users in each dashcam frame.
2. Associate detections across frames with DeepSORT.
3. Estimate vehicle speed from tracked pixel displacement.
4. Estimate following distance with a calibrated pinhole-camera model.
5. Estimate time to collision and render color-coded warnings.

The warning visualization uses green for normal following conditions, yellow for low risk, and red for high risk.

## Research design

The accompanying thesis investigated the following improvements for traffic-specific edge inference:

- a SlimNeck feature-fusion network built around GSConv;
- parameter-free SimAM attention;
- Wise-IoU localization loss; and
- CIoU-based association for DeepSORT when bounding boxes do not overlap.

The cleaned source in this repository preserves the perception pipeline, model definitions, and calculation methods available in the original project archive. Partner-provided videos, annotations, dataset splits, raw training logs, and production weights are intentionally excluded because of confidentiality, privacy, and data-governance constraints.

## Reported results

The thesis reported the following detector comparison under the same experimental conditions:

| Model | Precision | Recall | mAP | FPS | Parameters (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5 | 92.5% | 91.2% | 96.3% | 34.1 | 21.9 |
| YOLOv7 | 93.2% | 92.4% | 95.2% | 45.8 | 37.4 |
| YOLOv8 | 95.4% | 95.2% | 95.8% | 46.2 | 32.6 |
| Improved YOLOv8 | 96.9% | 96.3% | 97.5% | 48.2 | 17.2 |

For tracking, the reported optimized YOLOv8 and optimized DeepSORT combination reached 93.64% MOTA and 94.68% MOTP.

These selected aggregate values are reported from the completed capstone experiments. The restricted partner dataset and production checkpoints are not part of the public release.

![Improved YOLOv8 training and validation curves](results/assets/improved_yolov8_training_curves.png)

The displayed curves summarize model convergence on the restricted industry dataset; source recordings, annotations, and raw experiment logs are not publicly distributed.

See [`results/README.md`](results/README.md) for selected detection and tracking results and the public reproducibility scope.

## Core calculations

Monocular following distance is estimated with the pinhole-camera relationship:

```text
distance = (reference_object_size * focal_length) / detected_pixel_size
```

Tracked displacement is converted into an approximate vehicle speed using the detected object's reference width, its bounding-box width, the frame rate, and the number of frames between samples:

```text
speed_kmh = pixel_displacement * reference_width / box_width
            * frames_per_second / sampled_frame_interval * 3.6
```

Collision risk is then estimated from the remaining following distance and relative speed:

```text
time_to_collision = following_distance / relative_speed
```

The prototype compares time to collision with a configurable three-second braking-time threshold to assign normal, low-risk, and high-risk warning states.

## Repository structure

```text
.
├── detect.py                 # End-to-end video inference pipeline
├── train.py                  # Detector training entry point
├── models/                   # YOLO model definitions and configurations
├── deep_sort/                # Multi-object tracking implementation
├── utils/                    # Detection, distance, warning, and training utilities
├── counter/                  # Optional line-crossing counters
├── data/                     # Dataset configuration templates
├── tools/                    # Checkpoint history and benchmark utilities
├── results/                  # Reported tables and reproducibility notes
├── weights/                  # Place detector weights here
└── checkpoints/              # Place the DeepSORT ReID checkpoint here
```

## Setup

Python 3.8 or later is recommended. Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDA is optional. The detector and tracker automatically use a GPU when one is available.

## Model files

Production model files are not publicly distributed. Authorized users can place compatible local files at:

```text
weights/best.pt
checkpoints/ckpt.t7
```

Use detector weights compatible with the legacy YOLO model loader in this repository. The DeepSORT checkpoint must be compatible with the feature extractor in `deep_sort/deep_sort/deep/feature_extractor.py`.

## Run inference

Process a video and save the annotated result under `runs/detect/`:

```bash
python detect.py \
  --weights weights/best.pt \
  --source path/to/dashcam.mp4 \
  --config_deepsort deep_sort/configs/deep_sort.yaml \
  --device 0
```

Use `--device cpu` on a machine without CUDA. Add `--view-img` to display frames while processing.

The pipeline writes optional tracking and speed logs to `track.txt` and `speed.txt`. Generated outputs are excluded by `.gitignore`.

## Train a detector

Prepare a YOLO-format dataset, update a configuration under `data/`, and run:

```bash
python train.py \
  --data data/your_dataset.yaml \
  --cfg models/yolov8s.yaml \
  --weights '' \
  --img-size 640 \
  --epochs 100
```

Dataset paths and hyperparameters should be adapted to the target camera and road environment.

## Calibration and limitations

Monocular distance estimates depend on the focal-length and reference-height constants in `utils/distance.py`. Recalibrate them for each camera installation.

Speed estimation uses a linear mapping from image displacement to physical motion. Perspective, camera pitch, road slope, occlusion, and unusual vehicle dimensions can introduce substantial error. The collision warning is a research prototype and must not be treated as a certified driver-assistance system.

## License

This project is distributed under the GPL-3.0 license. See `LICENSE` for details.

## Acknowledgments

This capstone was completed at South China University of Technology under the supervision of Professor Pengpeng Xu. It builds on open-source YOLO and DeepSORT implementations; their original license notices are retained where applicable.
