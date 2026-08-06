# Improved YOLOv5 Real-Time Traffic Perception System

An industry-partnered undergraduate capstone for vehicle detection, multi-object tracking, monocular distance and speed estimation, and rear-end collision warning in dashcam video.

The system connects a lightweight detector, multi-object tracking, monocular geometry, and time-to-collision logic in one dashcam perception pipeline. The detector keeps multi-scale prediction while reducing repeated computation in the feature-fusion neck.

## Dataset

The source footage was recorded by a forward-facing dashcam on a freight vehicle travelling on a highway in Guizhou, China. After screening the footage, 18,736 frames were extracted and divided 60% / 20% / 20% into training, validation, and test sets. Five classes were annotated with LabelImg: car, van, medium truck, truck, and motorcycle.

## Method

The pipeline uses the following stages:

1. detect traffic participants with a lightweight YOLOv5 detector;
2. strengthen neck feature fusion with `GSConv` and `VoVGSCSP`;
3. apply parameter-free `SimAM` attention;
4. optimize bounding-box regression with Wise-IoU v3 dynamic focusing;
5. track detections with DeepSORT, using CIoU for the spatial association stage;
6. estimate distance using the calibrated pinhole-camera relationship;
7. estimate relative speed from tracked displacement and calculate time to collision.

The warning visualization uses green for normal conditions, yellow for low risk, and red for high risk. The research prototype uses a three-second time-to-collision threshold, with high risk at 1.5 seconds or less.

## Improved YOLOv5 detector

### YOLOv5 baseline and SlimNeck

Here, “lightweight” means reducing parameter count, computation, memory use, and inference latency while preserving detection accuracy—so the model is better suited to real-time inference on in-vehicle devices, edge platforms, or commodity GPUs.

For a warning pipeline, accuracy is only useful if inference can keep pace with the incoming video. The detector therefore retains the anchor-based YOLOv5 backbone, three-scale feature pyramid, and detection head, while replacing conventional neck convolutions and CSP fusion blocks with GSConv and VoVGSCSP. GSConv combines a standard convolution branch with a low-cost depthwise branch and channel shuffling. VoVGSCSP aggregates GS bottlenecks through a cross-stage partial structure.

This design targets repeated feature-fusion cost instead of removing an entire prediction scale. The trade-off is that a smaller neck can lose fine-grained cues for distant or occluded vehicles; SimAM attention and Wise-IoU regression are used alongside SlimNeck to preserve feature selection and localization capacity.

The architecture is defined in [`models/improved_yolov5s_slimneck.yaml`](models/improved_yolov5s_slimneck.yaml), and the modules are implemented in [`models/common.py`](models/common.py).

### SimAM attention

SimAM is a parameter-free spatial-and-channel attention mechanism. For each feature activation, it derives an importance weight from the activation's deviation from the channel mean and variance:

```text
A = sigmoid((X - mean(X))^2 / (4 * (variance(X) + lambda)) + 0.5)
X_attended = X * A
```

Because SimAM introduces no trainable attention parameters, it improves feature emphasis without adding a separate learned attention network. In this model it is applied after the final backbone block and after each major neck fusion stage. The implementation uses `lambda = 1e-4`.

### Wise-IoU localization loss

Bounding-box regression uses the implemented Wise-IoU v3 variant instead of the baseline CIoU loss. It combines IoU error, center-distance attention, and a dynamic non-monotonic focusing factor:

```text
L_iou = 1 - IoU
beta = L_iou / running_mean(L_iou)
focus(beta) = beta / (delta * gamma^(beta - delta))
L_wiou = focus(beta) * exp(squared_center_distance / squared_enclosing_diagonal) * L_iou
```

The running mean represents the current regression quality. The focusing term reduces the dominance of both trivial high-quality anchors and extreme low-quality outliers, directing more learning effort toward informative medium-quality examples. The default implementation uses `gamma = 1.9`, `delta = 3.0`, and a running-mean momentum of `0.01`.

The complete detector objective remains a weighted combination of localization, objectness, and classification losses:

```text
L_total = lambda_box * L_wiou + lambda_obj * BCE_objectness + lambda_cls * BCE_classification
```

The loss is implemented in [`utils/loss.py`](utils/loss.py), with its default selection and hyperparameters in [`data/hyp.scratch.yaml`](data/hyp.scratch.yaml).

### CIoU-based tracking association

DeepSORT still uses appearance embeddings and motion prediction for primary association. For unmatched tracks and detections, the spatial cost uses CIoU rather than plain IoU. CIoU incorporates overlap, center distance, and aspect-ratio consistency, so it retains useful geometric information when predicted and detected boxes do not overlap. The association implementation is in [`deep_sort/deep_sort/sort/iou_matching.py`](deep_sort/deep_sort/sort/iou_matching.py).

## Core equations

![Monocular distance-estimation diagram](results/assets/monocular-distance-estimation.png)

In the diagram, **A** is the ego vehicle, **B** and **C** are vehicles ahead, **P** is the camera center, **f** is the calibrated focal length, **H** is the reference vehicle dimension, and **Z** is the longitudinal distance. The detected image-space dimension is denoted by **p**. Under the pinhole-camera assumption, similar triangles give:

```text
D = (F * W) / P
```

where `D` is the target distance, `F` is the focal length in pixels, `W` is the known reference width or height of the target class, and `P` is the corresponding detected width or height in pixels. The implementation then uses the following calculations:

```text
distance_m = reference_height_m * focal_length_px / bounding_box_height_px

speed_kmh = pixel_displacement * reference_width_m / bounding_box_width_px
            * frames_per_second / sampled_frame_interval
            * perspective_scale * 3.6

time_to_collision_s = distance_m / closing_speed_mps
```

Reference dimensions and focal length in `utils/distance.py` are prototype defaults. They must be calibrated for the camera, mounting geometry, road perspective, and target vehicle population.

## Results

The completed capstone recorded the following aggregate comparison:

| Model | Precision | Recall | mAP | FPS | Parameters (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5 comparison | 92.5% | 91.2% | 96.3% | 34.1 | 21.9 |
| YOLOv7 comparison | 93.2% | 92.4% | 95.2% | 45.8 | 37.4 |
| Project baseline | 95.4% | 95.2% | 95.8% | 46.2 | 32.6 |
| Lightweight configuration | 96.9% | 96.3% | 97.5% | 48.2 | 17.2 |

In the recorded comparison, the lightweight detector configuration raises mAP by 1.7 percentage points, reduces the parameter count from 32.6 M to 17.2 M, and increases throughput by 2 FPS relative to its baseline. The detector and CIoU-based tracking pipeline reached 93.64% MOTA and 94.68% MOTP.

![Detector training and validation curves](results/assets/improved_yolov5_training_curves.png)

The curves show selected training results. See [`results/README.md`](results/README.md) for metric definitions and reporting scope.

### Qualitative performance demonstration

![Traffic perception demo showing detections, estimated distances, and tracked speeds](results/assets/traffic-perception-demo.gif)

The overlay shows traffic classes, confidence scores, estimated following distances, tracked speeds, and color-coded warning states. This clip is a qualitative system demonstration; it is not a substitute for the quantitative evaluation above, and its geometric estimates require camera-specific calibration.

[Open the 18-second H.264 MP4](https://raw.githubusercontent.com/mmmorgandata/real-time-traffic-perception/main/results/assets/traffic-perception-demo.mp4)

## What is reproducible

The repository includes the model modules, model configuration, loss implementation, training and validation entry points, tracking evaluation, geometry calculations, and automated tests. The public tests verify model construction and forward passes, Wise-IoU behavior, CIoU association, and the distance, speed, and collision-risk calculations.

Except for the short processed demonstration under the results section, the partner-provided recordings, annotations, dataset splits, production detector weights, and DeepSORT ReID checkpoint are not publicly distributed because they are governed by the industry collaboration agreement. Therefore:

- the software and experiment procedure are reproducible;
- authorized users can retrain and evaluate with the restricted artifacts;
- the exact thesis metrics cannot be independently regenerated from this public repository alone.

The implementation is based on the original anchor-based YOLOv5 training stack found in the project archive. It intentionally keeps that stack and applies the thesis-inspired lightweight modules with minimal structural change.

## Repository structure

```text
.
├── detect.py                              # Video inference and warning pipeline
├── train.py                               # Detector training
├── test.py                                # Detector validation
├── evaluate_tracking.py                   # MOT-format MOTA/MOTP evaluation
├── models/improved_yolov5s_slimneck.yaml  # Improved YOLOv5 configuration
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
  --cfg models/improved_yolov5s_slimneck.yaml \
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

## Limitations

Monocular estimates are sensitive to camera pitch, focal calibration, road slope, occlusion, and vehicle-size variation. Speed is an approximation derived from image motion rather than a direct sensor measurement. This project is a research prototype and is not a certified driver-assistance or safety system.

## License and acknowledgments

This project is distributed under GPL-3.0. It builds on GPL-compatible YOLO and DeepSORT research implementations; upstream notices are retained where applicable.

The capstone was completed at South China University of Technology under the supervision of Professor Pengpeng Xu.
