# Experimental Results

## Data availability

This project was developed in collaboration with an industry partner using real-world highway-freight dashcam recordings. Except for the short processed demonstration included here, the source videos, annotations, dataset splits, raw training logs, and trained production weights are not publicly distributed because of confidentiality, privacy, and data-governance constraints.

This repository therefore provides the implementation, model configurations, core calculation methods, and selected aggregate experimental results. Access to restricted research artifacts may be considered only where the original data-sharing conditions permit it.

## Selected detection results

### Qualitative demonstration

![Traffic perception demonstration](assets/traffic-perception-demo.gif)

The animation presents representative detector, distance-estimation, tracking, and warning overlays. It is included as a qualitative system demonstration rather than a substitute for quantitative evaluation.

[Open the 18-second H.264 MP4](https://raw.githubusercontent.com/mmmorgandata/real-time-traffic-perception/main/results/assets/traffic-perception-demo.mp4)

The following aggregate results are historical values transcribed from the undergraduate thesis. The thesis used YOLOv8 terminology for its baseline and improved configurations, while the archived implementation follows an anchor-based YOLOv5 stack. To avoid relabeling historical measurements as current-code results, those two rows are presented generically below.

| Model | Precision | Recall | mAP | FPS | Parameters (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5 comparison | 92.5% | 91.2% | 96.3% | 34.1 | 21.9 |
| YOLOv7 comparison | 93.2% | 92.4% | 95.2% | 45.8 | 37.4 |
| Thesis baseline detector | 95.4% | 95.2% | 95.8% | 46.2 | 32.6 |
| Thesis improved detector | 96.9% | 96.3% | 97.5% | 48.2 | 17.2 |

The thesis improved configuration achieved the strongest overall result in the reported comparison while reducing the reported parameter count relative to its baseline.

### Training dynamics

The following figure presents selected training and validation dynamics for the improved detector, including localization loss, objectness loss, classification loss, precision, recall, mAP@0.5, and mAP@0.5:0.95.

![Thesis-reported detector training and validation curves](assets/improved_yolov5_training_curves.png)

The aggregate visualization is shared to communicate model convergence and performance. The underlying partner dataset, per-sample annotations, and raw experiment logs remain restricted under the project's data-sharing conditions.

## Selected tracking results

| Pipeline | Identity errors | Missed detections | MOTA | MOTP |
| --- | ---: | ---: | ---: | ---: |
| Thesis detector + DeepSORT | 18 | 43 | 91.43% | 91.34% |
| Thesis detector + CIoU association | 11 | 29 | 93.64% | 94.68% |

Replacing the original overlap-based association stage with the improved matching method reduced identity errors and missed detections in the reported evaluation.

## Reproducibility scope

The published metrics are selected aggregate results from the completed capstone experiments. Full public reproduction is outside the scope of this release because the underlying partner dataset and production checkpoints are restricted.

The utilities under `tools/` remain available for authorized users to extract checkpoint histories and benchmark compatible models without exposing protected data.
