# Experimental Results

## Data availability

This project was developed in collaboration with an industry partner using real-world highway-freight dashcam recordings. The source videos, annotations, dataset splits, raw training logs, and trained production weights are not publicly distributed because of confidentiality, privacy, and data-governance constraints.

This repository therefore provides the implementation, model configurations, core calculation methods, and selected aggregate experimental results. Access to restricted research artifacts may be considered only where the original data-sharing conditions permit it.

## Selected detection results

The following aggregate results were reported under consistent experimental conditions in the undergraduate thesis.

| Model | Precision | Recall | mAP | FPS | Parameters (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5 | 92.5% | 91.2% | 96.3% | 34.1 | 21.9 |
| YOLOv7 | 93.2% | 92.4% | 95.2% | 45.8 | 37.4 |
| YOLOv8 | 95.4% | 95.2% | 95.8% | 46.2 | 32.6 |
| Improved YOLOv8 | 96.9% | 96.3% | 97.5% | 48.2 | 17.2 |

The improved model achieved the strongest overall result in the reported comparison while reducing the parameter count relative to the baseline YOLOv8 model.

### Training dynamics

The following figure presents selected training and validation dynamics for the improved detector, including localization loss, objectness loss, classification loss, precision, recall, mAP@0.5, and mAP@0.5:0.95.

![Improved YOLOv8 training and validation curves](assets/improved_yolov8_training_curves.png)

The aggregate visualization is shared to communicate model convergence and performance. The underlying partner dataset, per-sample annotations, and raw experiment logs remain restricted under the project's data-sharing conditions.

## Selected tracking results

| Pipeline | Identity errors | Missed detections | MOTA | MOTP |
| --- | ---: | ---: | ---: | ---: |
| Improved YOLOv8 + DeepSORT | 18 | 43 | 91.43% | 91.34% |
| Improved YOLOv8 + Improved DeepSORT | 11 | 29 | 93.64% | 94.68% |

Replacing the original overlap-based association stage with the improved matching method reduced identity errors and missed detections in the reported evaluation.

## Reproducibility scope

The published metrics are selected aggregate results from the completed capstone experiments. Full public reproduction is outside the scope of this release because the underlying partner dataset and production checkpoints are restricted.

The utilities under `tools/` remain available for authorized users to extract checkpoint histories and benchmark compatible models without exposing protected data.
