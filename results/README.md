# Results and reproducibility status

## Thesis-reported detector comparison

| Model | Precision | Recall | mAP | FPS | Parameters (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5 | 92.5% | 91.2% | 96.3% | 34.1 | 21.9 |
| YOLOv7 | 93.2% | 92.4% | 95.2% | 45.8 | 37.4 |
| YOLOv8 | 95.4% | 95.2% | 95.8% | 46.2 | 32.6 |
| Improved YOLOv8 | 96.9% | 96.3% | 97.5% | 48.2 | 17.2 |

These values come from Table 4-3 of the undergraduate thesis. They are historical reported results, not metrics regenerated from this repository.

## Why the thesis metrics cannot currently be reproduced

The archived `VOCdevkit` training and validation directories are empty, and the original `results.csv` or equivalent training log is missing. Precision, recall, mAP, and validation loss require images with ground-truth labels, so recreating those values without the original labeled split would be invalid.

The archived `weights/best.pt` file is also not the thesis traffic checkpoint: its embedded class names are `hat` and `person`. It must not be used as evidence for the traffic detector.

## Archived checkpoint diagnostic

For transparency, the included extraction tool was run against the archived `best.pt`. The recovered history contains 23 completed epochs and 7,066,239 parameters. Its final embedded metrics are shown below.

| Checkpoint classes | Epochs | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hat`, `person` | 23 | 91.92% | 85.99% | 91.03% | 57.74% |

![Recovered non-traffic checkpoint curves](archived_checkpoint_diagnostic/training_curves.png)

These curves verify that the extraction code works, but they are not traffic-model results. The raw recovered values are available in [`archived_checkpoint_diagnostic/training_history.csv`](archived_checkpoint_diagnostic/training_history.csv).

On the current Apple Silicon CPU, the same unrelated checkpoint produced a median forward-pass time of 94.79 ms, or 10.55 FPS, over 20 synthetic 640 x 640 inputs. This excludes preprocessing, NMS, DeepSORT, and video I/O, so it is a technical diagnostic rather than an end-to-end system benchmark. Machine-readable details are in [`archived_checkpoint_benchmark.json`](archived_checkpoint_benchmark.json).

## Included result tools

Extract real history from a compatible checkpoint:

```bash
python tools/extract_checkpoint_results.py \
  --weights weights/best.pt \
  --output results/checkpoint
```

This creates `training_history.csv`, `training_curves.png`, and `metadata.json` from values embedded in the checkpoint. The tool never synthesizes missing epochs.

Benchmark a compatible checkpoint on the current machine:

```bash
python tools/benchmark_checkpoint.py \
  --weights weights/best.pt \
  --output results/benchmark.json
```

The benchmark measures only the model forward pass. It is not directly comparable with thesis FPS unless the hardware, batch size, preprocessing, NMS, and timing protocol are identical.

## Required artifacts for a full rerun

A defensible reproduction of the thesis table requires:

- the original train/validation image split;
- YOLO-format labels for every validation image;
- the traffic checkpoint and exact model configuration;
- the training hyperparameters and random seed; and
- the hardware and FPS measurement protocol.

Once these artifacts are restored, the standard validation runner can compute precision, recall, mAP@0.5, mAP@0.5:0.95, per-class AP, and inference timing.
