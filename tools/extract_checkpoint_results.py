"""Extract embedded YOLO training history and render reproducible curves."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


COLUMNS = [
    "epoch",
    "gpu_memory",
    "train_box_loss",
    "train_objectness_loss",
    "train_classification_loss",
    "train_total_loss",
    "targets",
    "image_size",
    "precision",
    "recall",
    "map_50",
    "map_50_95",
    "validation_box_loss",
    "validation_objectness_loss",
    "validation_classification_loss",
]


def parse_history(raw_history):
    rows = []
    for line in (raw_history or "").splitlines():
        fields = line.split()
        if len(fields) != len(COLUMNS):
            continue
        fields[0] = fields[0].split("/", 1)[0]
        fields[1] = fields[1].removesuffix("G")
        rows.append({name: float(value) for name, value in zip(COLUMNS, fields)})
    return rows


def save_curves(rows, output_path):
    plots = [
        ("train_box_loss", "train/box_loss"),
        ("train_objectness_loss", "train/obj_loss"),
        ("train_classification_loss", "train/cls_loss"),
        ("precision", "metrics/precision"),
        ("recall", "metrics/recall"),
        ("validation_box_loss", "val/box_loss"),
        ("validation_objectness_loss", "val/obj_loss"),
        ("validation_classification_loss", "val/cls_loss"),
        ("map_50", "metrics/mAP@0.5"),
        ("map_50_95", "metrics/mAP@0.5:0.95"),
    ]
    epochs = [row["epoch"] for row in rows]
    figure, axes = plt.subplots(2, 5, figsize=(16, 7), constrained_layout=True)
    for axis, (column, title) in zip(axes.flat, plots):
        axis.plot(epochs, [row[column] for row in rows], marker="o", markersize=3)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to a compatible YOLO checkpoint")
    parser.add_argument("--output", default="results/checkpoint", help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema") or checkpoint.get("model")
    rows = parse_history(checkpoint.get("training_results"))
    if not rows:
        raise RuntimeError("The checkpoint does not contain parseable training history.")

    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "checkpoint": str(Path(args.weights)),
        "classes": list(getattr(model, "names", [])),
        "completed_epochs": len(rows),
        "last_epoch": int(rows[-1]["epoch"]),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_fitness": float(checkpoint.get("best_fitness", [0])[0]),
        "last_metrics": {key: rows[-1][key] for key in ("precision", "recall", "map_50", "map_50_95")},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    save_curves(rows, output_dir / "training_curves.png")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
