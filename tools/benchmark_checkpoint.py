"""Benchmark a compatible YOLO checkpoint with a synthetic image batch."""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.experimental import attempt_load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", default="results/benchmark.json")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = attempt_load(args.weights, map_location=device).eval()
    sample = torch.zeros(1, 3, args.image_size, args.image_size, device=device)

    with torch.inference_mode():
        for _ in range(args.warmup):
            model(sample)
        if device.type == "mps":
            torch.mps.synchronize()
        timings = []
        for _ in range(args.iterations):
            started = time.perf_counter()
            model(sample)
            if device.type == "mps":
                torch.mps.synchronize()
            timings.append(time.perf_counter() - started)

    median_seconds = statistics.median(timings)
    report = {
        "checkpoint": str(Path(args.weights)),
        "classes": list(getattr(model, "names", [])),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "image_size": args.image_size,
        "iterations": args.iterations,
        "median_inference_ms": median_seconds * 1000,
        "median_fps": 1.0 / median_seconds,
        "scope": "model forward pass only; excludes decoding, NMS, tracking, and video I/O",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
