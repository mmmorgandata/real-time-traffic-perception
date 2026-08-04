"""Evaluate MOT-format DeepSORT results with CLEAR MOT and identity metrics."""

import argparse
from pathlib import Path

from deep_sort.utils.evaluation import Evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="MOT dataset root containing <sequence>/gt/gt.txt")
    parser.add_argument("--results-root", required=True, help="Directory containing <sequence>.txt tracker outputs")
    parser.add_argument("--sequence", action="append", required=True, help="Sequence name; repeat for multiple sequences")
    parser.add_argument("--output", default="runs/tracking-evaluation", help="Output directory")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    results_root = Path(args.results_root)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    accumulators = []
    for sequence in args.sequence:
        result_file = results_root / f"{sequence}.txt"
        if not result_file.is_file():
            raise FileNotFoundError(f"Tracking result not found: {result_file}")
        evaluator = Evaluator(str(data_root), sequence, "mot")
        accumulators.append(evaluator.eval_file(str(result_file)))

    summary = Evaluator.get_summary(accumulators, args.sequence)
    # motmetrics defines MOTP as average localization distance (zero is best).
    # The thesis reports the equivalent IoU-style precision (100% is best).
    summary.insert(0, "MOTA_percent", summary["mota"] * 100.0)
    summary.insert(1, "MOTP_overlap_percent", (1.0 - summary["motp"]) * 100.0)
    summary.to_csv(output_dir / "tracking_metrics.csv")
    summary.to_json(output_dir / "tracking_metrics.json", orient="index", indent=2)
    (output_dir / "tracking_metrics.txt").write_text(summary.to_string() + "\n", encoding="utf-8")
    print(summary.to_string())
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
