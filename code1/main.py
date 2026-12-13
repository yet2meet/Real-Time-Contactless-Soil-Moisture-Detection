"""Run the offline soil-moisture experiment from raw PCAP files."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from config import PCAP_DATA_DIR
from data_pipeline import build_examples
from ml_pipeline import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PCAP_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PCAP_DATA_DIR.parent / "results")
    parser.add_argument("--manifest", type=Path, help="CSV with capture,target,group columns")
    parser.add_argument("--source-mac", type=str.lower, help="transmitter MAC when several send data frames")
    parser.add_argument("--window-seconds", type=float, default=20)
    parser.add_argument("--min-packets", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if not math.isfinite(args.window_seconds) or args.window_seconds <= 0:
        parser.error("--window-seconds must be positive and finite")
    if args.min_packets < 2 or args.folds < 2:
        parser.error("--min-packets and --folds must be at least 2")
    if args.source_mac and not re.fullmatch(r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}", args.source_mac):
        parser.error("--source-mac must be a colon-separated MAC address")

    nominal_levels = args.manifest is None
    try:
        examples, radio = build_examples(
            args.data_dir, args.manifest, args.source_mac, args.window_seconds, args.min_packets,
        )
        metrics, predictions, fold_weights = evaluate(examples, args.folds, nominal_levels)
        quality = [
            {"capture": example.name, "group": example.group, "target": example.target, **example.quality}
            for example in examples
        ]
        summary = {
            "target": "nominal_level" if nominal_levels else "manifest_target",
            "split": "stratified_capture" if nominal_levels else "manifest_group",
            "folds": args.folds,
            "window_seconds": args.window_seconds,
            "min_packets": args.min_packets,
            "captures": len(examples),
            "csi_packets": sum(row["csi_packets"] for row in quality),
            "selected_packets": sum(row["selected_packets"] for row in quality),
            "usable_packets": sum(row["usable_packets"] for row in quality),
            "packets_in_windows": sum(row["packets_in_windows"] for row in quality),
            "windows": sum(row["windows"] for row in quality),
            "radio": radio,
            "training_fold_pearson_weights": fold_weights,
            "metrics": metrics,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".run-", dir=args.output_dir) as staging:
            stage_dir = Path(staging)
            for name, rows in (("capture_quality.csv", quality), ("oof_predictions.csv", predictions)):
                with (stage_dir / name).open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            (stage_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            report_dir = stage_dir.rename(args.output_dir / stage_dir.name.removeprefix("."))
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")

    print(f"Evaluated {len(examples)} captures, {summary['csi_packets']} CSI packets, {summary['windows']} windows.")
    model_width = max(map(len, metrics))
    for model, scores in metrics.items():
        r2 = "undefined" if scores["r2"] is None else f"{scores['r2']:.4f}"
        print(f"{model:{model_width}s}  MAE={scores['mae']:.3f}  R2={r2}")
    print(f"Reports: {report_dir.resolve()}")


if __name__ == "__main__":
    main()
