"""Analyse the ablation run (basic, structured, cues_only) for the paper revision.

Reads data/raw/ablation_run.jsonl, written by
    python src/benchmark.py --config configs/config_ablation.json
and writes data/processed/ablation_metrics.csv and data/processed/ablation_tests.csv.
It also checks that basic and structured gave the same labels as the original
run (data/raw/test_run.jsonl), which tests run-to-run determinism.

The same analysis serves the second-model run (no rerun check there):
    python src/analyze_ablation.py --raw data/raw/qwen_run.jsonl --prefix qwen --no-rerun-check

Example:
    python src/analyze_ablation.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import process_data  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["basic", "structured", "cues_only"]
COMPARISONS = [("basic", "structured"), ("cues_only", "structured"), ("basic", "cues_only")]


def evaluation_records(path: Path) -> pd.DataFrame:
    frame = process_data.load_raw(path)
    evaluation, _ = process_data.split_warmup(frame)
    return evaluation


def correct_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per email, one boolean column per condition: was the answer correct?"""
    frame = frame.assign(correct=(frame["predicted_label"] == "phishing") == (frame["true_label"] == "phishing"))
    return frame.pivot(index="id", columns="condition", values="correct")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw/ablation_run.jsonl")
    parser.add_argument("--original", default="data/raw/test_run.jsonl")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--prefix", default="ablation", help="Prefix of the output CSV files")
    parser.add_argument("--no-rerun-check", action="store_true", help="Skip the comparison with the original run")
    args = parser.parse_args()

    ablation = evaluation_records(PROJECT_ROOT / args.raw)
    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = process_data.classification_metrics(ablation, CONDITIONS)
    metrics.to_csv(out_dir / f"{args.prefix}_metrics.csv", index=False)

    labels = ablation[ablation["condition"] == "basic"].set_index("id")["true_label"]
    correct = correct_table(ablation)
    subsets = {
        "phishing_detection_rate": labels == "phishing",
        "false_positive_rate": labels == "legitimate",
        "accuracy": labels == labels,
    }
    rows = []
    for first, second in COMPARISONS:
        for metric, mask in subsets.items():
            part = correct[mask.loc[correct.index]]
            b = int((part[first] & ~part[second]).sum())
            c = int((~part[first] & part[second]).sum())
            rows.append({"first": first, "second": second, "metric": metric,
                         "first_only": b, "second_only": c, "p_value": process_data.mcnemar_exact(b, c)})
    tests = pd.DataFrame(rows)
    tests.to_csv(out_dir / f"{args.prefix}_tests.csv", index=False)

    if not args.no_rerun_check:
        original = evaluation_records(PROJECT_ROOT / args.original)
    for condition in ([] if args.no_rerun_check else ["basic", "structured"]):
        old = original[original["condition"] == condition].set_index("id")["predicted_label"]
        new = ablation[ablation["condition"] == condition].set_index("id")["predicted_label"]
        same = int((old == new.loc[old.index]).sum())
        print(f"{condition}: {same}/{len(old)} labels identical to the original run")
    print(metrics[["condition", "metric", "value", "ci_low", "ci_high"]].to_string(index=False))
    print(tests.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
