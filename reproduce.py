"""One command to reproduce every number and figure in the paper from the saved raw log.

It needs no model and no network: it reads data/raw/test_run.jsonl (the raw
log of the final run) and rebuilds the tables, the README results table,
the report figures and the paper figure.

    python reproduce.py            # metrics, tables and figures
    python reproduce.py --tests    # the same, then the unit tests

To rerun the experiment itself (needs Ollama and the model), see README.md,
"Running the final experiment".
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = "data/raw/test_run.jsonl"

STEPS = [
    ("Metrics, confidence intervals, McNemar tests", ["src/process_data.py", "--raw", RAW, "--out", "data/processed", "--update-readme"]),
    ("Report figures (reports/figures/)", ["src/visualize.py", "--raw", RAW]),
    ("Paper figure (task4/figs/results.pdf)", ["task4/make_fig.py"]),
    ("Ablation and rerun check (data/raw/ablation_run.jsonl)", ["src/analyze_ablation.py"]),
    ("Second model qwen2.5:3b (data/raw/qwen_run.jsonl)", ["src/analyze_ablation.py", "--raw", "data/raw/qwen_run.jsonl", "--prefix", "qwen", "--no-rerun-check"]),
    ("TF-IDF baseline (data/processed/baseline_tfidf_predictions.csv)", ["src/baseline_tfidf.py", "evaluate"]),
]


def run(title: str, args: list[str]) -> None:
    print(f"\n== {title}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tests", action="store_true", help="Also run the unit tests at the end")
    args = parser.parse_args()
    try:
        for title, step in STEPS:
            run(title, step)
        if args.tests:
            run("Unit tests", ["-m", "unittest", "discover", "-s", "tests"])
    except subprocess.CalledProcessError as error:
        print(f"\nStep failed with exit code {error.returncode}.", file=sys.stderr)
        return error.returncode
    print("\nDone. Tables: data/processed/  Figures: reports/figures/ and task4/figs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
