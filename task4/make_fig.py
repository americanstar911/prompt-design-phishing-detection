"""Build the two-panel results figure of the paper (task4/figs/results.pdf).

Reads the tables written by src/process_data.py, so run that first
(or use `python reproduce.py`, which runs every step in order).

Example:
    python task4/make_fig.py
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUT = Path(__file__).resolve().parent / "figs" / "results.pdf"

STYLE = {"basic": ("#0072B2", "o", "-"), "structured": ("#D55E00", "s", "--")}
METRICS = [("accuracy", "Acc."), ("phishing_detection_rate", "Recall"), ("false_positive_rate", "FPR")]


def main() -> None:
    metrics = pd.read_csv(PROCESSED / "metrics_summary.csv")
    by_length = pd.read_csv(PROCESSED / "latency_by_length.csv")

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.5, 1.95), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) classification metrics with Wilson 95% intervals
    for i, condition in enumerate(["basic", "structured"]):
        rows = metrics[(metrics.group == "classification") & (metrics.condition == condition)].set_index("metric")
        rows = rows.loc[[name for name, _ in METRICS]]
        y = rows.value.values
        err = np.vstack([y - rows.ci_low.values, rows.ci_high.values - y])
        color, marker, _ = STYLE[condition]
        left.errorbar(np.arange(3) + (i - 0.5) * 0.2, y, yerr=err, fmt=marker, color=color,
                      capsize=2, ms=3.5, lw=0.9, label=condition)
    left.set_xticks(range(3))
    left.set_xticklabels([label for _, label in METRICS])
    left.set_ylim(0, 1)
    left.set_ylabel("Proportion (Wilson 95% CI)")
    left.legend(frameon=False, loc="upper right", fontsize=6.5, handletextpad=0.2)
    left.set_title("(a)", fontsize=7, pad=2)

    # (b) median latency versus email length with bootstrap 95% intervals
    for condition in ["basic", "structured"]:
        rows = by_length[by_length.condition == condition].sort_values("chars_median")
        x = rows.chars_median.values * (1.05 if condition == "structured" else 1)  # small offset so bars do not overlap
        y = rows.latency_median_ms.values / 1000
        err = np.vstack([y - rows.ci_low_ms.values / 1000, rows.ci_high_ms.values / 1000 - y])
        color, marker, line = STYLE[condition]
        right.errorbar(x, y, yerr=err, marker=marker, color=color, ls=line, capsize=2, ms=3.5, lw=0.9)
    right.set_xscale("log")
    right.set_xticks([200, 500, 1000, 2000])
    right.set_xticklabels(["200", "500", "1k", "2k"])
    right.minorticks_off()
    right.set_xlabel("Email length (chars)")
    right.set_ylabel("Median latency (s)")
    right.set_title("(b)", fontsize=7, pad=2)

    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    print(f"Saved: {OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
