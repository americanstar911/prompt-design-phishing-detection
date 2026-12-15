# Does Structure Help? Prompt Design and Phishing Email Detection with llama3.2:3b

**Author:** Orazgeldy Nurdaulet  
**Research type:** Quantitative comparative experiment  
**License:** MIT

## Overview

This project compares a basic prompt and a structured prompt for classifying emails as phishing or legitimate. Both prompts are tested with the same local language model and the same labeled emails.

**Research question:** Does prompt design affect the accuracy, phishing detection rate, and false-positive rate of an AI model classifying emails?

**Hypothesis:** The classification results will differ between the basic and structured prompt conditions. The null hypothesis is that the results will not differ.

**Short answer:** Yes, for accuracy and phishing detection. On 400 emails from a public dataset, the more detailed structured prompt found *fewer* phishing emails than the basic prompt (see [Results & Discussion](#results--discussion)).

**Paper:** [task4/main.pdf](task4/main.pdf), a four-page IEEE conference paper (LaTeX source in [task4/main.tex](task4/main.tex)).
**Raw output logs:** [data/raw/test_run.jsonl](data/raw/test_run.jsonl) holds every model answer and its latency (800 evaluation + 6 warm-up records); [data/raw/ablation_run.jsonl](data/raw/ablation_run.jsonl) holds the ablation run and rerun; [data/raw/run_metadata.json](data/raw/run_metadata.json) holds the Ollama version, model digest and dataset hash. No model weights are trained or changed: the study uses the public `llama3.2:3b` model from Ollama unchanged.

## Repository structure

```text
configs/config.json         Smoke-test settings (8 synthetic emails) and prompt definitions
configs/config_eval.json    Settings for the final experiment (balanced public-dataset sample)
configs/config_ablation.json Ablation run: basic, structured and cues-only prompts on the same sample
configs/config_qwen.json    The same three prompts with a second model, qwen2.5:3b
data/sample/emails.csv      Eight synthetic emails for a smoke test
data/sample/emails_eval.csv Balanced evaluation sample drawn from a public dataset (created by prepare_dataset.py)
data/external/              Downloaded public dataset (not committed)
data/raw/test_run.jsonl     Raw benchmark log: one record per request, warm-up and evaluation
data/raw/ablation_run.jsonl Raw log of the ablation run and rerun (1,200 evaluation + 9 warm-up records)
data/raw/qwen_run.jsonl     Raw log of the qwen2.5:3b run (1,200 evaluation + 9 warm-up records)
data/processed/             Aggregated metrics and statistical tests (CSV)
docs/methodology_card.md    Methodology passport card
docs/domain_model.md        C4 domain model with metric collection points
notebooks/01_data_analysis.ipynb  Reproducible analysis notebook
reports/figures/            Figures as PDF (vector) and PNG (300 DPI)
src/benchmark.py            Runs both prompt conditions, times every request, writes the raw log
src/prepare_dataset.py      Builds the balanced, reproducible evaluation sample
src/process_data.py         Drops warm-up, computes metrics, confidence intervals, McNemar tests
src/analyze_ablation.py     Ablation and second-model metrics and tests (paper Table IV), rerun label check
src/baseline_tfidf.py       Classical TF-IDF + logistic-regression baseline (train once, evaluate from saved predictions)
src/visualize.py            Publication-ready figures
tests/                      Unit and end-to-end tests
reproduce.py                One command: rebuilds all tables, figures and the paper figure from the raw log
task4/main.pdf              Final four-page IEEE paper (source: main.tex, references.bib)
task4/make_fig.py           Builds the paper figure task4/figs/results.pdf from data/processed/
environment.yml             Pinned Conda/Python environment
requirements.txt            Pinned Python packages
```

## System requirements

- macOS, Windows, or Linux
- Python 3.9 or later (the pinned libraries support Python 3.9 to 3.12)
- Ollama installed and running locally
- About 2 GB free disk space for the `llama3.2:3b` model

The model is served locally by Ollama. No API key is required. The model tag and generation settings are recorded in the configuration.

The reproducible Conda environment pins Python 3.12.8 and the Python dependencies. Create it with `conda env create -f environment.yml` and activate it with `conda activate phishing-prompt-benchmark`.

## Reproduce the paper's results (one command)

This step needs neither Ollama nor a model nor a network connection. It reads the saved raw log and recomputes every number and figure used in the paper:

```bash
python3 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt
python reproduce.py --tests
```

It writes the tables to `data/processed/` (including the ablation, qwen and baseline CSVs for Table IV), refreshes the results table in this README, draws the figures in `reports/figures/` and the paper figure `task4/figs/results.pdf`, and then runs the unit tests. The numbers it prints match Table III of the paper (for example recall 0.660 vs 0.530, accuracy 0.805 vs 0.758, Bonferroni-adjusted McNemar p < 0.001 and 0.013).

## Quickstart (smoke test)

1. Install Ollama from [ollama.com/download](https://ollama.com/download), open it, then download the model:

```bash
ollama pull llama3.2:3b
```

**Model weights.** No weights were trained or changed; both models are public Ollama models used as-is. The exact versions are pinned by digest in the run metadata:

| Model | Page | Pull command | Digest (in `data/raw/`) |
|---|---|---|---|
| llama3.2:3b (main study) | [ollama.com/library/llama3.2:3b](https://ollama.com/library/llama3.2:3b) | `ollama pull llama3.2:3b` | `a80c4f17acd5…` (`run_metadata.json`) |
| qwen2.5:3b (second model) | [ollama.com/library/qwen2.5:3b](https://ollama.com/library/qwen2.5:3b) | `ollama pull qwen2.5:3b` | `357c53fb659c…` (`qwen_metadata.json`) |

2. In the repository folder, create and activate a Python environment and install the pinned dependencies:

```bash
python3 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt
```

3. Run the sample benchmark:

```bash
python src/benchmark.py --config configs/config.json
```

The script saves `results/predictions.csv`, `results/summary.json`, and a raw log with per-request latency. The 8-email sample output is a pipeline check only; it is not a research result. The real results are in the Results section below.

Run the unit tests with `python -m unittest discover -s tests`. The end-to-end tests use a fake local server, so they do not need Ollama or a model.

## Running the final experiment

1. **Get the public dataset.** Download `Phishing_Email.csv` from the [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) page (a copy of the Kaggle dataset "Phishing Email Detection"; the dataset card states the LGPL-3.0 license) and save it as `data/external/Phishing_Email.csv`.
2. **Create the evaluation sample.** This removes empty, very short, duplicate, and conflicting-label texts, draws a class-balanced sample (200 phishing + 200 legitimate) with seed 42, and truncates long emails to 2,000 characters:

```bash
python src/prepare_dataset.py --input data/external/Phishing_Email.csv --output data/sample/emails_eval.csv --per-class 200 --seed 42 --max-chars 2000
```

3. **Run the benchmark** (3 warm-up requests per condition, then every email under both prompts). Finished records are saved immediately; if the run is interrupted, continue it with `--resume`:

```bash
python src/benchmark.py --config configs/config_eval.json
python src/benchmark.py --config configs/config_eval.json --resume
```

4. **Process the raw log and build figures**, then update the results table below:

```bash
python reproduce.py
```

This runs `src/process_data.py --update-readme`, `src/visualize.py` and `task4/make_fig.py` in order.

5. **Open the notebook** `notebooks/01_data_analysis.ipynb` and run *Kernel -> Restart & Run All* so that all outputs are saved in the file.

## Metrics

| Metric | Role | Formula |
|---|---|---|
| Phishing detection rate (recall) | Primary | TP / (TP + FN) |
| Accuracy | Guardrail | (TP + TN) / N |
| False-positive rate | Guardrail | FP / (FP + TN) |

In plain words:

- **Recall** answers: of all real phishing emails, how many did the model catch? This is the main metric, because a missed phishing email is the most dangerous mistake.
- **Accuracy** answers: how many of all answers were correct? It checks that the overall quality did not drop.
- **False-positive rate** answers: how many normal emails were wrongly called phishing? It checks that catching more phishing does not come from blocking normal mail.

The basic prompt is the baseline. Both conditions are evaluated on the same emails. Proportions are reported with Wilson 95% confidence intervals. Because both prompts see the same emails, the prompts are compared with an exact McNemar test, which only looks at emails where the two prompts disagree. A Bonferroni correction is applied because three hypotheses are tested. Request latency is reported as median (p25-p75), p95, p99 and mean +/- SD after discarding warm-up requests.

## Results & Discussion

The table below is generated by `python src/process_data.py --update-readme` from the raw log. Do not edit it by hand; the text between the markers is overwritten on every update.

<!-- RESULTS:START -->

| Metric | basic (95% CI) | structured (95% CI) | McNemar p (Bonferroni) |
|---|---|---|---|
| Accuracy | 0.805 [0.763, 0.841] | 0.758 [0.713, 0.797] | 0.013 |
| Phishing detection rate (recall) | 0.660 [0.592, 0.722] | 0.530 [0.461, 0.598] | < 0.001 |
| False-positive rate | 0.050 [0.027, 0.090] | 0.015 [0.005, 0.043] | 0.117 |

| Latency per request (ms) | n | Median (p25-p75) | p95 | p99 | Mean +/- SD |
|---|---|---|---|---|---|
| basic | 400 | 1109 (715-1887) | 2909 | 3815 | 1376 +/- 891 |
| structured | 400 | 1163 (749-1886) | 2954 | 3628 | 1420 +/- 924 |

<!-- RESULTS:END -->

### Discussion

We tested 400 emails (200 phishing, 200 legitimate). The more detailed "structured" prompt did worse than the simple "basic" prompt. It found fewer phishing emails (recall 0.530 vs 0.660) and was less accurate overall (0.758 vs 0.805). Both differences are statistically significant even after the Bonferroni correction (exact McNemar test, p = 0.013 for accuracy and p < 0.001 for recall), so we reject the null hypotheses for RQ1 (accuracy) and RQ2 (phishing detection).

The false-positive rate was lower with the structured prompt (0.015 vs 0.050), but this difference could be chance (adjusted p = 0.117), so we cannot reject the null hypothesis for RQ3.

What this suggests: the structured prompt made the small model more cautious. It said "phishing" less often, which removed some false alarms but let more real phishing through. This is the opposite of the common expectation that a more detailed prompt is always better. Speed was almost the same (median 1109 ms vs 1163 ms; paired bootstrap difference +9 ms).

### Ablation and rerun

To find which part of the structured prompt causes the drop, a third prompt, **cues-only** (the structured prompt without the sentence "Consider the cues together; no single cue proves phishing."), was run together with both original prompts on the same 400 emails (`configs/config_ablation.json`, log `data/raw/ablation_run.jsonl`). `python src/analyze_ablation.py` (also run by `reproduce.py`) gives:

| Prompt | Recall | FPR | Accuracy |
|---|---|---|---|
| basic | 0.660 | 0.050 | 0.805 |
| cues-only | 0.645 | 0.060 | 0.793 |
| structured | 0.530 | 0.015 | 0.758 |

Cues-only does not differ from basic (accuracy p = 0.46), but differs from structured (recall p < 0.001, FPR p = 0.004, accuracy p = 0.020). The cautionary sentence, not the cue list, causes the drop. The rerun reproduced all 400 basic and all 400 structured labels of the original run exactly.

### Second model and classical baseline

The same three prompts were run with **qwen2.5:3b** (`configs/config_qwen.json`, log `data/raw/qwen_run.jsonl`). A classical **TF-IDF + logistic regression** baseline was trained once on the 17,108 cleaned dataset emails that are not in the 400-email sample (`python src/baseline_tfidf.py train --input data/external/Phishing_Email.csv`) and evaluated on the same 400 emails; its predictions are saved in `data/processed/baseline_tfidf_predictions.csv`, so `reproduce.py` re-evaluates it without the dataset.

| Condition | Recall | FPR | Accuracy |
|---|---|---|---|
| qwen2.5:3b basic | 0.985 | 0.820 | 0.583 |
| qwen2.5:3b cues-only | 1.000 | 0.855 | 0.573 |
| qwen2.5:3b structured | 1.000 | 0.710 | 0.645 |
| TF-IDF + logistic regression | 0.995 | 0.005 | 0.995 |

qwen2.5:3b flags most emails as phishing. The cautionary sentence again lowers the false-positive rate (structured vs cues-only p < 0.001), and for this over-flagging model that raises accuracy (structured vs basic p < 0.001), the opposite of its effect on llama3.2:3b. The supervised baseline is far stronger on this dataset because it learns the dataset's own style.

These results are for one small model (`llama3.2:3b`), one dataset sample, and emails cut to 2,000 characters. They should not be applied to other models or datasets without testing.

### Figures

![Median latency vs email load](reports/figures/fig1_latency_vs_load.png)

![Latency distribution per prompt](reports/figures/fig2_distribution_boxplot.png)

![Accuracy, recall and false-positive rate with 95% CI](reports/figures/fig3_metrics_with_ci.png)

Vector versions of all figures are saved next to the PNG files as PDF.

### Domain model

The C4 model of the benchmark system, with the metric collection points M1-M5, is in [docs/domain_model.md](docs/domain_model.md).

### Limitations

- Two small local models (`llama3.2:3b`, `qwen2.5:3b`) and one public dataset: results do not automatically generalize to other models, languages, or phishing types. The effect of the prompt differs between the two models.
- Long emails are truncated to 2,000 characters, so the model sees at most that much text.
- With temperature 0 and a fixed seed the output does not vary: a full rerun reproduced all 800 labels, so run-to-run variation is zero for this setup.
- Latency is measured on one machine and depends on its hardware; only the comparison between the two prompts, measured in interleaved order, is meaningful.
- An `invalid` model answer on a phishing email counts as a missed phishing email. In the confidence intervals and tests an `invalid` answer on a legitimate email counts as not a false positive, and the number of `invalid` answers is reported with every result.
- Record the Ollama version and model digest (saved automatically in `data/raw/run_metadata.json`) when reporting results.

## Citation and license

The code is released under the MIT License. The messages in `data/sample/emails.csv` are synthetic. `data/sample/emails_eval.csv` is a sample derived from the public dataset named above; follow that dataset's license and attribution terms when reusing it. Cite this project as:

```text
Nurdaulet, Orazgeldy. Does Structure Help? A Prompt-Design Case Study of Phishing Email Detection with llama3.2:3b. GitHub repository, 2026.
```
