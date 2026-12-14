"""Classical baseline: TF-IDF features + logistic regression on the same 400 evaluation emails.

Two steps:

1. Train and predict (needs the public dataset, run once):
       python src/baseline_tfidf.py train --input data/external/Phishing_Email.csv
   The model is trained on every cleaned email of the dataset that is NOT in the
   400-email evaluation sample, with the same cleaning and the same 2000-character
   truncation. Hyperparameters are fixed in advance (no tuning on the test emails).
   It writes data/processed/baseline_tfidf_predictions.csv.

2. Evaluate (needs only the saved predictions; reproduce.py runs this):
       python src/baseline_tfidf.py evaluate
   It writes data/processed/baseline_tfidf_metrics.csv and baseline_tfidf_tests.csv,
   with Wilson CIs and exact McNemar tests against both LLM prompts of the main run.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_dataset  # noqa: E402
import process_data  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = PROJECT_ROOT / "data/sample/emails_eval.csv"
SAMPLE_META = PROJECT_ROOT / "data/sample/emails_eval.meta.json"
PREDICTIONS = PROJECT_ROOT / "data/processed/baseline_tfidf_predictions.csv"
MAIN_RAW = PROJECT_ROOT / "data/raw/test_run.jsonl"
NAME = "tfidf_lr"

# Fixed before looking at any test result.
TFIDF = {"ngram_range": (1, 2), "min_df": 2, "max_features": 50000, "sublinear_tf": True}
LOGREG = {"C": 1.0, "class_weight": "balanced", "max_iter": 2000}


def train(input_path: Path) -> int:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    meta = json.loads(SAMPLE_META.read_text())
    digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
    if digest != meta["source_sha256"]:
        print(f"Dataset hash {digest} differs from the one used for the sample ({meta['source_sha256']}).", file=sys.stderr)
        return 1

    frame = pd.read_csv(input_path)
    text_col = prepare_dataset.find_column(frame.columns, prepare_dataset.TEXT_COLUMNS, "email text")
    label_col = prepare_dataset.find_column(frame.columns, prepare_dataset.LABEL_COLUMNS, "label")
    stats: dict = {}
    data = prepare_dataset.clean_emails(frame, text_col, label_col, meta["min_chars"], stats)

    # The same draw as prepare_dataset.build_sample, so we know which originals are in the test set.
    test_rows = data.groupby("label", group_keys=False).sample(n=meta["per_class"], random_state=meta["seed"])
    max_chars = meta["max_chars"]
    sample = pd.read_csv(SAMPLE)
    if set(test_rows["email_text"].str.slice(0, max_chars)) != set(sample["email_text"]):
        print("Could not match the evaluation sample to the dataset; nothing written.", file=sys.stderr)
        return 1

    train_rows = data.drop(index=test_rows.index)
    train_text = train_rows["email_text"].str.slice(0, max_chars)
    overlap = set(train_text) & set(sample["email_text"])
    vectorizer = TfidfVectorizer(**TFIDF)
    features = vectorizer.fit_transform(train_text)
    model = LogisticRegression(**LOGREG)
    model.fit(features, (train_rows["label"] == "phishing").astype(int))

    probability = model.predict_proba(vectorizer.transform(sample["email_text"]))[:, 1]
    out = pd.DataFrame({
        "id": sample["id"],
        "true_label": sample["label"],
        "predicted_label": ["phishing" if p >= 0.5 else "legitimate" for p in probability],
        "phishing_probability": probability.round(6),
    })
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(PREDICTIONS, index=False)
    info = {
        "train_emails": int(len(train_rows)),
        "train_per_class": {k: int(v) for k, v in train_rows["label"].value_counts().items()},
        "test_emails": int(len(out)),
        "train_texts_identical_to_a_test_text_after_truncation": len(overlap),
        "tfidf": {k: list(v) if isinstance(v, tuple) else v for k, v in TFIDF.items()},
        "logistic_regression": LOGREG,
        "dataset_sha256": digest,
    }
    PREDICTIONS.with_suffix(".meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"Predictions saved to: {PREDICTIONS}")
    return 0


def evaluate() -> int:
    predictions = pd.read_csv(PREDICTIONS).assign(condition=NAME)
    main = process_data.load_raw(MAIN_RAW)
    main, _ = process_data.split_warmup(main)
    frame = pd.concat([main[["id", "condition", "true_label", "predicted_label"]],
                       predictions[["id", "condition", "true_label", "predicted_label"]]], ignore_index=True)

    metrics = process_data.classification_metrics(frame, ["basic", "structured", NAME])
    metrics.to_csv(PROJECT_ROOT / "data/processed/baseline_tfidf_metrics.csv", index=False)

    frame = frame.assign(correct=(frame["predicted_label"] == "phishing") == (frame["true_label"] == "phishing"))
    correct = frame.pivot(index="id", columns="condition", values="correct")
    labels = predictions.set_index("id")["true_label"].loc[correct.index]
    subsets = {"phishing_detection_rate": labels == "phishing", "false_positive_rate": labels == "legitimate",
               "accuracy": labels == labels}
    rows = []
    for other in ["basic", "structured"]:
        for metric, mask in subsets.items():
            part = correct[mask]
            b = int((part[NAME] & ~part[other]).sum())
            c = int((~part[NAME] & part[other]).sum())
            rows.append({"first": NAME, "second": other, "metric": metric, "first_only": b, "second_only": c,
                         "p_value": process_data.mcnemar_exact(b, c)})
    tests = pd.DataFrame(rows)
    tests.to_csv(PROJECT_ROOT / "data/processed/baseline_tfidf_tests.csv", index=False)
    print(metrics[["condition", "metric", "value", "ci_low", "ci_high"]].to_string(index=False))
    print(tests.to_string(index=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    train_parser = sub.add_parser("train", help="Train on the dataset and save predictions for the 400 emails")
    train_parser.add_argument("--input", default="data/external/Phishing_Email.csv")
    sub.add_parser("evaluate", help="Metrics and McNemar tests from the saved predictions")
    args = parser.parse_args()
    if args.step == "train":
        return train(prepare_dataset.resolve_path(args.input))
    return evaluate()


if __name__ == "__main__":
    sys.exit(main())
