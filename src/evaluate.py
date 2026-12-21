"""Evaluate predicted 2-year and 5-year breast cancer risks.

The script compares a prediction table with a label table and reports the
AUC for each horizon and their mean, the challenge score.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


HORIZONS = ["2y", "5y"]


def compute_auc(table, horizon):
    """Return the AUC at one horizon and the number of positive exams."""
    labels = table[f"label_{horizon}"]
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels):
        raise SystemExit(f"The AUC for {horizon} needs positive and negative exams.")
    return roc_auc_score(labels, table[f"risk_{horizon}"]), positives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Output of predict.py"
    )
    parser.add_argument("--labels", type=Path, required=True, help="Label table (CSV)")
    parser.add_argument(
        "--fold", help="Evaluate only this part of the label table, for example test"
    )
    parser.add_argument("--output", type=Path, help="Optional JSON file for the metrics")
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions)
    labels = pd.read_csv(args.labels, dtype={"fold": str})
    if args.fold is not None:
        labels = labels[labels["fold"] == args.fold]

    # Evaluate the exams that have both a prediction and a label.
    table = labels.merge(predictions, on="exam_id")
    print(f"Exams with a label: {len(labels)}, with a prediction: {len(predictions)}")
    print(f"Exams evaluated: {len(table)}")

    metrics = {"exams": len(table)}
    for horizon in HORIZONS:
        auc, positives = compute_auc(table, horizon)
        metrics[f"positives_{horizon}"] = positives
        metrics[f"auc_{horizon}"] = auc
        print(f"AUC {horizon}: {auc:.3f} ({len(table)} exams, {positives} positive)")

    metrics["mean_auc"] = sum(metrics[f"auc_{horizon}"] for horizon in HORIZONS) / len(
        HORIZONS
    )
    print(f"Mean AUC (challenge score): {metrics['mean_auc']:.3f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"Wrote the metrics to {args.output}")


if __name__ == "__main__":
    main()
