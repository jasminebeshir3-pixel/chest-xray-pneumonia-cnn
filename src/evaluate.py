"""Metrics and plots for evaluating any model (baselines and CNNs).

Owner: Evaluation and Deployment Engineer.

Usage (from the repo root), after the models are trained and saved:
    python -m src.evaluate models/checkpoints/model_a_seed42.keras models/checkpoints/model_b_seed42.keras

Uses the validation set. --split test is only for the final model, once, at the very end.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, roc_auc_score, roc_curve)

CLASSES = ["NORMAL", "PNEUMONIA"]


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Every number we report for one model on one split. y_prob is the predicted probability of PNEUMONIA."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall_pneumonia": report["PNEUMONIA"]["recall"],
        "precision_pneumonia": report["PNEUMONIA"]["precision"],
        "f1_pneumonia": report["PNEUMONIA"]["f1-score"],
        "recall_normal": report["NORMAL"]["recall"],
        "precision_normal": report["NORMAL"]["precision"],
        "f1_normal": report["NORMAL"]["f1-score"],
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def plot_confusion(y_true, y_prob, title, ax, threshold=0.5):
    """Draw the confusion matrix (rows = true class, columns = predicted class) on the given axis."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=[0, 1], display_labels=CLASSES,
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title)


def plot_roc(curves, ax):
    """Draw ROC curves. curves is a dict: model name -> (y_true, y_prob)."""
    for name, (y_true, y_prob) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_true, y_prob):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="random guess")
    ax.set_xlabel("False positive rate (1 - recall NORMAL)")
    ax.set_ylabel("True positive rate (recall PNEUMONIA)")
    ax.legend(loc="lower right")


def main():
    """Evaluate saved .keras models on one split: metrics table, one confusion matrix per model and one ROC plot."""
    import pandas as pd
    import tensorflow as tf

    from src.data import load_split, make_dataset

    parser = argparse.ArgumentParser(description="Evaluate saved models with the same metrics as the baselines.")
    parser.add_argument("models", nargs="+", help="saved model files, e.g. models/checkpoints/model_a_seed42.keras")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="test only once, for the final model")
    parser.add_argument("--out", default="experiments/evaluation")
    args = parser.parse_args()

    part = load_split()
    part = part[part["split"] == args.split]
    y_true = part["label"].to_numpy()
    ds = make_dataset(part)  # same preprocessing as training, no shuffle, no augmentation
    Path(args.out).mkdir(parents=True, exist_ok=True)

    results, curves = {}, {}
    fig, axes = plt.subplots(1, len(args.models), figsize=(5 * len(args.models), 4.5), squeeze=False)
    for ax, path in zip(axes[0], args.models):
        name = Path(path).stem
        y_prob = tf.keras.models.load_model(path).predict(ds, verbose=0).ravel()
        results[name] = compute_metrics(y_true, y_prob)
        curves[name] = (y_true, y_prob)
        plot_confusion(y_true, y_prob, f"{name} ({args.split})", ax)
    fig.tight_layout()
    fig.savefig(f"{args.out}/confusion_{args.split}.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 5))
    plot_roc(curves, ax)
    ax.set_title(f"ROC on the {args.split} set")
    fig.tight_layout()
    fig.savefig(f"{args.out}/roc_{args.split}.png", dpi=120)

    table = pd.DataFrame(results).T.round(3)
    table.to_csv(f"{args.out}/metrics_{args.split}.csv")
    print(table[["accuracy", "recall_pneumonia", "recall_normal", "precision_pneumonia", "macro_f1", "roc_auc"]])
    print("saved plots and metrics in", args.out)


if __name__ == "__main__":
    main()
