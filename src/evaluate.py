"""Metrics and plots for evaluating any model (baselines and CNNs).

Owner: Evaluation and Deployment Engineer.

Usage (from the repo root), after the models are trained and saved:
    python -m src.evaluate models/checkpoints/model_a_seed42.keras models/checkpoints/model_b_seed42.keras

Uses the validation set. --split test is only for the final model, once, at the very end:
    python -m src.evaluate models/checkpoints/model_c_seed42.keras --baselines --target-recall 0.98 --split test

--target-recall picks each model's threshold on the validation set (never on test), and for every
.keras model the wrong predictions are saved for the error analysis.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def pick_threshold(y_true, y_prob, target_recall=0.98):
    """Highest threshold that still gives at least target_recall on PNEUMONIA. Only call it on the validation set.

    A higher threshold means fewer false alarms, so we take the highest one that reaches the target.
    """
    _, tpr, thresholds = roc_curve(y_true, y_prob, drop_intermediate=False)
    return float(thresholds[np.argmax(tpr >= target_recall)])  # tpr only goes up, so this is the first one


def best_cutoff(values, labels):
    """Cutoff on one number (like the aspect ratio) that best separates the classes: max of recall PNEUMONIA + recall NORMAL - 1."""
    fpr, tpr, thresholds = roc_curve(labels, values)
    return float(thresholds[np.argmax(tpr - fpr)])


def image_size(path):
    """(width, height) of an image. PIL only reads the file header here, so this is fast."""
    from PIL import Image

    with Image.open(path) as img:
        return img.size


def add_image_shape(df, data_dir=None):
    """Add width, height and aspect (width / height) of the original image file to every row."""
    from src.data import find_data_dir

    root = find_data_dir(data_dir)
    width, height = np.array([image_size(root / p) for p in df["path"]]).T
    return df.assign(width=width, height=height, aspect=width / height)


def shape_like_other_class(df, aspect_cutoff):
    """True when the image has the shape of the other class: a wide NORMAL image or a square PNEUMONIA image.

    From the EDA: PNEUMONIA images are wider (aspect about 1.51 vs 1.25), and the resize to 224 x 224
    does not remove this. If a model used that shortcut, it would fail more on these images.
    """
    return (df["aspect"] > aspect_cutoff).to_numpy() == (df["label"] == 0).to_numpy()


def error_table(df, y_prob, threshold, aspect_cutoff, borderline=0.15):
    """Every wrong prediction with what we need to group it into a failure type.

    df needs the columns label, subtype and aspect (see add_image_shape).
    """
    y_prob = np.asarray(y_prob)
    wrong = (y_prob >= threshold).astype(int) != df["label"].to_numpy()
    table = df.assign(prob_pneumonia=y_prob, shape_like_other_class=shape_like_other_class(df, aspect_cutoff))[wrong]
    return table.assign(
        error=np.where(table["label"] == 1, "missed pneumonia", "false alarm"),
        confidence=np.where((table["prob_pneumonia"] - threshold).abs() < borderline, "borderline", "confident"),
    ).sort_values("prob_pneumonia")


def shortcut_check(df, y_prob, threshold, aspect_cutoff):
    """Error rate per class, for images with the shape of their own class and with the shape of the other class.

    If the model had learned the shape shortcut, the second error rate would be much higher than the first.
    """
    wrong = (np.asarray(y_prob) >= threshold).astype(int) != df["label"].to_numpy()
    other = shape_like_other_class(df, aspect_cutoff)
    table = pd.DataFrame({"class": np.array(CLASSES)[df["label"].to_numpy()],
                          "shape": np.where(other, "like the other class", "like its own class"), "wrong": wrong})
    return (table.groupby(["class", "shape"])["wrong"].agg(images="size", wrong="sum", error_rate="mean")
            .round(3).reset_index())


def plot_errors(errors, path, data_dir=None, n=48, cols=6):
    """Save a grid with the first n wrong predictions: true class, P(pneumonia) and the original size on each image."""
    from src.data import find_data_dir, load_image

    root = find_data_dir(data_dir)
    rows = errors.head(n)
    n_rows = max(1, int(np.ceil(len(rows) / cols)))
    fig, axes = plt.subplots(n_rows, cols, figsize=(2.4 * cols, 2.7 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), rows.iterrows()):
        ax.imshow(load_image(str(root / r["path"]), 224).numpy()[..., 0], cmap="gray")
        ax.set_title(f"true {CLASSES[int(r['label'])]} ({r['subtype']})\np = {r['prob_pneumonia']:.2f}, "
                     f"{r['width']}x{r['height']}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    """Evaluate saved models on one split: metrics table, confusion matrices, ROC plot and the wrong predictions."""
    import tensorflow as tf

    from src.data import load_arrays, load_split, make_dataset
    from src.models import logistic_baseline, majority_baseline

    parser = argparse.ArgumentParser(description="Evaluate saved models with the same metrics as the baselines.")
    parser.add_argument("models", nargs="*", help="saved model files, e.g. models/checkpoints/model_a_seed42.keras")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="test only once, for the final model")
    parser.add_argument("--baselines", action="store_true", help="also fit B0 and B1 on the training set and evaluate them")
    parser.add_argument("--target-recall", type=float, default=None,
                        help="pick each threshold on the validation set so PNEUMONIA recall is at least this (default: 0.5)")
    parser.add_argument("--out", default="experiments/evaluation")
    args = parser.parse_args()

    df = load_split()
    splits = sorted({"val", args.split})  # the threshold always comes from val
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in splits}
    probs = {}  # model name -> {split: P(pneumonia) per image}
    for path in args.models:
        model = tf.keras.models.load_model(path)
        # same preprocessing as training, no shuffle, no augmentation
        probs[Path(path).stem] = {s: model.predict(make_dataset(parts[s]), verbose=0).ravel() for s in splits}
    if args.baselines:
        X_train, y_train = load_arrays(df[df["split"] == "train"])
        X = {s: load_arrays(parts[s])[0] for s in splits}
        for name, model in [("B0_majority", majority_baseline()), ("B1_logreg", logistic_baseline())]:
            model.fit(X_train, y_train)
            probs[name] = {s: model.predict_proba(X[s])[:, 1] for s in splits}
    Path(args.out).mkdir(parents=True, exist_ok=True)

    part = parts[args.split]
    y_true = part["label"].to_numpy()
    if args.models:  # the shape cutoff is learned on the training images, like any other choice
        train = add_image_shape(df[df["split"] == "train"])
        aspect_cutoff = best_cutoff(train["aspect"], train["label"])
        part = add_image_shape(part)
        print(f"aspect cutoff from the training set: {aspect_cutoff:.3f}")

    results, curves = [], {}
    fig, axes = plt.subplots(1, len(probs), figsize=(5 * len(probs), 4.5), squeeze=False)
    for ax, (name, p) in zip(axes[0], probs.items()):
        y_val = parts["val"]["label"].to_numpy()
        t = pick_threshold(y_val, p["val"], args.target_recall) if args.target_recall else 0.5
        y_prob = p[args.split]
        for threshold in sorted({0.5, t}):  # with a chosen threshold, 0.5 is kept in the table to compare
            results.append({"model": name, "threshold": threshold, **compute_metrics(y_true, y_prob, threshold)})
        curves[name] = (y_true, y_prob)
        plot_confusion(y_true, y_prob, f"{name} ({args.split}, threshold {t:.2f})", ax, t)
        if name in [Path(m).stem for m in args.models]:
            errors = error_table(part, y_prob, t, aspect_cutoff)
            errors.to_csv(f"{args.out}/errors_{args.split}_{name}.csv", index=False)
            plot_errors(errors, f"{args.out}/errors_{args.split}_{name}.png")
            check = shortcut_check(part, y_prob, t, aspect_cutoff)
            check.to_csv(f"{args.out}/shortcut_{args.split}_{name}.csv", index=False)
            print(name, f"{len(errors)} wrong predictions\n", check)
    fig.tight_layout()
    fig.savefig(f"{args.out}/confusion_{args.split}.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 5))
    plot_roc(curves, ax)
    ax.set_title(f"ROC on the {args.split} set")
    fig.tight_layout()
    fig.savefig(f"{args.out}/roc_{args.split}.png", dpi=120)

    table = pd.DataFrame(results).set_index("model").round(3)
    table.to_csv(f"{args.out}/metrics_{args.split}.csv")
    print(table[["threshold", "accuracy", "recall_pneumonia", "recall_normal", "precision_pneumonia", "macro_f1",
                 "roc_auc"]].to_string())
    print("saved plots and metrics in", args.out)


if __name__ == "__main__":
    main()
