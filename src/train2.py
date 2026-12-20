"""Training entry point, callbacks, learning curves and the experiment log.

Owner: Experimentation Engineer (log, curves, studies) and Tech Lead (entry point).

Usage (from the repo root):
python -m src.train2 --config configs/model_a.yaml --author data_eng
python -m src.train2 --config configs/model_a.yaml --set lr=0.01 --run-id A_lr_0.01

--set changes one value of the config, which is how we do one-factor-at-a-time studies.
The final merged config of every run is saved in experiments/configs/<run_id>.yaml.
"""
import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
import yaml

METRICS = ["accuracy", "recall_pneumonia", "recall_normal", "precision_pneumonia", "macro_f1", "roc_auc"]
LOG_COLUMNS = (["run_id", "date", "author", "model", "hyperparams", "seed", "train_time_s", "params",
                "train_loss", "val_loss"]
               + [f"{split}_{m}" for split in ("train", "val") for m in METRICS]
               + ["notes"])


def set_seed(seed):
    """Fix the Python, NumPy and TensorFlow random seeds so a run can be repeated."""
    tf.keras.utils.set_random_seed(seed)


def log_run(row, log_path="experiments/runs.csv"):
    """Append one run to the experiment log CSV. The header is written the first time."""
    row = {"date": date.today().isoformat(), **row}
    if isinstance(row.get("hyperparams"), dict):
        row["hyperparams"] = json.dumps(row["hyperparams"])
    row = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
    path = Path(log_path)
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def load_config(path, overrides=()):
    """Read configs/base.yaml, then the experiment config on top, then the --set overrides."""
    with open(Path(path).parent / "base.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(path) as f:
        cfg.update(yaml.safe_load(f) or {})
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)  # so "0.01" becomes a float and "false" a bool
    return cfg


def make_optimizer(name, lr):
    """The three optimizers we compare: plain SGD, SGD with momentum, and Adam."""
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=lr)
    if name == "sgd_momentum":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    raise ValueError(f"unknown optimizer: {name}")


def compile_and_fit(model, train_ds, val_ds, optimizer, lr, epochs, patience, class_weight):
    """Compile with binary cross-entropy and train with early stopping on the validation loss."""
    model.compile(optimizer=make_optimizer(optimizer, lr), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")])
    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
                     callbacks=[early_stop], verbose=2)


def plot_curves(histories, title, path):
    """Plot training vs validation loss and recall. Several histories (frozen + fine-tune) are joined."""
    h = {k: sum((hist.history[k] for hist in histories), []) for k in histories[0].history}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["loss", "recall"]):
        ax.plot(h[metric], label="train")
        ax.plot(h[f"val_{metric}"], label="validation")
        if len(histories) > 1:
            ax.axvline(len(histories[0].history["loss"]) - 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set(xlabel="epoch", ylabel=metric, title=f"{title}: {metric}")
        ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    """Train one model from a config file, then log the run, save its learning curves, its config and the model."""
    # imported here so `from src.train import log_run` stays light
    from src.data import class_weights, load_split, make_dataset
    from src.evaluate import compute_metrics
    from src.models import build_model, unfreeze_last_block

    parser = argparse.ArgumentParser(description="Train one model from a config file and log the run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="override config values, e.g. --set lr=0.01 dropout=0")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--author", default="team")
    parser.add_argument("--limit", type=int, default=None, help="use only N images per split (smoke test)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    run_id = args.run_id or f"{Path(args.config).stem}_seed{cfg['seed']}"
    set_seed(cfg["seed"])

    df = load_split(cfg["split_csv"])
    train_df, val_df = df[df["split"] == "train"], df[df["split"] == "val"]
    if args.limit:
        train_df = train_df.sample(args.limit, random_state=cfg["seed"])
        val_df = val_df.sample(args.limit, random_state=cfg["seed"])
    train_ds = make_dataset(train_df, cfg["data_dir"], cfg["img_size"], cfg["batch_size"],
                            shuffle=True, augment=cfg["augment"], seed=cfg["seed"])
    train_eval_ds = make_dataset(train_df, cfg["data_dir"], cfg["img_size"], cfg["batch_size"])
    val_ds = make_dataset(val_df, cfg["data_dir"], cfg["img_size"], cfg["batch_size"])
    weights = class_weights(train_df["label"]) if cfg["use_class_weights"] else None

    model = build_model(cfg)
    start = time.time()
    histories = [compile_and_fit(model, train_ds, val_ds, cfg["optimizer"], cfg["lr"], cfg["epochs"],
                                 cfg["patience"], weights)]
    if cfg["model"] == "vgg16_finetune":
        unfreeze_last_block(model)
        histories.append(compile_and_fit(model, train_ds, val_ds, cfg["optimizer"], cfg["finetune_lr"],
                                         cfg["finetune_epochs"], cfg["patience"], weights))
    train_time = time.time() - start

    train_m = compute_metrics(train_df["label"].to_numpy(), model.predict(train_eval_ds, verbose=0).ravel())
    val_m = compute_metrics(val_df["label"].to_numpy(), model.predict(val_ds, verbose=0).ravel())
    train_loss = model.evaluate(train_eval_ds, verbose=0)[0]
    val_loss = model.evaluate(val_ds, verbose=0)[0]
    trainable = int(sum(tf.size(w) for w in model.trainable_weights))

    log_run({
        "run_id": run_id, "author": args.author, "model": cfg["model"],
        "hyperparams": {k: cfg[k] for k in ["optimizer", "lr", "batch_size", "dropout", "augment",
                                            "use_class_weights", "epochs", "base_filters", "activation",
                                            "batch_norm", "initializer", "finetune_lr"] if k in cfg},
        "seed": cfg["seed"], "train_time_s": train_time, "params": trainable,
        "train_loss": train_loss, "val_loss": val_loss,
        **{f"train_{k}": v for k, v in train_m.items()},
        **{f"val_{k}": v for k, v in val_m.items()},
        "notes": f"epochs run: {sum(len(h.history['loss']) for h in histories)}"
                 + (f", limit={args.limit}" if args.limit else ""),
    })
    plot_curves(histories, run_id, f"experiments/curves/{run_id}.png")
    Path("experiments/configs").mkdir(parents=True, exist_ok=True)
    with open(f"experiments/configs/{run_id}.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    Path("models/checkpoints").mkdir(parents=True, exist_ok=True)
    model.save(f"models/checkpoints/{run_id}.keras")
    print(run_id, {k: round(v, 3) for k, v in val_m.items()})


if __name__ == "__main__":
    main()
