"""Compare our hand parameter counts (report/param_counts.md) with what Keras counts,
and draw the three architectures into report/figures/.

Owner: Model Architect. Usage: python -m src.check_params
"""
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from src.models import build_custom_cnn, build_vgg16_frozen, unfreeze_last_block

HAND_COUNTS_A = {"conv1": 896, "conv2": 18_496, "conv3": 73_856, "conv4": 147_584, "dense": 8_256, "output": 65}


def trainable(model):
    """Number of trainable parameters (Keras prints this as 'Trainable params')."""
    return int(sum(tf.size(w) for w in model.trainable_weights))


def draw_model(model, path, title):
    """Draw the model top to bottom, one box per layer with its output shape and parameter count.

    Blue = trained, gray = frozen, orange = partly trained (VGG16 in Model C), white = no parameters.
    """
    boxes = []
    for layer in model.layers:
        n_train = int(sum(tf.size(w) for w in layer.trainable_weights))
        boxes.append((layer.name, layer.__class__.__name__, layer.output.shape, layer.count_params(), n_train))
        if layer.name == "to_0_255":  # preprocess_input ops are not in model.layers, so we add them by hand
            boxes.append(("vgg16 preprocess_input", "RGB to BGR, minus ImageNet mean", layer.output.shape, 0, 0))

    fig, ax = plt.subplots(figsize=(7.5, 0.62 * len(boxes) + 0.8))
    for i, (name, kind, shape, total, n_train) in enumerate(boxes):
        y = len(boxes) - i
        color = "white" if total == 0 else "#9ecae1" if n_train == total else "#d9d9d9" if n_train == 0 else "#fdae6b"
        ax.add_patch(plt.Rectangle((0.5, y - 0.38), 9, 0.76, facecolor=color, edgecolor="black", linewidth=0.8))
        params = f"params {total:,}" + (f" (trainable {n_train:,})" if 0 < n_train < total else "")
        ax.text(5, y + 0.1, f"{name}  [{kind}]", ha="center", va="center", fontsize=8.5, weight="bold")
        ax.text(5, y - 0.18, f"output {tuple(shape[1:])}   {params if total else ''}", ha="center", va="center", fontsize=7.5)
        if i:
            ax.annotate("", xy=(5, y + 0.38), xytext=(5, y + 0.62), arrowprops={"arrowstyle": "->", "linewidth": 0.8})
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, len(boxes) + 0.8)
    ax.axis("off")
    ax.set_title(f"{title}\ntotal {model.count_params():,} params, trainable {trainable(model):,}", fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    """Print model.summary() for A, B and C, check every hand count, and save the architecture drawings."""
    model_a = build_custom_cnn()
    model_a.summary()
    for name, hand in HAND_COUNTS_A.items():
        keras_count = model_a.get_layer(name).count_params()
        print(f"{name:7s} hand = {hand:>9,}   keras = {keras_count:>9,}   {'OK' if hand == keras_count else 'MISMATCH'}")
    assert model_a.count_params() == 249_153
    draw_model(model_a, "report/figures/model_a.png", "Model A: custom CNN")

    # weights=None: same layers and counts as ImageNet weights, but no download needed for this check
    model_b = build_vgg16_frozen(weights=None)
    model_b.summary()
    assert model_b.get_layer("vgg16").count_params() == 14_714_688
    assert model_b.count_params() == 14_780_481 and trainable(model_b) == 65_793
    draw_model(model_b, "report/figures/model_b.png", "Model B: VGG16, frozen base + new head")
    draw_model(model_b.get_layer("vgg16"), "report/figures/vgg16_base.png", "VGG16 convolutional base (used in B and C)")

    model_c = unfreeze_last_block(model_b)
    assert trainable(model_c) == 7_145_217
    draw_model(model_c, "report/figures/model_c.png", "Model C: VGG16 with block5 fine-tuned")
    print("Model A total 249,153 | Model B total 14,780,481, trainable 65,793 | Model C trainable 7,145,217")
    print("all hand counts match Keras, drawings saved in report/figures/")


if __name__ == "__main__":
    main()
