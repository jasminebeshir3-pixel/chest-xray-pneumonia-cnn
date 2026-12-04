"""One manual training step with tf.GradientTape on Model A, to show what model.fit does inside.

Owner: Model Architect.

Usage (from the repo root):
    python -m src.tape_step

We repeat the step 10 times on the same batch. The loss has to go down, if it doesn't,
the gradients or the update are wrong. It goes down with some up and down on the way,
because dropout drops different units at every step.
"""
import tensorflow as tf

from src.data import load_split, make_dataset
from src.models import build_custom_cnn
from src.train import set_seed


def train_step(model, optimizer, loss_fn, x, y):
    """Forward pass, loss, gradients, weight update. Returns the loss before the update."""
    with tf.GradientTape() as tape:
        y_prob = model(x, training=True)        # 1. forward pass (training=True turns dropout on)
        loss = loss_fn(y[:, None], y_prob)      # 2. loss, y is (batch,) and y_prob is (batch, 1)
    grads = tape.gradient(loss, model.trainable_variables)             # 3. dL/dw for every weight
    optimizer.apply_gradients(zip(grads, model.trainable_variables))   # 4. w = w - lr * (Adam step)
    return float(loss)


def main():
    """Run the manual step 10 times on one training batch and check that the loss went down."""
    set_seed(42)
    df = load_split("data/split.csv")
    x, y = next(iter(make_dataset(df[df["split"] == "train"], batch_size=32, shuffle=True)))

    model = build_custom_cnn()
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    loss_fn = tf.keras.losses.BinaryCrossentropy()

    losses = [train_step(model, optimizer, loss_fn, x, y) for _ in range(10)]
    for i, loss in enumerate(losses, start=1):
        print(f"step {i:2d}  loss = {loss:.4f}")
    assert losses[-1] < losses[0], "loss did not go down"
    print("loss went from", round(losses[0], 4), "to", round(losses[-1], 4))


if __name__ == "__main__":
    main()
