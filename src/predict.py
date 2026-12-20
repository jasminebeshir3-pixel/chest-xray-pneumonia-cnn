"""Inference on raw chest X-ray files with the final model.

Owner: Evaluation and Deployment Engineer.

Usage (from the repo root):
    python -m src.predict path/to/xray1.jpeg path/to/xray2.png
    python -m src.predict --model some/other/model.keras path/to/xray.jpeg

The model file is not in git (see models/README.md). By default it is read from
models/checkpoints/model_c_seed42.keras, the same place train2.py saves it.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import CLASSES, IMG_EXTS, load_image

DEFAULT_MODEL = Path(__file__).parents[1] / "models" / "checkpoints" / "model_c_seed42.keras"
# Chosen on the validation set: the highest threshold with pneumonia recall >= 0.98
# (pick_threshold in src/evaluate.py, see experiments/evaluation/error_analysis.md).
THRESHOLD = 0.065


def load_model(path=DEFAULT_MODEL):
    """Load a saved .keras model, with a clear message if the file is missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"model file not found: {path}. It is not in git, see models/README.md to get it.")
    return tf.keras.models.load_model(path)


def predict_image(model, path, threshold=THRESHOLD):
    """Return (probability of pneumonia, label) for one image file.

    The image goes through load_image from src/data.py, the same function used in training,
    so the preprocessing is never written twice. The image size comes from the model itself.
    """
    if Path(path).suffix.lower() not in IMG_EXTS:
        raise ValueError(f"{path}: only {', '.join(sorted(IMG_EXTS))} files are supported")
    x = load_image(str(path), model.input_shape[1])[tf.newaxis]  # a batch of one image
    prob = float(model(x, training=False)[0, 0])
    return prob, CLASSES[int(prob >= threshold)]


def main():
    """Print the probability and the label for every image, plus the model size and the time per image."""
    parser = argparse.ArgumentParser(description="Predict NORMAL or PNEUMONIA for chest X-ray image files.")
    parser.add_argument("images", nargs="+", help=".jpeg, .jpg or .png files")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="saved .keras model (default: %(default)s)")
    args = parser.parse_args()

    model = load_model(args.model)
    size_mb = Path(args.model).stat().st_size / 2**20
    print(f"model: {args.model} ({size_mb:.0f} MB on disk), threshold {THRESHOLD}")
    predict_image(model, args.images[0])  # warm-up: the first call builds the graph, so it is not timed
    times = []
    for path in args.images:
        start = time.perf_counter()
        prob, label = predict_image(model, path)
        times.append(time.perf_counter() - start)
        print(f"{path}: P(pneumonia) = {prob:.3f} -> {label}")
    print(f"inference time: {1000 * np.mean(times):.0f} ms per image (reading, resizing and the model)")


if __name__ == "__main__":
    main()
