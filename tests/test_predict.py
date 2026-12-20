"""Checks for src/predict.py. Run from the repo root: python -m pytest tests

They use a tiny model made here, so they don't need the 111 MB final model file.
"""
import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src.predict import THRESHOLD, load_model, predict_image


def tiny_model(path, bias):
    """32 x 32 model whose output is sigmoid(sum of the 3 channel means + bias), saved to path."""
    inputs = tf.keras.Input((32, 32, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.layers[-1].set_weights([np.ones((3, 1)), np.array([bias])])
    model.save(path)
    return path


def test_probability_and_label(tmp_path):
    model = load_model(tiny_model(tmp_path / "tiny.keras", bias=-4.0))
    Image.new("L", (300, 200), 255).save(tmp_path / "white.jpeg")
    Image.new("L", (300, 200), 0).save(tmp_path / "black.png")

    prob, label = predict_image(model, tmp_path / "white.jpeg")
    # load_image scales to [0, 1]: a white image gives 1 + 1 + 1 - 4 = -1, so sigmoid(-1) = 0.269
    assert prob == pytest.approx(1 / (1 + np.exp(1)), abs=1e-3)
    assert label == "PNEUMONIA"  # 0.269 >= 0.065

    prob, label = predict_image(model, tmp_path / "black.png")
    assert prob == pytest.approx(1 / (1 + np.exp(4)), abs=1e-3)  # sigmoid(-4) = 0.018
    assert label == "NORMAL"  # 0.018 < 0.065


def test_threshold_is_the_one_chosen_on_validation():
    assert THRESHOLD == 0.065


def test_missing_model_and_wrong_file_type(tmp_path):
    with pytest.raises(FileNotFoundError, match="models/README.md"):
        load_model(tmp_path / "no_such_model.keras")
    model = load_model(tiny_model(tmp_path / "tiny.keras", bias=0.0))
    (tmp_path / "notes.txt").write_text("not an image")
    with pytest.raises(ValueError):
        predict_image(model, tmp_path / "notes.txt")
