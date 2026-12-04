"""Baselines and neural network architectures.

Owner: Model Architect.

Model A: custom CNN trained from scratch.
Model B: VGG16 (ImageNet weights) with a frozen base and a new classifier on top.
Model C: Model B with the last VGG16 block unfrozen and trained with a small learning rate.
"""
import tensorflow as tf
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

layers = tf.keras.layers


def majority_baseline():
    """Trivial baseline: always predicts the most common training class (PNEUMONIA)."""
    return DummyClassifier(strategy="most_frequent")


def logistic_baseline(C=0.01, class_weight="balanced", seed=42):
    """Simple learned baseline: logistic regression on flattened 64x64 grayscale pixels.

    The StandardScaler is inside the pipeline, so it is fitted on the training images only.
    A small C (strong L2) because we have about as many pixels as training images.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight=class_weight, max_iter=3000, random_state=seed),
    )


def build_custom_cnn(img_size=224, base_filters=32, dropout=0.5, activation="relu",
                     batch_norm=False, initializer="he_normal"):
    """Model A: 4 conv blocks (conv 3x3 + max pool), global average pooling, small dense head.

    Filters double every block (32, 64, 128, 128) while the image gets 2x smaller, so the
    cost per block stays about the same. 3x3 kernels with 'same' padding keep the size until
    the pooling. Global average pooling instead of Flatten keeps the dense layer small
    (128 x 64 weights instead of 14 x 14 x 128 x 64). The arguments are there for the ablations.
    """
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="image")
    x = inputs
    for i, filters in enumerate([base_filters, base_filters * 2, base_filters * 4, base_filters * 4], start=1):
        x = layers.Conv2D(filters, 3, padding="same", kernel_initializer=initializer, name=f"conv{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.Activation(activation, name=f"act{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    x = layers.Dense(64, activation=activation, kernel_initializer=initializer, name="dense")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)  # P(pneumonia)
    return tf.keras.Model(inputs, outputs, name="model_A_custom_cnn")


def build_vgg16_frozen(img_size=224, dropout=0.5, weights="imagenet"):
    """Model B: VGG16 convolutional base (frozen) + GAP + Dense(128) + sigmoid output.

    Our pipeline gives pixels in [0, 1]. VGG16 was trained on 0-255 images in BGR order with
    the ImageNet mean removed, so we undo our /255 and apply the same VGG16 preprocessing
    inside the model. That way predict.py does not need to know which model it is using.
    """
    base = tf.keras.applications.VGG16(include_top=False, weights=weights, input_shape=(img_size, img_size, 3))
    base.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="image")
    x = layers.Rescaling(255.0, name="to_0_255")(inputs)
    x = tf.keras.applications.vgg16.preprocess_input(x)
    x = base(x, training=False)  # training=False keeps the base in inference mode even when fine-tuning
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    return tf.keras.Model(inputs, outputs, name="model_B_vgg16_frozen")


def unfreeze_last_block(model, block="block5"):
    """Model C: unfreeze only the last VGG16 conv block. Must be compiled again after this, with a small learning rate."""
    base = model.get_layer("vgg16")
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith(block)
    return model


def build_model(cfg):
    """Build the model named in the config (custom_cnn, vgg16_frozen or vgg16_finetune)."""
    if cfg["model"] == "custom_cnn":
        return build_custom_cnn(cfg["img_size"], cfg.get("base_filters", 32), cfg.get("dropout", 0.5),
                                cfg.get("activation", "relu"), cfg.get("batch_norm", False),
                                cfg.get("initializer", "he_normal"))
    if cfg["model"] in ("vgg16_frozen", "vgg16_finetune"):
        return build_vgg16_frozen(cfg["img_size"], cfg.get("dropout", 0.5), cfg.get("pretrained_weights", "imagenet"))
    raise ValueError(f"unknown model: {cfg['model']}")
