# Architectures, hand parameter counts and design choices

Drawings of every model with the output shape of each layer: `report/figures/model_a.png`, `model_b.png`, `model_c.png` and `vgg16_base.png` (made by `python -m src.check_params`).

Formulas from the spec:

- Conv2D: (F x F x C_in + 1) x filters (the +1 is the bias of each filter)
- Dense: inputs x units + units
- Pooling, activation, dropout and global average pooling have no parameters.

Input is always 224 x 224 x 3.

## Model A, custom CNN (base_filters = 32)

| Layer | Output shape | Hand count | Working |
|-------|--------------|-----------:|---------|
| image (Input) | 224 x 224 x 3 | 0 | |
| conv1 (Conv2D 32, 3x3, same) | 224 x 224 x 32 | 896 | (3x3x3 + 1) x 32 = 28 x 32 |
| act1 (ReLU) | 224 x 224 x 32 | 0 | |
| pool1 (MaxPool 2x2) | 112 x 112 x 32 | 0 | size halves |
| conv2 (Conv2D 64) | 112 x 112 x 64 | 18,496 | (3x3x32 + 1) x 64 = 289 x 64 |
| pool2 | 56 x 56 x 64 | 0 | |
| conv3 (Conv2D 128) | 56 x 56 x 128 | 73,856 | (3x3x64 + 1) x 128 = 577 x 128 |
| pool3 | 28 x 28 x 128 | 0 | |
| conv4 (Conv2D 128) | 28 x 28 x 128 | 147,584 | (3x3x128 + 1) x 128 = 1153 x 128 |
| pool4 | 14 x 14 x 128 | 0 | |
| gap (GlobalAveragePooling2D) | 128 | 0 | one average per channel |
| dropout (0.5) | 128 | 0 | |
| dense (Dense 64, ReLU) | 64 | 8,256 | 128 x 64 + 64 |
| output (Dense 1, sigmoid) | 1 | 65 | 64 x 1 + 1 |
| **Total** | | **249,153** | all trainable |

With `batch_norm: true` each BatchNormalization layer adds 4 x filters (gamma and beta are trained, moving mean and variance are not): 4 x (32 + 64 + 128 + 128) = 1,408 more, so 250,561 in total (704 of them non-trainable).

If we had used Flatten instead of global average pooling, the dense layer alone would have 14 x 14 x 128 x 64 + 64 = 1,605,696 parameters, more than 6 times the whole model. That is the reason for GAP.

## Model B, VGG16 frozen base + new head

VGG16 convolutional base (include_top = False), every conv is 3x3 with same padding:

| Block | Layers | Output shape | Hand count |
|-------|--------|--------------|-----------:|
| block1 | conv 64: (3x3x3+1) x 64 = 1,792 ; conv 64: (3x3x64+1) x 64 = 36,928 ; pool | 112 x 112 x 64 | 38,720 |
| block2 | conv 128: (3x3x64+1) x 128 = 73,856 ; conv 128: (3x3x128+1) x 128 = 147,584 ; pool | 56 x 56 x 128 | 221,440 |
| block3 | conv 256: (3x3x128+1) x 256 = 295,168 ; 2 x conv 256: (3x3x256+1) x 256 = 590,080 ; pool | 28 x 28 x 256 | 1,475,328 |
| block4 | conv 512: (3x3x256+1) x 512 = 1,180,160 ; 2 x conv 512: (3x3x512+1) x 512 = 2,359,808 ; pool | 14 x 14 x 512 | 5,899,776 |
| block5 | 3 x conv 512: (3x3x512+1) x 512 = 2,359,808 ; pool | 7 x 7 x 512 | 7,079,424 |
| **VGG16 base** | | 7 x 7 x 512 | **14,714,688** (frozen) |

New head:

| Layer | Output shape | Hand count |
|-------|--------------|-----------:|
| to_0_255 (Rescaling) + VGG16 preprocessing | 224 x 224 x 3 | 0 |
| gap | 512 | 0 |
| dropout (0.5) | 512 | 0 |
| dense (Dense 128, ReLU) | 128 | 512 x 128 + 128 = 65,664 |
| output (Dense 1, sigmoid) | 1 | 128 x 1 + 1 = 129 |
| **Head (trainable)** | | **65,793** |

Model B total = 14,714,688 + 65,793 = **14,780,481**, of which only 65,793 are trainable.

## Model C, fine-tuned VGG16

Same layers as Model B. Only the trainable part changes: block5 (7,079,424) is unfrozen, so trainable = 7,079,424 + 65,793 = **7,145,217** and non-trainable = 14,780,481 - 7,145,217 = 7,635,264 (blocks 1 to 4).

## Check against model.summary()

`python -m src.check_params` builds the three models, prints `model.summary()`, compares every hand count above with Keras' own count (all match) and saves the drawings.

## Why these choices

| Choice | Models | Why |
|--------|--------|-----|
| Output: 1 unit with sigmoid | A, B, C | two classes, so one probability of PNEUMONIA is enough |
| Loss: binary cross-entropy | A, B, C | it is the right loss for a sigmoid output (the negative log-likelihood of a yes/no label) |
| Class weights in the loss (NORMAL 1.84, PNEUMONIA 0.69) | A, B, C | the data is 2.7 : 1, without weights the model can ignore NORMAL and still get a low loss |
| ReLU in hidden layers | A, B, C | no vanishing gradient for positive inputs and cheap to compute; tanh is tried as an ablation |
| He normal initialization | A | made for ReLU, it keeps the size of the activations about the same from layer to layer; Glorot goes with tanh in the ablation |
| 3 x 3 kernels | A | the smallest kernel that sees a pixel and its neighbours; two 3 x 3 layers see as far as one 5 x 5 with fewer weights (VGG16 uses 3 x 3 too) |
| `same` padding | A | keeps the size until the pooling, so every block halves the image exactly (224, 112, 56, 28, 14) and the lung borders at the image edge are not lost |
| Max pooling 2 x 2 | A | halves height and width so the next conv sees a bigger part of the X-ray, and keeps the strongest response (for example a white opacity) in each window |
| Filters 32, 64, 128, 128 | A | double the filters while the image gets smaller so each block costs about the same; we stop at 128 to keep the model small (249,153 parameters for about 4,000 training images) |
| Global average pooling instead of Flatten | A, B, C | one number per channel; the dense layer has 128 x 64 weights instead of 1.6 million, which means much less overfitting |
| Dense 64 (A) / 128 (B, C) | A, B, C | a small head is enough to combine 128 (A) or 512 (VGG16) features into one decision; bigger heads overfit with this amount of data |
| Dropout 0.5 before the head | A, B, C | regularization: half of the features are dropped at random in every training step, so the head can't depend on a few of them |
| Early stopping on val_loss, restore best weights | A, B, C | training stops when the validation loss stops improving (patience 5 for A, 4 for B and C), and we keep the best epoch, not the last |
| VGG16 with ImageNet weights | B, C | allowed by the spec; the early layers already detect edges and textures, which are useful for X-rays too |
| Frozen base | B | only 65,793 weights are trained, which is safe with 4,000 images and fast |
| Unfreeze only block5, learning rate 1e-5 | C | block5 has the most task-specific features; a 100 times smaller learning rate adjusts them without destroying what ImageNet taught; blocks 1 to 4 (general edges) stay frozen |
| Adam, learning rate 1e-3 to start | A, B, C | a safe default for the first runs; the final optimizer is chosen from the SGD / SGD with momentum / Adam comparison (`experiments/STUDIES.md`) |
| Batch normalization off by default | A | the model is small and trains without it; it is tested as an ablation (`--set batch_norm=true`) |
