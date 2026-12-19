# Experiment plan (Phase 3 and 4)

All runs start from `configs/model_a.yaml` (the reference) and change **one** thing with `--set`.
Every run is added to `experiments/runs.csv` automatically, its curves go to `experiments/curves/` and its full config to `experiments/configs/`.
Models are picked on the validation set only. The test set is not used until the final model is chosen.

Run on Kaggle (GPU T4) from a notebook cell, for example `!python -m src.train2 --config configs/model_a.yaml --author lara`.

## Phase 3: three models training (owner in brackets)

| Run | Command |
|-----|---------|
| Model A (Lara, Baseline and Analysis) | `python -m src.train2 --config configs/model_a.yaml --author lara` |
| Model B (Jasmine, Model Architect) | `python -m src.train2 --config configs/model_b.yaml --author jasmine` |
| Model C (Jasmine, Model Architect) | `python -m src.train2 --config configs/model_c.yaml --author jasmine` |
| Param check (Jasmine) | `python -m src.check_params` |
| GradientTape step (Jasmine) | `python -m src.tape_step` |

## Phase 4: tuning, one factor at a time (Sarah, Experimentation Engineer)

| Study | Values | Command pattern |
|-------|--------|-----------------|
| Learning rate | 0.01, 0.001, 0.0001 | `--set lr=0.01 --run-id A_lr_0.01` |
| Batch size | 16, 32, 64 | `--set batch_size=16 --run-id A_bs_16` |
| Optimizer | sgd, sgd_momentum, adam | `--set optimizer=sgd --run-id A_opt_sgd` |
| Filters (architecture) | 16, 32, 64 | `--set base_filters=16 --run-id A_filters_16` |

## Phase 4: ablations (owner in brackets)

| Question | Runs |
|----------|------|
| Does augmentation help? (Youssef, Data Engineer) | `--set augment=false --run-id A_no_aug` vs reference |
| Do class weights help NORMAL / PNEUMONIA recall? (Youssef, Data Engineer) | `--set use_class_weights=false --run-id A_no_cw` vs reference |
| Does dropout help? (Jasmine, Model Architect) | `--set dropout=0 --run-id A_no_dropout` vs reference |
| ReLU vs tanh (Jasmine, Model Architect) | `--set activation=tanh initializer=glorot_uniform --run-id A_tanh` vs reference |
| Batch norm (Jasmine, Model Architect) | `--set batch_norm=true --run-id A_bn` vs reference |
| Frozen vs fine-tuned base (Jasmine, Model Architect) | Model B vs Model C |

## Evaluation (Maryam, Evaluation and Deployment Engineer)

Confusion matrix and ROC on the validation set for every model with `src/evaluate.py`, then the error analysis of at least 20 wrong predictions (including the image-shape shortcut found in the EDA).

## Final model (Amir, Tech Lead)

Best config on validation, 3 seeds: `--seed 1`, `--seed 2`, `--seed 3`, then mean and standard deviation of every metric.

## Phase 4 results (validation set, threshold 0.5)

All Phase 4 runs were trained on Youssef's laptop GPU (RTX 3050) through WSL. Numbers come from `experiments/runs.csv`.

### Reference run and data ablations (Youssef, Data Engineer)

The Phase 3 reference `model_a_seed42` was trained on the laptop CPU. The same config with the same seed gives slightly different numbers on a GPU, so the reference was trained again on the GPU (`A_ref_gpu`) and every Phase 4 Model A run is compared with it. The gap between the two reference runs (up to 3 points of per-class recall, 0.003 macro-F1) is what one run can move by chance, so smaller differences than that mean nothing.

| Run | Change | Recall PNEUMONIA | Recall NORMAL | Macro-F1 | ROC-AUC | Epochs |
|-----|--------|-----------------:|--------------:|---------:|--------:|-------:|
| model_a_seed42 | reference, laptop CPU (Phase 3) | 0.939 | 0.895 | 0.909 | 0.970 | 19 |
| A_ref_gpu | reference, laptop GPU | 0.928 | 0.928 | 0.912 | 0.975 | 23 |
| A_no_aug | `augment=false` | 0.947 | 0.937 | 0.931 | 0.988 | 20 |
| A_no_cw | `use_class_weights=false` | 0.970 | 0.903 | 0.939 | 0.983 | 30 |

**Augmentation.** Without augmentation Model A is better on every validation metric (macro-F1 0.931 vs 0.912, AUC 0.988 vs 0.975), more than the gap between the two reference runs. It also learns faster: with the best weights the training loss is 0.10 without augmentation and 0.18 with it, and the validation loss follows (0.13 vs 0.19), so there is no overfitting yet in 20 epochs.

But the image-shape check from the EDA shows where part of this gain comes from. An aspect-ratio cutoff learned on the training images (1.36) says which class an image looks like from its shape alone. Error rates on validation:

| Run | NORMAL, normal shape (199) | NORMAL, wide like pneumonia (38) | PNEUMONIA, pneumonia shape (467) | PNEUMONIA, square like normal (169) |
|-----|---:|---:|---:|---:|
| A_ref_gpu | 7.0% | 7.9% | 5.4% | 12.4% |
| A_no_aug | 3.0% | 23.7% | 3.0% | 11.8% |
| A_no_cw | 7.5% | 21.1% | 1.7% | 6.5% |

All three models fail more often on images with the shape of the other class, so all of them use the shape a bit. Without augmentation the wide NORMAL images are wrong 8 times as often as the other NORMAL images (9 of 38 vs 6 of 199), with augmentation almost the same (3 of 38 vs 14 of 199). Random zoom and shift change the framing of the image, which seems to make the shape a less useful clue. The validation and test sets come from the same hospital and have the same shortcut, so they reward it, but X-rays cropped in another way would not. 38 images is a small group, so this is a warning, not a proof. **We keep augmentation on** for the final model.

**Class weights.** Without class weights pneumonia recall goes up from 0.928 to 0.970 and NORMAL recall goes down from 0.928 to 0.903. The weights only move the balance between missed pneumonia and false alarms, the same thing we saw with the baselines (B1 vs B1b: pneumonia 0.948 vs 0.964, NORMAL 0.911 vs 0.848). The AUC, which does not depend on the threshold, barely changes (0.983 vs 0.975). Without weights the run never stopped early and used all 30 epochs. Since the decision threshold (Maryam) sets this balance on purpose, **we keep the class weights** so the runs stay comparable.

Shape check command (needs `src/evaluate.py` from Maryam's Phase 4 pull request): `python -m src.evaluate models/checkpoints/A_ref_gpu.keras models/checkpoints/A_no_aug.keras models/checkpoints/A_no_cw.keras --out experiments/evaluation/data_ablations`, results in `experiments/evaluation/data_ablations/`.

### Tuning Model A, one factor at a time (Sarah, Experimentation Engineer)

Each run changes one value of the reference `A_ref_gpu` (Adam, learning rate 0.001, batch size 32, base filters 32). A macro-F1 difference smaller than about 0.01 is inside the noise we measured between the two reference runs.

| Study | Run | Value | Recall PNEUMONIA | Recall NORMAL | Macro-F1 | ROC-AUC | Epochs | Minutes |
|-------|-----|-------|-----------------:|--------------:|---------:|--------:|-------:|--------:|
| Learning rate | A_lr_0.01 | 0.01 | 1.000 | 0.000 | 0.422 | 0.714 | 9 | 3.2 |
| | A_ref_gpu | 0.001 | 0.928 | 0.928 | 0.912 | 0.975 | 23 | 5.4 |
| | A_lr_0.0001 | 0.0001 | 0.915 | 0.861 | 0.877 | 0.951 | 13 | 3.9 |
| Batch size | A_bs_16 | 16 | 0.910 | 0.937 | 0.901 | 0.973 | 16 | 3.6 |
| | A_ref_gpu | 32 | 0.928 | 0.928 | 0.912 | 0.975 | 23 | 5.4 |
| | A_bs_64 | 64 | 0.912 | 0.949 | 0.907 | 0.977 | 30 | 6.6 |
| Optimizer | A_opt_sgd | SGD | 0.758 | 0.751 | 0.722 | 0.811 | 8 | 2.0 |
| | A_opt_sgd_momentum | SGD + momentum 0.9 | 0.840 | 0.878 | 0.826 | 0.922 | 30 | 6.3 |
| | A_ref_gpu | Adam | 0.928 | 0.928 | 0.912 | 0.975 | 23 | 5.4 |
| Filters | A_filters_16 | 16, 32, 64, 64 (64,737 params) | 0.929 | 0.861 | 0.889 | 0.959 | 12 | 2.0 |
| | A_ref_gpu | 32, 64, 128, 128 (249,153 params) | 0.928 | 0.928 | 0.912 | 0.975 | 23 | 5.4 |
| | A_filters_64 | 64, 128, 256, 256 (977,409 params) | 0.887 | 0.890 | 0.866 | 0.959 | 13 | 6.0 |

**Learning rate.** 0.01 is too big. After a few steps the model gives the same probability to every image (the training loss stays at 0.683, close to ln 2 = 0.693, the loss of a coin flip), so it answers PNEUMONIA for everything, exactly like the majority baseline. 0.0001 learns, but slowly: after 13 epochs the training loss is still 0.27 (the reference reaches 0.18), and the noisy validation loss made early stopping end the run. **We keep 0.001.**

**Batch size.** 16, 32 and 64 are within 0.011 macro-F1 of each other, about the noise between two runs of the same config. Batch 64 never stopped early: it makes half as many weight updates per epoch, so it needs more epochs. No clear winner, **we keep 32**.

**Optimizer.** The spec asks us to pick the optimizer from evidence. With the same learning rate 0.001, plain SGD hardly learns (loss 0.686, AUC 0.811 when early stopping ended it after 8 epochs). Momentum helps a lot (AUC 0.922) but was still improving at epoch 30. Adam reaches AUC 0.975 in 23 epochs, because it adapts the step size for every weight. **Adam is the choice.** SGD with momentum might catch up with a higher learning rate or more epochs, but that is two factors at once, which this study does not do.

**Filters.** Half the filters (4 times fewer parameters) loses 0.023 macro-F1, double the filters (4 times more) loses 0.046. The bigger network stopped after 13 epochs with a higher validation loss (0.259 vs 0.192): with only 4,077 training images more filters do not help. **We keep 32.**

No tuning change beats the reference by more than the noise, so Model A keeps its settings. The only changes that did better were the data ablations above.

### Model A ablations and frozen vs fine-tuned VGG16 (Jasmine, Model Architect)

| Run | Change | Recall PNEUMONIA | Recall NORMAL | Macro-F1 | ROC-AUC | Epochs | Train / val loss |
|-----|--------|-----------------:|--------------:|---------:|--------:|-------:|-----------------:|
| A_ref_gpu | reference: dropout 0.5, ReLU + He, no batch norm | 0.928 | 0.928 | 0.912 | 0.975 | 23 | 0.18 / 0.19 |
| A_no_dropout | `dropout=0` | 0.932 | 0.911 | 0.910 | 0.974 | 25 | 0.17 / 0.19 |
| A_tanh | `activation=tanh initializer=glorot_uniform` | 0.833 | 0.916 | 0.834 | 0.940 | 12 | 0.32 / 0.32 |
| A_bn | `batch_norm=true` | 0.981 | 0.464 | 0.756 | 0.954 | 8 | 0.35 / 0.35 |

**Dropout.** No difference (macro-F1 0.910 vs 0.912). Training and validation loss stay close with and without it, so Model A does not overfit in the first place: global average pooling keeps the dense part small (128 x 64 weights) and early stopping ends training before overfitting starts. Dropout costs nothing, so we keep it.

**tanh with Glorot initialization.** Clearly worse (macro-F1 0.834, AUC 0.940). tanh squashes every output into [-1, 1] and its gradient becomes very small when a unit saturates, so the network learns slower. Early stopping ended the run after 12 epochs with the training loss still at 0.32. **ReLU with He initialization stays.**

**Batch norm.** The validation loss jumps between about 0.35 and 2.3 from one epoch to the next, while the training loss goes down smoothly. During training batch norm normalizes with the mean and variance of the current batch, but at prediction time it uses running averages, and these lag behind the weights that are still changing fast, so the validation predictions swing. The best epoch (3) calls most images PNEUMONIA (NORMAL recall 0.464). It might work with a smaller learning rate or more epochs, but in our setup it hurts, so **no batch norm**.

**Frozen vs fine-tuned base (Model B vs Model C, the Phase 3 runs).**

| Model | Trainable params | Recall PNEUMONIA | Recall NORMAL | Macro-F1 | ROC-AUC | Missed / false alarms | Minutes |
|-------|-----------------:|-----------------:|--------------:|---------:|--------:|----------------------:|--------:|
| B, VGG16 frozen | 65,793 | 0.921 | 0.966 | 0.920 | 0.984 | 50 / 8 | 9.4 |
| C, block5 fine-tuned | 7,145,217 | 0.948 | 0.987 | 0.950 | 0.993 | 33 / 3 | 16.8 |

Fine-tuning block5 adds 0.030 macro-F1 and 0.009 AUC, catches 17 more pneumonia cases and gives 5 fewer false alarms out of 237. The last VGG16 block learned features for ImageNet objects (dogs, cars), and training it again with a 100 times smaller learning rate (0.00001) adjusts those features to X-ray patterns without destroying them. It costs about twice the training time and the learning curve shows the start of overfitting after epoch 17, which early stopping with restored weights handles. **Fine-tuning is worth it, Model C is the final architecture.**

### Final model: Model C with three seeds (Amir, Tech Lead)

Model C is the best model on validation (best Phase 4 Model A run: macro-F1 0.939, Model C: 0.950). It was trained again with seeds 1, 2 and 3, nothing else changed, on the laptop GPU:
`python -m src.train2 --config configs/model_c.yaml --seed 1 --author amir` (then `--seed 2`, `--seed 3`).

| Run | Accuracy | Recall PNEUMONIA | Recall NORMAL | Precision PNEUMONIA | Macro-F1 | ROC-AUC | Epochs | Minutes |
|-----|---------:|-----------------:|--------------:|--------------------:|---------:|--------:|-------:|--------:|
| model_c_seed1 | 0.952 | 0.936 | 0.996 | 0.998 | 0.942 | 0.994 | 19 | 12.4 |
| model_c_seed2 | 0.934 | 0.910 | 0.996 | 0.998 | 0.921 | 0.989 | 16 | 10.3 |
| model_c_seed3 | 0.956 | 0.942 | 0.996 | 0.998 | 0.947 | 0.995 | 18 | 12.5 |
| **mean ± std, 3 seeds** | **0.947 ± 0.012** | **0.929 ± 0.017** | **0.996 ± 0.000** | **0.998 ± 0.000** | **0.937 ± 0.014** | **0.993 ± 0.003** | 17.7 ± 1.5 | 11.7 ± 1.2 |
| model_c_seed42 (Phase 3, the final model) | 0.959 | 0.948 | 0.987 | 0.995 | 0.950 | 0.993 | 20 | 16.8 |

The std is the sample standard deviation (divided by n - 1 = 2), what pandas `.std()` gives.

- **The ranking is very stable:** AUC 0.993 ± 0.003, every seed above the logistic regression baseline (0.979). All three seeds make exactly 1 false alarm out of 237 normal X-rays.
- **What moves is pneumonia recall at threshold 0.5** (0.910 to 0.942), because each seed puts its probabilities a little differently around 0.5. Seed 2 even has macro-F1 0.921 at 0.5, just under B1's 0.923, while its AUC (0.989) is far above B1. This is one more reason to choose the threshold on validation for the model we actually use (Maryam's section).
- **Seed 42 is not a lucky run:** its macro-F1 (0.950) is within one std of the 3-seed mean and its AUC equals the mean. We keep seed 42 as the final model because it was chosen before the seed runs; picking the best of four seeds on validation would be choosing on noise.
- Every run took under 13 minutes on the laptop GPU, well under the spec's 30 minutes.

### Threshold, test set and error analysis (Maryam, Evaluation and Deployment Engineer)

Full write-up: `experiments/evaluation/error_analysis.md`. In short:

- Threshold chosen on validation: the highest one with pneumonia recall at least 0.98, which is **0.065** for Model C.
- Test set, used once: Model C (seed 42) at 0.065 has pneumonia recall **0.992**, NORMAL recall **0.932**, macro-F1 **0.969**, AUC **0.997** (5 missed pneumonia, 16 false alarms out of 874 images). B1 at its own validation threshold: 0.984 / 0.848 / 0.931 / 0.981.
- The 21 wrong predictions fall into: subtle (mostly viral) pneumonia 5, hazy or bright lungs 3, unusual framing 3, wires or electrodes 2, no visible problem just above the low threshold 8.
- Image-shape shortcut: wide NORMAL images get a false alarm 4 times as often as normal-shaped ones (17.8% vs 4.2%), so the model still uses the image shape a bit.
