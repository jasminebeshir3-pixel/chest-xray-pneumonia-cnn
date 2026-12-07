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
