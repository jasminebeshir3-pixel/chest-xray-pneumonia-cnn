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
