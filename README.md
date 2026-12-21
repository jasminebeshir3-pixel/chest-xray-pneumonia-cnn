# Chest X-Ray Pneumonia Screening (AIE231)

[![tests](https://github.com/jasminebeshir3-pixel/chest-xray-pneumonia-cnn/actions/workflows/tests.yml/badge.svg)](https://github.com/jasminebeshir3-pixel/chest-xray-pneumonia-cnn/actions/workflows/tests.yml)

**Live demo:** https://chest-xray-pneumonia-aie231.streamlit.app (upload a chest X-ray, get the probability of pneumonia; not a medical device)

## Problem Statement

A radiology department needs a screening tool that flags chest X-rays likely to show pneumonia so that a radiologist reviews them first. The model takes a chest X-ray image and outputs the probability of pneumonia (binary classification: `NORMAL` vs. `PNEUMONIA`). Because a missed pneumonia case (false negative) is far more costly than a false alarm, recall on the `PNEUMONIA` class is the primary metric, supported by macro-F1 and ROC-AUC.

## Task Definition

| Item | Our choice | Why |
|------|------------|-----|
| Input | one X-ray, read as grayscale, copied to 3 channels, resized to 224 x 224, pixels scaled to [0, 1] | 224 x 224 is the VGG16 input size; VGG16 needs 3 channels; all 283 RGB files are PNEUMONIA, so colour is removed |
| Output | one sigmoid unit = P(pneumonia) | two classes, so one probability is enough |
| Loss | binary cross-entropy, with class weights | the standard loss for a sigmoid output; the weights handle the 2.7 : 1 imbalance |
| Primary metric | recall on PNEUMONIA | a missed pneumonia is the most costly error |
| Supporting metrics | macro-F1 and ROC-AUC | a model that says "pneumonia" for everything gets 100% recall, these metrics catch that |
| Threshold | 0.065 (final model) | the highest threshold that keeps pneumonia recall at 0.98 or more on the validation set; 0.5 was used until Phase 4 |

## Dataset

- **Name:** Chest X-Ray Images (Pneumonia) [3], derived from the data of Kermany et al. [1], [2].
- **Size:** 5,856 images found in the dataset folders (4,273 `PNEUMONIA` / 1,583 `NORMAL`). The Kaggle page states 5,863; we rely on our own count.
- **Why it fits the project criteria:** more than 5,000 images, class imbalance of about 2.7:1, images of very different sizes, 32 exact duplicate files, not a toy dataset, and a licence that permits academic use.
- **Getting the data:** see [data/README.md](data/README.md). The images are not stored in git.

## Model Family

CNN: a custom CNN built from scratch, then VGG16 transfer learning (frozen base) and fine-tuning (last block unfrozen).

## Setup and Run

```
pip install -r requirements.txt
python data/download_data.py      # then set CXR_DATA_DIR to the folder it prints
python -m src.data                # rebuilds data/split.csv (already in the repo, same result with seed 42)
python -m pytest tests            # 17 tests; GitHub Actions also runs them on every push (.github/workflows/tests.yml)
jupyter notebook notebooks/01_eda.ipynb
python -m src.baselines           # trains both baselines and logs them in experiments/runs.csv
```

On Kaggle, add the dataset to the notebook; the code finds it under `/kaggle/input` by itself.

## Data Split

We pooled the official folders (the official validation folder has only 16 images), removed 32 exact duplicates and split 70 / 15 / 15 by patient, so no child has X-rays in two splits. `check_no_leakage` in `src/data.py` stops with an error if a patient or a file appears in two splits.

| Split | NORMAL | PNEUMONIA | Total | Patients |
|-------|-------:|----------:|------:|---------:|
| train | 1,105 | 2,972 | 4,077 | 2,185 |
| val | 237 | 636 | 873 | 468 |
| test | 237 | 637 | 874 | 464 |

## Phase 2 Results: Baselines (validation set)

The test set is not used until the final model is chosen.

| Model | Recall PNEUMONIA | Recall NORMAL | Macro-F1 | ROC-AUC |
|-------|-----------------:|--------------:|---------:|--------:|
| B0: majority class (always PNEUMONIA) | 1.000 | 0.000 | 0.421 | 0.500 |
| B1: logistic regression, 64x64 pixels, class weights | 0.948 | 0.911 | 0.923 | 0.979 |
| B1b: same without class weights | 0.964 | 0.848 | 0.913 | 0.979 |

CNN models are compared against B1 using validation metrics. Full log with hyperparameters, seed and training time: `experiments/runs.csv`.

## Repository Structure

```
configs/       model_a.yaml , model_b.yaml , model_c.yaml
data/          download script, data README and our split (no images in git)
notebooks/     01_eda.ipynb, 02_results.ipynb
src/           data.py, models.py, train.py, evaluate.py, baselines.py , train2.py , tape_step.py , check_params.py
tests/         leakage and preprocessing checks
experiments/   runs.csv, configs/, curves/, evaluation/
models/        how to get the final model (the file itself is not in git)
app/           demo application (Streamlit)
report/        final report (.pdf, .docx), slides (.pptx), param_counts.md, figures/
```

## Team

| Member | Role | Work package | Files so far |
|--------|------|--------------|--------------|
| Amir Emil, 24100316 | Tech Lead | problem formulation, repository, config, integration, EDA and baselines, final model with 3 seeds | `requirements.txt`, `configs/base.yaml`, `.gitignore`, `notebooks/01_eda.ipynb`, `src/baselines.py`, `experiments/` |
| Youssef Islam, 24100674 | Data Engineer | loading, cleaning, leak-free split, preprocessing, class imbalance, augmentation | `src/data.py`, `data/`, `tests/test_data.py`, `models/README.md` |
| Lara Alkilany, 24100605 | Baseline and Analysis Engineer | trains Model A (custom CNN) and compares it with the baselines | `configs/model_a.yaml`, `notebooks/02_results.ipynb` |
| Jasmine Beshir, 24100515 | Model Architect | architectures, hand parameter counts, regularization, GradientTape step | `src/models.py`, `src/check_params.py`, `src/tape_step.py`, `report/` |
| Sarah Ahmed, 24100558 | Experimentation Engineer | experiment log, tuning studies, learning curves | `src/train2.py`, `experiments/STUDIES.md`, `report/AIE231_Slides.pptx` |
| Maryam Gomaa, 22100578 | Evaluation and Deployment Engineer | metrics, error analysis, `predict.py`, demo app | `src/evaluate.py`, `src/predict.py`, `app/app.py` |

## Phase 3 – CNN Model Training

Three CNN models were implemented and trained for the chest X-ray pneumonia classification task.

### Model Architectures

| Model | Architecture | Description |
|---|---|---|
| Model A | Custom CNN | A CNN architecture designed and trained from scratch. |
| Model B | VGG16 (Frozen) | Uses pretrained VGG16 as a feature extractor with frozen convolutional layers. |
| Model C | VGG16 (Fine-Tuned) | Fine-tunes the last VGG16 block while keeping the earlier layers frozen. |

### Training Configuration

The models were trained using the shared training pipeline and individual configuration files:

- `configs/model_a.yaml`
- `configs/model_b.yaml`
- `configs/model_c.yaml`

The training pipeline supports configurable optimizers, learning rates, batch sizes, dropout, data augmentation, class weighting, and early stopping.

To train a model, run:

```bash
python -m src.train2 --config configs/model_a.yaml --author lara
python -m src.train2 --config configs/model_b.yaml --author jasmine
python -m src.train2 --config configs/model_c.yaml --author jasmine
```

For GPU training, the project also provides `run_on_kaggle.ipynb`, which can be used with a Kaggle GPU runtime.

### Validation Results

The following results were obtained on the validation set:

| Model | Pneumonia Recall | Normal Recall | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Model A – Custom CNN | 0.939 | 0.895 | 0.909 | 0.970 |
| Model B – Frozen VGG16 | 0.921 | 0.966 | 0.920 | 0.984 |
| Model C – Fine-Tuned VGG16 | 0.948 | 0.987 | 0.950 | 0.993 |

Model C achieved the highest Macro F1 and ROC-AUC among the three CNN models, with strong recall for both classes.

These are validation results. The test set is kept separate for final evaluation after model selection.

### Training Outputs

Each training run records its configuration, metrics, and learning curve.

- Experiment logs: `experiments/runs.csv`
- Saved configurations: `experiments/configs/`
- Learning curves: `experiments/curves/`
- Model checkpoints: `models/checkpoints/`

### Phase 3 Summary

Phase 3 established three CNN architectures and a shared training pipeline for reproducible experiments. The validation results indicate that the fine-tuned VGG16 model (Model C) achieved the strongest overall CNN performance.

## Phase 4: Results Frozen

Every choice in this phase was made on the validation set. The test set was used once, at the very end, for the final model and the baselines. All runs are in `experiments/runs.csv`, the write-up of each study in `experiments/STUDIES.md`, the comparison plots in `notebooks/02_results.ipynb` and the test results with the error analysis in `experiments/evaluation/error_analysis.md`.

### What we tested (validation set)

| Question | Runs | Answer |
|---|---|---|
| Learning rate | 0.01, 0.001, 0.0001 | 0.001. At 0.01 Model A predicts PNEUMONIA for everything, 0.0001 learns too slowly |
| Batch size | 16, 32, 64 | No clear difference (within 0.011 macro-F1), kept 32 |
| Optimizer | SGD, SGD + momentum, Adam | Adam (AUC 0.975 vs 0.922 with momentum and 0.811 with plain SGD) |
| Number of filters | 16, 32, 64 | 32. Fewer or more filters are both worse |
| Augmentation | on / off | Off scores higher (macro-F1 0.931 vs 0.912) but the model then relies more on the image shape, so we kept it on |
| Class weights | on / off | They only move the balance between missed pneumonia and false alarms (AUC about the same), kept on |
| Dropout, tanh, batch norm | one run each | Dropout makes no difference, tanh and batch norm are worse |
| Frozen vs fine-tuned VGG16 | Model B vs Model C | Fine-tuning block5 adds 0.030 macro-F1 and 0.009 AUC |

The Phase 3 reference was trained on the CPU, so it was trained again on the GPU (`A_ref_gpu`) to compare every Phase 4 run on the same hardware.

### Final model

**Model C** (VGG16 with block5 fine-tuned), trained with seed 42, with decision threshold **0.065**: the highest threshold that keeps pneumonia recall at 0.98 or more on the validation set. Trained again with seeds 1, 2 and 3 to check it is stable (validation, threshold 0.5): macro-F1 0.937 ± 0.014, ROC-AUC 0.993 ± 0.003, NORMAL recall 0.996 for every seed.

### Test results (used once)

874 test images (637 pneumonia, 237 normal) from patients that are in neither training nor validation.

| Model | Threshold | Recall PNEUMONIA | Recall NORMAL | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| B0: majority class | 0.5 | 1.000 | 0.000 | 0.422 | 0.500 |
| B1: logistic regression | 0.5 | 0.948 | 0.907 | 0.922 | 0.981 |
| B1: logistic regression | 0.182 (chosen on validation) | 0.984 | 0.848 | 0.931 | 0.981 |
| Model C | 0.5 | 0.954 | 0.992 | 0.957 | 0.997 |
| **Model C (final)** | **0.065 (chosen on validation)** | **0.992** | **0.932** | **0.969** | **0.997** |

The final model misses 5 of 637 pneumonia cases and gives 16 false alarms out of 237 normal X-rays.

### Limitations

- The 21 test mistakes are mostly subtle viral pneumonia (the 5 missed cases) and normal X-rays that are hazy, oddly framed or have electrodes on them (false alarms).
- The image-shape shortcut from the EDA is still there: wide NORMAL images get a false alarm 4 times as often as normal-shaped ones (17.8% vs 4.2%). All images come from one hospital and the test set has the same shortcut, so the test score is probably a bit optimistic.
- Pediatric X-rays only, so it says nothing about adults. This is a course project, not a diagnostic tool.

### How to reproduce

```bash
python -m src.train2 --config configs/model_a.yaml --set augment=false --run-id A_no_aug --author youssef   # any Phase 4 run, see experiments/STUDIES.md
python -m src.train2 --config configs/model_c.yaml --seed 1 --author amir                                   # final model seeds 1, 2, 3
python -m src.evaluate models/checkpoints/model_c_seed42.keras --baselines --target-recall 0.98 --split test # test set, once
python -m pytest tests
```

## Phase 5: Delivery

The project is finished. This phase adds the prediction script, the demo app, the final report and the slides.

### Get the model file

The final model (`model_c_seed42.keras`, 111 MB) is too big for git, so it is attached to the v1.0 release. Download it and put it in `models/checkpoints/`. `models/README.md` gives its SHA-256 hash and the command to train it again.

### Predict from the command line

```
python -m src.predict path/to/xray1.jpeg path/to/xray2.png
python -m src.predict --model some/other/model.keras path/to/xray.jpeg
```

For each file it prints the probability of pneumonia and the label at threshold 0.065, then the time per image. It uses the same `load_image` as training, so no other preprocessing file is needed. Only .jpeg, .jpg and .png files are accepted. Example on three test images:

```
person1494_bacteria_3901.jpeg: P(pneumonia) = 1.000 -> PNEUMONIA
IM-0566-0001.jpeg: P(pneumonia) = 0.004 -> NORMAL
person1184_virus_2019.jpeg: P(pneumonia) = 0.020 -> NORMAL
```

The last one is a viral pneumonia that the model misses (see the error analysis).

### Demo app

```
streamlit run app/app.py
```

It opens in the browser (http://localhost:8501). Upload an X-ray and it shows the image, the probability, the label and a note that this is not a medical device. When the probability is between 0.065 and 0.5 it also says the model is unsure. Screenshots: `report/figures/demo_*.png`.

**Online:** the same app runs on Streamlit Community Cloud at https://chest-xray-pneumonia-aie231.streamlit.app. It is deployed from a fork of this repository ([Sayeh-01/chest-xray-pneumonia-cnn](https://github.com/Sayeh-01/chest-xray-pneumonia-cnn)), because Streamlit Community Cloud only deploys repositories where the account has admin rights; the fork has the same code. The server starts without the model file, so `app/app.py` downloads it once from the v1.0 release and checks its SHA-256. The free server sleeps when nobody uses it; the first visit after that takes a minute to wake up.

### Speed and size

One prediction takes about 135 ms (reading, resizing and the model) on a laptop CPU (Intel Core i7-13650HX, TensorFlow 2.21, no GPU), measured with `src/predict.py` on 20 test images, first call not counted. The model file is 116,389,848 bytes (111 MB).

### Final results (test set, used once)

| Model | Threshold | Accuracy | Recall PNEUMONIA | Recall NORMAL | Precision PNEUMONIA | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0: majority class | 0.5 | 0.729 | 1.000 | 0.000 | 0.729 | 0.422 | 0.500 |
| B1: logistic regression | 0.182 | 0.947 | 0.984 | 0.848 | 0.946 | 0.931 | 0.981 |
| **Model C (final)** | **0.065** | **0.976** | **0.992** | **0.932** | **0.975** | **0.969** | **0.997** |

Thresholds other than 0.5 were chosen on the validation set. Per-class precision, recall and F1 are in the report (Table XII).

### Run the whole project on Google Colab

`run_on_colab.ipynb` runs every phase from this repo on a free Colab GPU: dataset download, split and leakage check, tests, EDA, baselines, the three models, training, the threshold, the test set, the error analysis and predict.py. Open it with https://colab.research.google.com/github/jasminebeshir3-pixel/chest-xray-pneumonia-cnn/blob/main/run_on_colab.ipynb, choose Runtime > Change runtime type > T4 GPU and run the cells in order.

### Report and slides

- `report/AIE231_Final_Report.pdf` (and `.docx`): the final report in IEEE conference format.
- `report/AIE231_Slides.pptx`: the 10-minute presentation. The speaker notes say who presents each slide.

### Project status

| Phase | Status |
|---|---|
| 1. Topic settled: problem, task, dataset, metric, roles | done |
| 2. Data and baselines: EDA, leak-free split, preprocessing, two baselines | done |
| 3. Models training: three CNNs, hand parameter counts, experiment log | done |
| 4. Results frozen: tuning, ablations, final model with 3 seeds, test set once, error analysis | done |
| 5. Delivery: prediction script, demo, report, slides, v1.0 | done |

The final commit is tagged `v1.0`.

## License

Kaggle lists "Other (specified in description)". The original Mendeley Data dataset [1] is released under CC BY 4.0, which permits academic use with attribution. This is an educational prototype for the AIE231 course, not a clinical diagnostic tool.

## References

[1] D. Kermany, K. Zhang, and M. Goldbaum, "Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images," Mendeley Data, V3, 2018. https://data.mendeley.com/datasets/rscbjbr9sj/3

[2] D. S. Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning," Cell, vol. 172, no. 5, 2018. https://doi.org/10.1016/j.cell.2018.02.010

[3] P. T. Mooney, "Chest X-Ray Images (Pneumonia)," Kaggle. https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
