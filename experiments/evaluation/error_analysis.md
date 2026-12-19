# Threshold, test set and error analysis (Phase 4)

Owner: Maryam Gomaa, Evaluation and Deployment Engineer.

## 1. The decision threshold (chosen on validation)

Missing a pneumonia case costs much more than a false alarm (a false alarm only means a doctor looks again), so we lower the threshold from 0.5. The rule was fixed before the test set was used: **take the highest threshold that still gives pneumonia recall 0.98 on the validation set** (`pick_threshold` in `src/evaluate.py`). 0.98 means we accept missing at most about 2 in 100 pneumonia cases.

What other targets would have given for Model C on validation (873 images, 636 pneumonia, 237 normal):

| Target recall | Threshold | Recall PNEUMONIA | Recall NORMAL | Missed pneumonia | False alarms |
|---:|---:|---:|---:|---:|---:|
| none (0.5) | 0.500 | 0.948 | 0.987 | 33 | 3 |
| 0.96 | 0.389 | 0.961 | 0.975 | 25 | 6 |
| 0.97 | 0.158 | 0.970 | 0.937 | 19 | 15 |
| **0.98** | **0.065** | **0.981** | **0.895** | **12** | **25** |
| 0.99 | 0.032 | 0.991 | 0.844 | 6 | 37 |

With 0.98 we catch 21 more pneumonia cases for 22 more false alarms, about one false alarm per extra case caught. Going to 0.99 would cost two false alarms per extra case, so we stopped at 0.98. The same rule was applied to the logistic regression baseline (its threshold became 0.182).

## 2. Test set, used once

Command (run once, on 12 December, after every Phase 4 choice was made on validation):

```
python -m src.evaluate models/checkpoints/model_c_seed42.keras --baselines --target-recall 0.98 --split test
```

The final model is **Model C trained with seed 42**, the model we chose on validation in Phase 3. The seeds 1 to 3 (Amir) only measure how stable it is. Test set: 874 images, 637 pneumonia, 237 normal, patients never seen in training or validation.

| Model | Threshold | Accuracy | Recall PNEUMONIA | Recall NORMAL | Precision PNEUMONIA | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 majority class | 0.5 | 0.729 | 1.000 | 0.000 | 0.729 | 0.422 | 0.500 |
| B1 logistic regression | 0.5 | 0.937 | 0.948 | 0.907 | 0.965 | 0.922 | 0.981 |
| B1 logistic regression | 0.182 (val) | 0.947 | 0.984 | 0.848 | 0.946 | 0.931 | 0.981 |
| C VGG16 fine-tuned | 0.5 | 0.965 | 0.954 | 0.992 | 0.997 | 0.957 | 0.997 |
| **C VGG16 fine-tuned** | **0.065 (val)** | **0.976** | **0.992** | **0.932** | **0.975** | **0.969** | **0.997** |

- With the chosen threshold Model C misses **5 of 637** pneumonia cases and gives **16 false alarms out of 237** normal X-rays. At 0.5 it would miss 29 and give 2 false alarms. So the threshold did what we planned on validation: 24 more cases caught for 14 more false alarms.
- Model C beats the logistic regression on every metric at both thresholds. At the chosen thresholds B1 misses 10 pneumonia cases and gives 36 false alarms.
- The test numbers are a bit higher than the validation numbers (macro-F1 0.969 vs 0.945 at the chosen threshold). Nothing was tuned on test, so this is the normal difference between two samples of about 870 images, not a sign of leakage.

Files: `metrics_test.csv`, `confusion_test.png`, `roc_test.png`.

## 3. Error analysis: all 21 wrong predictions of Model C on test

At the chosen threshold Model C makes 21 mistakes, all of them are in `errors_test_model_c_seed42.csv` (path, subtype, original size, aspect ratio, predicted probability) and shown in `errors_test_model_c_seed42.png`. We looked at every image and grouped them by the most likely reason:

| Failure type | Count | Images (probability of pneumonia) | What we see |
|---|---:|---|---|
| Subtle pneumonia, mostly viral | 5 (all missed cases) | person833_virus (0.001), person1184_virus (0.020), person362_bacteria (0.021), person1481_virus (0.033), person1191_virus (0.040) | 4 of the 5 are viral. Viral pneumonia gives faint, spread-out shadows instead of one white patch, and at 224 x 224 the lungs look almost clear. The model is very sure they are normal (all below 0.05), so no reasonable threshold would catch them. |
| Hazy or very bright lungs | 3 | NORMAL2-IM-0252 (0.967), NORMAL2-IM-0315 (0.764), NORMAL2-IM-0707 (0.074) | Low contrast or overexposed images where the whole lung field looks grey or white, which is what an opacity looks like. The two most confident mistakes of the model are in this group. |
| Unusual framing or position | 3 | NORMAL2-IM-0621 (0.249), NORMAL2-IM-1385 (0.087), NORMAL2-IM-0890 (0.077) | A square image with the arms and belly in view, an image with the chin and face in the top part, and a tilted scan with a white band at the bottom. |
| Wires or electrodes on the chest | 2 | IM-0279 (0.419), IM-0651 (0.204) | ECG electrodes or a clip over the chest or neck add bright spots inside or next to the lungs. |
| No visible problem, just above the low threshold | 8 | NORMAL2-IM-0396, -1048, -0305, -0336, -0419, -0665, -0041, -0736 (0.072 to 0.388) | Normal looking X-rays that the model scores low (all below 0.4) but above 0.065. They are the price of the lower threshold: at 0.5 all eight would be correct. |

So 14 of the 16 false alarms have a probability below 0.5 and only exist because we lowered the threshold on purpose. Only 2 false alarms (both hazy images) would happen at 0.5 too.

## 4. The image-shape shortcut from the EDA

In the EDA, image height alone separated the classes with AUC 0.915 and the aspect ratio with AUC 0.840: pneumonia images are cropped tighter and are wider for their height. Resizing to 224 x 224 removes the size but not the aspect ratio, so the model could use it. We check this with `shortcut_check`: a cutoff on the aspect ratio is learned on the training images (1.36, wider = looks like pneumonia), and we compare the error rate of images that have the shape of their own class with images that have the shape of the other class (`shortcut_test_model_c_seed42.csv`):

| Class | Shape | Images | Wrong | Error rate |
|---|---|---:|---:|---:|
| NORMAL | like its own class (square) | 192 | 8 | 4.2% |
| NORMAL | like the other class (wide) | 45 | 8 | 17.8% |
| PNEUMONIA | like its own class (wide) | 463 | 3 | 0.6% |
| PNEUMONIA | like the other class (square) | 174 | 2 | 1.1% |

- **Wide NORMAL images get a false alarm 4 times as often** as normal-shaped ones (17.8% vs 4.2%), and both confident false alarms above 0.5 are wide images (aspect 1.87 and 1.52). So the final model still uses the image shape a bit for NORMAL X-rays.
- For pneumonia the difference is small (1.1% vs 0.6%, only 5 errors in total).
- This is a property of the dataset (all images come from one hospital, and the two classes were cropped differently), and the test set has the same shortcut, so the test score probably flatters the model a little. At another hospital the false alarm rate on wide normal X-rays could be higher. We say this as a limitation in the report.
- The same check on validation for the Model A runs (Youssef, `experiments/evaluation/data_ablations/`) shows that training without augmentation makes the model depend more on the shape (wide NORMAL error 23.7% vs 7.9% with augmentation), which is why augmentation stays on.

## 5. What we would do next

- More viral pneumonia examples, or a higher input resolution, for the subtle cases (they are the only missed cases).
- Crop every image to the lung area (for example with a lung segmentation model) before resizing, so the framing and aspect ratio stop carrying information about the class.
- Show the probability, not only the label, in the demo: most false alarms are between 0.065 and 0.4, so a doctor can see that the model is unsure.
