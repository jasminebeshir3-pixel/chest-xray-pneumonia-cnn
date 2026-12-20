# Models

Trained models are not stored in git: `models/checkpoints/` is in `.gitignore`, and the final model is
116 MB while GitHub refuses any file over 100 MB.

## The final model

| | |
|---|---|
| File | `model_c_seed42.keras` (Model C: VGG16 with block5 fine-tuned, seed 42) |
| Size | 116,389,848 bytes (111 MB) |
| SHA-256 | `f4f94bd541fbb2384c8dbd490212cb1d41beee9177b28e7cafbafade6977fdc6` |
| Where the code looks for it | `models/checkpoints/model_c_seed42.keras` |
| Decision threshold | 0.065, chosen on the validation set (`experiments/evaluation/error_analysis.md`) |

`src/predict.py`, the demo (`app/app.py`) and the test-set command in the README all read it from
`models/checkpoints/`. Nothing else has to be saved with it: the only preprocessing is `load_image` in
`src/data.py` (grayscale, 3 channels, 224 x 224, divide by 255), which has no fitted values.

## How to get it

1. Download `model_c_seed42.keras` from the assets of the v1.0 release:
   https://github.com/jasminebeshir3-pixel/chest-xray-pneumonia-cnn/releases/tag/v1.0
2. Put it in `models/checkpoints/` (make the folder if it is not there).
3. Check that the file is complete. The hash must be the SHA-256 above:

```
certutil -hashfile models\checkpoints\model_c_seed42.keras SHA256     (Windows)
sha256sum models/checkpoints/model_c_seed42.keras                     (Linux, Colab)
```

Or train it again (about 17 minutes on a GPU, the numbers can differ a little from run to run, see the
3-seed results in `experiments/STUDIES.md`):

```
python -m src.train2 --config configs/model_c.yaml --author jasmine
```

This saves `models/checkpoints/model_c_seed42.keras` and adds a row to `experiments/runs.csv`.
