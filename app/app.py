"""Demo app: upload a chest X-ray, see the probability of pneumonia and the label.

Owner: Evaluation and Deployment Engineer.

Run from the repo root:
    streamlit run app/app.py
If the final model is not in models/checkpoints/ (for example on the online demo server), it is downloaded once
from the v1.0 release and checked against its SHA-256.
"""
import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parents[1]))  # streamlit runs this file directly, so make src/ importable
from src.predict import DEFAULT_MODEL, THRESHOLD, load_model, predict_image  # noqa: E402

MODEL_URL = ("https://github.com/jasminebeshir3-pixel/chest-xray-pneumonia-cnn/releases/download/v1.0/"
             "model_c_seed42.keras")
MODEL_SHA256 = "f4f94bd541fbb2384c8dbd490212cb1d41beee9177b28e7cafbafade6977fdc6"  # same as models/README.md


def download_model(path=DEFAULT_MODEL):
    """Download the final model from the v1.0 release and keep it only if its SHA-256 is the expected one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, part)
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        part.unlink()
        raise RuntimeError(f"downloaded model has SHA-256 {digest}, expected {MODEL_SHA256}")
    part.replace(path)


@st.cache_resource(show_spinner="Loading the model (the first time on a new server it is downloaded, 111 MB)...")
def get_model():
    """Load the final model once and keep it for every upload; download it first if this machine does not have it."""
    if not DEFAULT_MODEL.is_file():
        download_model()
    return load_model(DEFAULT_MODEL)


st.set_page_config(page_title="Chest X-ray pneumonia demo", layout="centered")
st.title("Chest X-ray pneumonia screening")
st.caption("AIE231 course project: VGG16 fine-tuned (Model C), decision threshold 0.065 chosen on the validation set.")
st.warning("Not a medical device. This is a student project trained on X-rays of children from one hospital. "
           "Do not use it to make decisions about a real patient.")

model = get_model()
upload = st.file_uploader("Upload a chest X-ray (.jpeg, .jpg or .png)", type=["jpeg", "jpg", "png"])
if upload is not None:
    # load_image reads from a file path, so the upload is written to a temporary file first
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{Path(upload.name).suffix.lower()}"
        path.write_bytes(upload.getvalue())
        prob, label = predict_image(model, path)

    left, right = st.columns([3, 2])
    left.image(upload.getvalue(), caption=upload.name, width="stretch")
    right.metric("Probability of pneumonia", f"{prob:.3f}")
    if label == "PNEUMONIA":
        right.error(f"Label: **{label}** (probability >= {THRESHOLD})")
    else:
        right.success(f"Label: **{label}** (probability < {THRESHOLD})")
    if THRESHOLD <= prob < 0.5:
        right.info("The model is unsure: most of our false alarms on the test set had a probability "
                   "between 0.065 and 0.4.")
    right.caption("The threshold is low on purpose: missing a pneumonia case is worse than a false alarm.")
