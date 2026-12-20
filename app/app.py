"""Demo app: upload a chest X-ray, see the probability of pneumonia and the label.

Owner: Evaluation and Deployment Engineer.

Run from the repo root (the final model must be in models/checkpoints/, see models/README.md):
    streamlit run app/app.py
"""
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parents[1]))  # streamlit runs this file directly, so make src/ importable
from src.predict import DEFAULT_MODEL, THRESHOLD, load_model, predict_image  # noqa: E402


@st.cache_resource
def get_model():
    """Load the final model once and keep it for every upload."""
    return load_model(DEFAULT_MODEL)


st.set_page_config(page_title="Chest X-ray pneumonia demo", layout="centered")
st.title("Chest X-ray pneumonia screening")
st.caption("AIE231 course project: VGG16 fine-tuned (Model C), decision threshold 0.065 chosen on the validation set.")
st.warning("Not a medical device. This is a student project trained on X-rays of children from one hospital. "
           "Do not use it to make decisions about a real patient.")

upload = st.file_uploader("Upload a chest X-ray (.jpeg, .jpg or .png)", type=["jpeg", "jpg", "png"])
if upload is not None:
    # load_image reads from a file path, so the upload is written to a temporary file first
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{Path(upload.name).suffix.lower()}"
        path.write_bytes(upload.getvalue())
        prob, label = predict_image(get_model(), path)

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
