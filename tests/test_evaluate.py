"""Checks for src/evaluate.py. Run from the repo root: python -m pytest tests"""
import pytest

from src.evaluate import compute_metrics


def test_compute_metrics_small_example():
    # 2 NORMAL, 2 PNEUMONIA; with threshold 0.5 one NORMAL becomes a false alarm
    m = compute_metrics([0, 0, 1, 1], [0.2, 0.6, 0.7, 0.9])
    assert m["recall_pneumonia"] == 1.0
    assert m["recall_normal"] == 0.5
    assert m["accuracy"] == 0.75
    assert m["roc_auc"] == 1.0  # every PNEUMONIA probability is above every NORMAL one


def test_majority_baseline_gets_auc_one_half():
    m = compute_metrics([0, 1, 1, 1], [1.0, 1.0, 1.0, 1.0])
    assert m["recall_pneumonia"] == 1.0 and m["recall_normal"] == 0.0
    assert m["roc_auc"] == pytest.approx(0.5)
