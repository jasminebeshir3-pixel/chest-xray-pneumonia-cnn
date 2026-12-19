"""Checks for src/evaluate.py. Run from the repo root: python -m pytest tests"""
import pandas as pd
import pytest

from src.evaluate import best_cutoff, compute_metrics, error_table, pick_threshold, shortcut_check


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


def test_pick_threshold_reaches_the_target_recall():
    y_true = [0, 0, 0, 1, 1, 1, 1]
    y_prob = [0.1, 0.3, 0.6, 0.2, 0.7, 0.8, 0.9]
    t = pick_threshold(y_true, y_prob, target_recall=1.0)
    assert t == 0.2  # the lowest pneumonia probability, so no case is missed
    assert compute_metrics(y_true, y_prob, t)["recall_pneumonia"] == 1.0
    # a lower target keeps a higher threshold and so fewer false alarms
    assert pick_threshold(y_true, y_prob, target_recall=0.75) == 0.7


def test_error_table_and_shortcut_check():
    # aspect cutoff 1.4: a wide NORMAL (1.6) and a square PNEUMONIA (1.2) have the shape of the other class
    df = pd.DataFrame({"label": [0, 0, 1, 1], "subtype": ["normal", "normal", "virus", "bacteria"],
                       "aspect": [1.6, 1.2, 1.2, 1.6]})
    y_prob = [0.9, 0.1, 0.3, 0.95]  # rows 0 and 2 are wrong
    errors = error_table(df, y_prob, threshold=0.5, aspect_cutoff=1.4)
    assert list(errors["error"]) == ["missed pneumonia", "false alarm"]  # sorted by probability
    assert errors["shape_like_other_class"].all()
    check = shortcut_check(df, y_prob, 0.5, 1.4).set_index(["class", "shape"])
    assert check.loc[("NORMAL", "like the other class"), "error_rate"] == 1.0
    assert check.loc[("NORMAL", "like its own class"), "error_rate"] == 0.0


def test_best_cutoff_separates_two_groups():
    assert best_cutoff([1.1, 1.2, 1.5, 1.6], [0, 0, 1, 1]) == 1.5
