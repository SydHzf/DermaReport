"""Naive Bayes on synthetic ABCD rows. No photos, no test split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dermareport import bn


def _frame(asymmetry, border, colours, rel_size, label, split=None):
    data = dict(
        asymmetry=np.asarray(asymmetry, dtype=float),
        border=np.asarray(border, dtype=float),
        colours=np.asarray(colours, dtype=int),
        rel_size=np.asarray(rel_size, dtype=float),
        label=np.asarray(label, dtype=int),
    )
    if split is not None:
        data["split"] = split
    return pd.DataFrame(data)


def test_separating_asymmetry_shifts_the_probability():
    label = np.array([0] * 150 + [1] * 150)
    asymmetry = np.concatenate([np.linspace(0.0, 0.25, 150), np.linspace(0.7, 1.0, 150)])
    border = np.linspace(1.05, 1.4, 300)
    colours = np.resize(np.array([1, 2, 3, 2]), 300)
    rel = np.linspace(0.05, 0.4, 300)
    frame = _frame(asymmetry, border, colours, rel, label, split="train")
    model = bn.fit(frame)
    p = model.predict_proba(frame)
    assert p[label == 1].mean() > 0.8
    assert p[label == 0].mean() < 0.2


def test_fit_rejects_a_frame_that_is_not_train():
    frame = _frame([0.1, 0.9], [1.1, 1.2], [1, 2], [0.1, 0.2], [0, 1], split=["train", "val"])
    try:
        bn.fit(frame)
    except ValueError:
        return
    raise AssertionError("val rows were accepted")


def test_unseen_colour_stays_inside_the_unit_interval():
    label = np.array([0] * 40 + [1] * 40)
    frame = _frame(
        np.linspace(0.1, 0.9, 80),
        np.linspace(1.1, 1.5, 80),
        np.ones(80, dtype=int),
        np.linspace(0.05, 0.5, 80),
        label,
        split="train",
    )
    model = bn.fit(frame)
    rare = frame.iloc[[0]].copy()
    rare["colours"] = 6
    p = float(model.predict_proba(rare)[0])
    assert 0.0 < p < 1.0
    common = frame.iloc[[0]].copy()
    assert float(model.surprise(rare)[0]) > float(model.surprise(common)[0])


def test_edges_come_from_the_fitted_rows_only():
    frame = _frame(
        np.linspace(0.0, 0.3, 90),
        np.linspace(1.0, 1.2, 90),
        np.resize(np.array([1, 2, 3]), 90),
        np.linspace(0.02, 0.2, 90),
        np.array([0] * 60 + [1] * 30),
        split="train",
    )
    model = bn.fit(frame)
    assert model.edges["asymmetry"].max() < 0.31
    later = frame.iloc[[0]].copy()
    later["asymmetry"] = 0.99
    labels = model.bin_labels(later)
    assert labels["bin_asymmetry"].iloc[0] == "high"


def test_round_trip_preserves_a_probability():
    label = np.array([0] * 30 + [1] * 30)
    frame = _frame(
        np.linspace(0.0, 1.0, 60),
        np.linspace(1.0, 2.0, 60),
        np.resize(np.array([1, 2, 3, 4]), 60),
        np.linspace(0.01, 0.6, 60),
        label,
        split="train",
    )
    model = bn.fit(frame)
    path = Path(__file__).resolve().parents[1] / "outputs" / "_bn_test.json"
    bn.save(model, path)
    loaded = bn.load(path)
    path.unlink()
    a = model.predict_proba(frame)
    b = loaded.predict_proba(frame)
    assert np.allclose(a, b)


if __name__ == "__main__":
    test_separating_asymmetry_shifts_the_probability()
    test_fit_rejects_a_frame_that_is_not_train()
    test_unseen_colour_stays_inside_the_unit_interval()
    test_edges_come_from_the_fitted_rows_only()
    test_round_trip_preserves_a_probability()
    print("bn tests passed")
