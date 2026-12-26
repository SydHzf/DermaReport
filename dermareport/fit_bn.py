"""Fit Opinion 2 on ISIC train expert ABCD features and score validation.

    python -m dermareport.fit_bn

The test split is not read into the metrics. Temperature, λ, and the
free-energy reference wait until the image opinions exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bn
from . import config
from . import decide


def ranking_auc(labels, scores) -> float:
    """Same pairwise AUC as classifier.roc_auc, without importing torch."""
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for value in pos:
        wins += float(np.sum(neg < value) + 0.5 * np.sum(neg == value))
    return wins / (len(pos) * len(neg))


def calibration_error(probs, labels, n_bins: int = 15) -> float:
    """Same equal-width ECE as classifier.expected_calibration_error."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p > edges[i]) & (p <= edges[i + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / len(p)) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def _score(model: bn.FeatureBN, frame: pd.DataFrame) -> pd.DataFrame:
    scored = frame[["image_id", "split", "label", "asymmetry", "border", "colours", "rel_size"]].copy()
    scored["p_feat"] = model.predict_proba(frame)
    scored["surprise"] = model.surprise(frame)
    return pd.concat([scored.reset_index(drop=True), model.bin_labels(frame).reset_index(drop=True)], axis=1)


def _report(name: str, frame: pd.DataFrame) -> None:
    labels = frame["label"].to_numpy()
    p = frame["p_feat"].to_numpy()
    brier = float(np.mean((p - labels) ** 2))
    print(
        f"{name}  n {len(frame)}  melanoma {int(labels.sum())}"
        f"  AUC {ranking_auc(labels, p):.4f}"
        f"  Brier {brier:.4f}"
        f"  ECE {calibration_error(p, labels):.4f}"
    )
    for lab, title in ((1, "melanoma"), (0, "not melanoma")):
        part = p[labels == lab]
        print(f"  mean p_feat {title} {part.mean():.4f}")


def main() -> None:
    table = pd.read_csv(config.OUT_DIR / "features_isic_expert.csv")
    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "val"].copy()
    model = bn.fit(train)
    model_path = config.OUT_DIR / "bn_model.json"
    bn.save(model, model_path)

    print(f"fit on train  n {model.n_train}  P(melanoma) {model.prior[1]:.4f}")
    print(f"Laplace {model.laplace}  colour cap {model.colour_cap}")
    for name in bn.CONTINUOUS:
        cuts = ", ".join(f"{c:.4f}" for c in model.edges[name])
        print(f"  {name} cuts {cuts}")
    blob = model.to_dict()
    for name, table_f in blob["features"].items():
        mel = ", ".join(f"{v:.3f}" for v in table_f["P_bin_given_melanoma"])
        neg = ", ".join(f"{v:.3f}" for v in table_f["P_bin_given_not_melanoma"])
        bins = ", ".join(table_f["bins"])
        print(f"  P({name} | melanoma) [{bins}] = {mel}")
        print(f"  P({name} | not)      [{bins}] = {neg}")

    scored = pd.concat([_score(model, train), _score(model, val)], ignore_index=True)
    scored_path = config.OUT_DIR / "bn_isic.csv"
    scored.to_csv(scored_path, index=False)
    print("test split was not scored")
    _report("train", scored[scored["split"] == "train"])
    _report("val", scored[scored["split"] == "val"])

    val_scored = scored[scored["split"] == "val"].copy()
    # Provisional only: the image opinion is not available, so the two opinions
    # agree and F is the ABCD surprise. λ = 0. This is not the locked policy.
    actions = decide.choose_action(
        val_scored["p_feat"].to_numpy(),
        val_scored["p_feat"].to_numpy(),
        val_scored["surprise"].to_numpy(),
        lam=0.0,
    )
    print("provisional val actions with p_img = p_feat, λ = 0")
    for name in decide.ACTIONS:
        print(f"  {name} {int(np.sum(actions == name))}")

    misses = val_scored[val_scored["label"] == 1].nsmallest(5, "p_feat")
    false_alarms = val_scored[val_scored["label"] == 0].nlargest(5, "p_feat")
    print("val melanomas with the lowest p_feat")
    print(misses[["image_id", "p_feat", "asymmetry", "border", "colours", "rel_size"]].to_string(index=False))
    print("val non-melanomas with the highest p_feat")
    print(false_alarms[["image_id", "p_feat", "asymmetry", "border", "colours", "rel_size"]].to_string(index=False))
    print("wrote", model_path)
    print("wrote", scored_path)


if __name__ == "__main__":
    main()
