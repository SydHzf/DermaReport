"""Naive Bayes network for Opinion 2: p_feat(y | a, b, c, d).

The label points at four ABCD features, and the features are independent
given the label. That is naive Bayes, drawn as a Bayesian network.

asymmetry, border, and relative size are cut into equal-count bins on the
training split. Colour keeps its integer count, with the top counts merged.
Conditional tables use Laplace smoothing, so an unseen bin still has a
probability strictly between 0 and 1.

Surprise of a lesion is the negative log of the training marginal
p(a, b, c, d), in nats. Fit only on the training split.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

CONTINUOUS = ("asymmetry", "border", "rel_size")
FEATURES = CONTINUOUS + ("colours",)


@dataclass
class FeatureBN:
    edges: dict
    colour_cap: int
    n_bins: dict
    prior: np.ndarray
    log_cpd: dict
    counts: dict
    laplace: float
    n_train: int

    def bins(self, frame: pd.DataFrame) -> dict:
        out = {}
        for name in CONTINUOUS:
            cuts = self.edges[name]
            out[name] = np.digitize(frame[name].to_numpy(dtype=np.float64), cuts)
        colours = frame["colours"].to_numpy(dtype=np.int64)
        colours = np.clip(colours, 1, self.colour_cap)
        out["colours"] = colours - 1
        return out

    def _log_joint(self, frame: pd.DataFrame) -> np.ndarray:
        assigned = self.bins(frame)
        n = len(frame)
        log_joint = np.broadcast_to(np.log(self.prior), (n, 2)).copy()
        for name in FEATURES:
            table = self.log_cpd[name]
            log_joint += table[:, assigned[name]].T
        return log_joint

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """P(melanoma | ABCD) for each row."""
        log_joint = self._log_joint(frame)
        shifted = log_joint - log_joint.max(axis=1, keepdims=True)
        prob = np.exp(shifted)
        prob /= prob.sum(axis=1, keepdims=True)
        return prob[:, 1]

    def surprise(self, frame: pd.DataFrame) -> np.ndarray:
        """-log p_train(a, b, c, d), in nats. Large means an unfamiliar ABCD pattern."""
        log_joint = self._log_joint(frame)
        max_log = log_joint.max(axis=1)
        log_evidence = max_log + np.log(np.exp(log_joint[:, 0] - max_log) + np.exp(log_joint[:, 1] - max_log))
        return -log_evidence

    def bin_labels(self, frame: pd.DataFrame) -> pd.DataFrame:
        assigned = self.bins(frame)
        columns = {}
        for name in CONTINUOUS:
            labels = [_continuous_name(i, self.n_bins[name]) for i in range(self.n_bins[name])]
            columns[f"bin_{name}"] = [labels[i] for i in assigned[name]]
        colour_labels = [str(i) for i in range(1, self.colour_cap)] + [f"{self.colour_cap}+"]
        columns["bin_colours"] = [colour_labels[i] for i in assigned["colours"]]
        return pd.DataFrame(columns)

    def to_dict(self) -> dict:
        features = {}
        for name in FEATURES:
            counts = self.counts[name]
            probs = np.exp(self.log_cpd[name])
            features[name] = {
                "bins": _bin_names(name, self.n_bins[name], self.colour_cap),
                "count_not_melanoma": counts[0].tolist(),
                "count_melanoma": counts[1].tolist(),
                "P_bin_given_not_melanoma": probs[0].tolist(),
                "P_bin_given_melanoma": probs[1].tolist(),
            }
        return {
            "type": "naive_bayes_abcd",
            "fit_split": "train",
            "n_train": self.n_train,
            "prior_not_melanoma": float(self.prior[0]),
            "prior_melanoma": float(self.prior[1]),
            "laplace": self.laplace,
            "colour_cap": self.colour_cap,
            "edges": {name: self.edges[name].tolist() for name in CONTINUOUS},
            "features": features,
        }


def fit(frame: pd.DataFrame, n_bins: int = config.BN_CONTINUOUS_BINS,
        colour_cap: int = config.BN_COLOUR_CAP, laplace: float = config.BN_LAPLACE) -> FeatureBN:
    """Estimate the prior and the four conditional tables from one split."""
    if "split" in frame.columns:
        seen = set(frame["split"].astype(str).unique())
        if seen - {"train"}:
            raise ValueError("fit the network on the training split only")
    labels = frame["label"].to_numpy(dtype=int)
    n0 = int(np.sum(labels == 0))
    n1 = int(np.sum(labels == 1))
    if n0 == 0 or n1 == 0:
        raise ValueError("both classes are required")
    if n_bins < 2:
        raise ValueError("need at least two bins")

    edges = {}
    counts = {}
    log_cpd = {}
    n_per_feature = {}
    for name in CONTINUOUS:
        cuts = _quantile_cuts(frame[name].to_numpy(dtype=np.float64), n_bins)
        edges[name] = cuts
        assigned = np.digitize(frame[name].to_numpy(dtype=np.float64), cuts)
        counts[name] = _class_counts(assigned, labels, n_bins)
        log_cpd[name] = _laplace_log(counts[name], laplace)
        n_per_feature[name] = n_bins

    colours = np.clip(frame["colours"].to_numpy(dtype=np.int64), 1, colour_cap) - 1
    n_colours = colour_cap
    counts["colours"] = _class_counts(colours, labels, n_colours)
    log_cpd["colours"] = _laplace_log(counts["colours"], laplace)
    n_per_feature["colours"] = n_colours

    prior = np.array([n0, n1], dtype=np.float64)
    prior /= prior.sum()
    return FeatureBN(
        edges=edges,
        colour_cap=colour_cap,
        n_bins=n_per_feature,
        prior=prior,
        log_cpd=log_cpd,
        counts=counts,
        laplace=float(laplace),
        n_train=int(len(frame)),
    )


def save(model: FeatureBN, path) -> None:
    path = _path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict(), indent=2))


def load(path) -> FeatureBN:
    blob = json.loads(_path(path).read_text())
    edges = {name: np.asarray(blob["edges"][name], dtype=np.float64) for name in CONTINUOUS}
    counts = {}
    log_cpd = {}
    n_bins = {}
    for name, table in blob["features"].items():
        stacked = np.vstack([
            np.asarray(table["count_not_melanoma"], dtype=np.float64),
            np.asarray(table["count_melanoma"], dtype=np.float64),
        ])
        counts[name] = stacked
        log_cpd[name] = _laplace_log(stacked, float(blob["laplace"]))
        n_bins[name] = int(stacked.shape[1])
    prior = np.array([blob["prior_not_melanoma"], blob["prior_melanoma"]], dtype=np.float64)
    return FeatureBN(
        edges=edges,
        colour_cap=int(blob["colour_cap"]),
        n_bins=n_bins,
        prior=prior,
        log_cpd=log_cpd,
        counts=counts,
        laplace=float(blob["laplace"]),
        n_train=int(blob["n_train"]),
    )


def _quantile_cuts(values: np.ndarray, n_bins: int) -> np.ndarray:
    fractions = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    cuts = np.quantile(values, fractions).astype(np.float64)
    for i in range(1, len(cuts)):
        if cuts[i] <= cuts[i - 1]:
            cuts[i] = np.nextafter(cuts[i - 1], np.inf)
    return cuts


def _class_counts(assigned: np.ndarray, labels: np.ndarray, n_bins: int) -> np.ndarray:
    counts = np.zeros((2, n_bins), dtype=np.float64)
    for y in (0, 1):
        part = assigned[labels == y]
        counts[y] = np.bincount(part, minlength=n_bins)[:n_bins]
    return counts


def _laplace_log(counts: np.ndarray, laplace: float) -> np.ndarray:
    smoothed = counts + laplace
    probs = smoothed / smoothed.sum(axis=1, keepdims=True)
    return np.log(probs)


def _continuous_name(index: int, n_bins: int) -> str:
    if n_bins == 3:
        return ("low", "mid", "high")[index]
    return str(index)


def _bin_names(feature: str, n_bins: int, colour_cap: int) -> list:
    if feature == "colours":
        names = [str(i) for i in range(1, colour_cap)]
        names.append(f"{colour_cap}+")
        return names
    return [_continuous_name(i, n_bins) for i in range(n_bins)]


def _path(path):
    from pathlib import Path
    return Path(path)
