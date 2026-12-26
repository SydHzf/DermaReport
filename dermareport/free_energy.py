"""Self-check score F = KL(p_img || p_feat) + S(x).

KL is the disagreement of the two Bernoulli opinions, in nats.
S(x) is the ABCD surprise from the training naive Bayes marginal, also in nats.
Their sum is inspired by variational free energy (disagreement + surprise).
It is not a variational free-energy bound, and it is not a probability.

The "normal" reference is the 90th percentile of F on the ISIC validation
split. That percentile can be computed only after p_img exists. This module
does not read the validation or test predictions.
"""
from __future__ import annotations

import numpy as np

from . import config


def bernoulli_kl(p_img, p_feat, eps: float = 1e-6):
    """KL(p_img || p_feat) for Bernoulli opinions. Zero when the opinions match."""
    p = np.clip(np.asarray(p_img, dtype=np.float64), eps, 1.0 - eps)
    q = np.clip(np.asarray(p_feat, dtype=np.float64), eps, 1.0 - eps)
    return p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))


def free_energy(p_img, p_feat, surprise):
    """F in nats. surprise is S(x), already in nats."""
    return bernoulli_kl(p_img, p_feat) + np.asarray(surprise, dtype=np.float64)


def percentile_reference(scores, percentile: float = config.F_REF_PERCENTILE) -> float:
    """The validation reference level. Pass validation scores of F, nothing else."""
    return float(np.percentile(np.asarray(scores, dtype=np.float64), percentile))
