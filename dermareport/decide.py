"""Decision layer G(action) = E[cost(action, y)] + λ * ambiguity.

Actions are report, review, and urgent.
The expectation uses p = (p_img + p_feat) / 2.
Ambiguity is the free-energy score F. It is added to report and urgent,
the two actions that commit without a second look. Review pays no ambiguity
penalty: sending the case to a clinician is how the system answers a high F.

Costs live in config.py. One routine review of a benign lesion costs 1.
λ is not fitted here. config.LAMBDA_G stays None until p_img exists and the
validation split is used to match a referral rate. A referral is any action
other than report.
"""
from __future__ import annotations

import numpy as np

from . import config

ACTIONS = ("report", "review", "urgent")
# On a tie, prefer the action that does not discharge the patient.
TIE_ORDER = ("review", "urgent", "report")


def cost_table() -> dict:
    return {
        "report": (config.COST_REPORT_BENIGN, config.COST_REPORT_MELANOMA),
        "review": (config.COST_REVIEW_BENIGN, config.COST_REVIEW_MELANOMA),
        "urgent": (config.COST_URGENT, config.COST_URGENT),
    }


def g_values(p_img, p_feat, free_energy, lam, costs: dict | None = None) -> dict:
    """G for each action. lam is λ, in cost units per nat of F."""
    if lam is None:
        raise ValueError("λ is not set. Choose it on the ISIC validation split.")
    p_img = np.asarray(p_img, dtype=np.float64)
    p_feat = np.asarray(p_feat, dtype=np.float64)
    score = np.asarray(free_energy, dtype=np.float64)
    p = np.clip(0.5 * (p_img + p_feat), 0.0, 1.0)
    table = cost_table() if costs is None else costs
    lam = float(lam)
    out = {}
    for action in ACTIONS:
        benign, melanoma = table[action]
        expected = (1.0 - p) * benign + p * melanoma
        penalty = 0.0 if action == "review" else lam * score
        out[action] = expected + penalty
    return out


def choose_action(p_img, p_feat, free_energy, lam, costs: dict | None = None):
    """The action with the smallest G. Review wins a tie."""
    values = g_values(p_img, p_feat, free_energy, lam, costs)
    stacked = np.stack([np.asarray(values[name]) for name in TIE_ORDER], axis=0)
    picked = np.asarray(TIE_ORDER)[np.argmin(stacked, axis=0)]
    if picked.shape == ():
        return str(picked)
    return picked
