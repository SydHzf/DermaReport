"""ResNet18 melanoma opinion, Monte Carlo Dropout, and temperature scaling.

One network outputs a logit. sigmoid(logit) is P(melanoma). Five seeds form
the ensemble. Dropout stays active for MC_DROPOUT_PASSES at test time, so
each seed is a small cloud of answers rather than one number.

Temperature T is a single positive scalar fit on validation logits only.
P_calibrated = sigmoid(logit / T). T > 1 softens overconfident scores.
Dividing every logit by the same T does not change their order, so AUC
stays the same and ECE is the number that should move.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_resnet(dropout: float = config.MC_DROPOUT_P, pretrained: bool = True) -> nn.Module:
    """ResNet18 with dropout on the features that feed the melanoma logit."""
    from torchvision.models import resnet18

    weights = None
    if pretrained:
        try:
            from torchvision.models import ResNet18_Weights
            weights = ResNet18_Weights.DEFAULT
        except Exception:
            weights = "DEFAULT"
    try:
        net = resnet18(weights=weights)
    except TypeError:
        net = resnet18(pretrained=pretrained)
    in_features = net.fc.in_features
    net.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 1),
    )
    return net


def mc_dropout_on(model: nn.Module) -> None:
    """Eval for the batch-norm running stats. Train only for Dropout."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def roc_auc(labels, scores) -> float:
    """AUC by pairwise comparison. Ties count as half a win."""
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


def expected_calibration_error(probs, labels, n_bins: int = 15) -> float:
    """ECE: average |accuracy - confidence| inside equal-width probability bins."""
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
        accuracy = float(y[mask].mean())
        confidence = float(p[mask].mean())
        ece += (count / len(p)) * abs(accuracy - confidence)
    return float(ece)


def fit_temperature(logits, labels) -> float:
    """One T minimising validation NLL. Never sees the test set."""
    x = torch.as_tensor(logits, dtype=torch.float32).view(-1)
    y = torch.as_tensor(labels, dtype=torch.float32).view(-1)
    log_t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temperature = log_t.exp().clamp(1e-3, 100.0)
        loss = F.binary_cross_entropy_with_logits(x / temperature, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(1e-3, 100.0).detach())


def nll_at_temperature(logits, labels, temperature: float) -> float:
    x = torch.as_tensor(logits, dtype=torch.float32).view(-1)
    y = torch.as_tensor(labels, dtype=torch.float32).view(-1)
    return float(F.binary_cross_entropy_with_logits(x / temperature, y))
