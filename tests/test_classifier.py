"""Temperature, ECE, and Monte Carlo Dropout. No real photos."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch


def test_auc_perfect_and_tied():
    from dermareport import classifier

    labels = np.array([0, 0, 1, 1])
    assert abs(classifier.roc_auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-9
    assert abs(classifier.roc_auc(labels, np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9


def test_ece_is_zero_when_confidence_matches_accuracy():
    from dermareport import classifier

    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    assert classifier.expected_calibration_error(probs, labels) < 1e-9


def test_temperature_softens_overconfident_logits():
    from dermareport import classifier

    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    logits = np.array([-8, -8, 8, -8, 8, 8], dtype=np.float32)
    temperature = classifier.fit_temperature(logits, labels)
    before = classifier.nll_at_temperature(logits, labels, 1.0)
    after = classifier.nll_at_temperature(logits, labels, temperature)
    assert temperature > 1.0
    assert after < before
    raw = 1 / (1 + np.exp(-logits))
    scaled = 1 / (1 + np.exp(-logits / temperature))
    assert abs(classifier.roc_auc(labels, raw) - classifier.roc_auc(labels, scaled)) < 1e-9


def test_mc_dropout_changes_the_logit():
    from dermareport import classifier

    torch.manual_seed(0)
    model = classifier.build_resnet(dropout=0.5, pretrained=False)
    classifier.mc_dropout_on(model)
    x = torch.randn(2, 3, 64, 64)
    a = model(x)
    b = model(x)
    assert a.shape == (2, 1)
    assert not torch.allclose(a, b)


if __name__ == "__main__":
    test_auc_perfect_and_tied()
    test_ece_is_zero_when_confidence_matches_accuracy()
    test_temperature_softens_overconfident_logits()
    test_mc_dropout_changes_the_logit()
    print("classifier tests passed")
