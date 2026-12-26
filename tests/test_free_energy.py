"""KL, F, and the percentile reference. No photos."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dermareport import free_energy


def test_matching_opinions_have_zero_kl():
    assert abs(float(free_energy.bernoulli_kl(0.3, 0.3))) < 1e-12


def test_kl_is_not_symmetric():
    left = float(free_energy.bernoulli_kl(0.9, 0.2))
    right = float(free_energy.bernoulli_kl(0.2, 0.9))
    assert left > 0 and right > 0
    assert abs(left - right) > 0.1


def test_extreme_probabilities_stay_finite():
    value = free_energy.bernoulli_kl(0.0, 1.0)
    assert np.isfinite(value)


def test_free_energy_adds_surprise():
    surprise = 1.5
    score = float(free_energy.free_energy(0.8, 0.2, surprise))
    kl = float(free_energy.bernoulli_kl(0.8, 0.2))
    assert abs(score - (kl + surprise)) < 1e-12


def test_reference_is_the_asked_percentile():
    scores = np.arange(11, dtype=float)
    assert abs(free_energy.percentile_reference(scores, 90) - np.percentile(scores, 90)) < 1e-12


if __name__ == "__main__":
    test_matching_opinions_have_zero_kl()
    test_kl_is_not_symmetric()
    test_extreme_probabilities_stay_finite()
    test_free_energy_adds_surprise()
    test_reference_is_the_asked_percentile()
    print("free energy tests passed")
