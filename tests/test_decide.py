"""Action costs and G. No photos, λ passed in explicitly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dermareport import decide


def _choose(p, free_energy=0.0, lam=0.0):
    return decide.choose_action(p, p, free_energy, lam)


def test_lambda_must_be_set():
    try:
        decide.choose_action(0.2, 0.2, 0.0, None)
    except ValueError:
        return
    raise AssertionError("unset λ was accepted")


def test_low_probability_is_a_report():
    assert _choose(0.001) == "report"


def test_middle_probability_is_a_review():
    assert _choose(0.05) == "review"


def test_high_probability_is_urgent():
    assert _choose(0.8) == "urgent"


def test_high_free_energy_sends_an_urgent_case_to_review():
    assert decide.choose_action(0.8, 0.8, 10.0, 1.0) == "review"


def test_tie_prefers_review():
    costs = {
        "report": (1.0, 1.0),
        "review": (1.0, 1.0),
        "urgent": (1.0, 1.0),
    }
    assert decide.choose_action(0.4, 0.4, 0.0, 0.0, costs) == "review"


if __name__ == "__main__":
    test_lambda_must_be_set()
    test_low_probability_is_a_report()
    test_middle_probability_is_a_review()
    test_high_probability_is_urgent()
    test_high_free_energy_sends_an_urgent_case_to_review()
    test_tie_prefers_review()
    print("decide tests passed")
