"""The report page must show the numbers it is given, for every action."""
import numpy as np
import pytest

from dermareport import app, decide, ui

PHOTO = np.full((60, 80, 3), 200, np.uint8)
CONTOURS = [np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]])]


def _result(action="review", score=4.0):
    return {
        "action": action, "p_img": 0.10, "p_feat": 0.30, "score": score, "f_ref": 5.7, "lam": 0.0,
        "values": {"report": 9.64, "review": 1.95, "urgent": 3.0},
        "ensemble_std": 0.02, "mc_std": 0.01,
        "measures": {
            "asymmetry": {"value": 1.0, "band": 2, "edges": [0.24, 0.48], "ratio": 0.7},
            "border": {"value": 2.7, "band": 2, "edges": [1.15, 1.25], "ratio": 1.5},
            "colours": {"value": 6.0, "band": 3, "edges": None, "ratio": 1.5},
            "rel_size": {"value": 0.12, "band": 1, "edges": [0.07, 0.22], "ratio": 1.0},
        },
    }


@pytest.mark.parametrize("action", ["report", "review", "urgent"])
def test_report_names_the_action(action):
    page = ui.report(_result(action), PHOTO, CONTOURS)
    assert f"<strong>{ui.ADVICE[action][0]}</strong>" in page
    assert f"{ui.ACTION_WORDS[action]} (chosen)" in page
    assert page.count("(chosen)") == 1
    assert "20.0%" in page  # average of the two opinions
    assert page.count(ui.DISCLAIMER) == 3


def test_self_check_wording_follows_the_reference():
    assert "Higher than usual" in ui.report(_result(score=5.7), PHOTO, CONTOURS)
    assert "Within the usual range" in ui.report(_result(score=5.6), PHOTO, CONTOURS)


def test_score_limits_match_the_cost_rule():
    review, urgent = ui.score_limits()
    for limit, below, above in ((review, "report", "review"), (urgent, "review", "urgent")):
        assert decide.choose_action(limit - 1e-6, limit - 1e-6, 0.0, 0.0) == below
        assert decide.choose_action(limit + 1e-6, limit + 1e-6, 0.0, 0.0) == above


def test_reasons_name_only_features_that_lean_to_melanoma():
    reasons = " ".join(ui._reasons(_result(), 0.2))
    assert ui.SIGNS["border"] in reasons and ui.SIGNS["colours"] in reasons
    assert ui.SIGNS["asymmetry"] not in reasons and ui.SIGNS["rel_size"] not in reasons
    plain = _result()
    for info in plain["measures"].values():
        info["ratio"] = 1.0
    assert "did not stand out" in " ".join(ui._reasons(plain, 0.2))


def test_no_action_gives_an_all_clear():
    page = ui.report(_result("report"), PHOTO, CONTOURS)
    assert "does not rule out melanoma" in page


@pytest.mark.parametrize("p, colour", [(0.005, "green"), (0.10, "orange"), (0.20, "red"), (1.0, "red")])
def test_scale_explains_the_marker(p, colour):
    scale = ui._zones(p)
    assert f"This photo: {p:.1%}" in scale
    assert f"in the {colour} part" in scale


def test_measurement_scales_label_the_spot():
    page = ui.report(_result(), PHOTO, CONTOURS)
    for text in ("This spot: 2.70", "This spot: 12.0%", "This spot: 6<", "Uneven edge", "This photo: 4.00"):
        assert text in page


def test_problem_text_is_escaped():
    assert "<script>" not in ui.problem("<script>alert(1)</script>")


def test_contours_are_fractions_of_the_photo():
    mask = np.zeros((100, 200), np.uint8)
    mask[25:75, 50:150] = 1
    (line,) = app._contours(mask)
    assert np.allclose(line.min(axis=0), [0.25, 0.25], atol=0.01)
    assert np.allclose(line.max(axis=0), [0.75, 0.75], atol=0.01)
    assert app._contours(np.zeros((10, 10), np.uint8)) == []
