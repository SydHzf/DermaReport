"""H1–H4 from the frozen validation policy. Test and BCN are scored once.

Validation chooses two things and nothing else is chosen on the other splits:
the 90th percentile of F, and one λ per clinician-review rate in
config.REFERRAL_RATES. A review is the action `review`. Urgent still sees
the lesion, so it is not a missed melanoma and it is not clinician time.
A missed melanoma is a melanoma whose action is `report`.

The confidence rule, fit on validation only, reviews the least confident
image opinions until it matches the same target rate. Confidence is
max(p_img, 1 - p_img).

    python -m dermareport.evaluate_hypotheses
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import classifier
from . import config
from . import decide
from . import free_energy


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))


def image_opinion(npz_path) -> pd.DataFrame:
    blob = np.load(npz_path, allow_pickle=False)
    temperature = float(blob["temperature"])
    frame = pd.DataFrame({
        "image_id": blob["image_id"].astype(str),
        "split": blob["split"].astype(str),
        "label": blob["label"].astype(int),
        "logit": blob["logit"].astype(np.float64),
        "ensemble_std": blob["ensemble_std"].astype(np.float64),
        "mc_std": blob["mc_std"].astype(np.float64),
    })
    frame["p_img"] = sigmoid(frame["logit"].to_numpy() / temperature)
    frame["temperature"] = temperature
    return frame


def load_joined() -> pd.DataFrame:
    features = pd.read_csv(config.OUT_DIR / "bn_unet.csv")
    features["image_id"] = features["image_id"].astype(str)
    opinions = pd.concat([
        image_opinion(config.OUT_DIR / "predictions_isic.npz"),
        image_opinion(config.OUT_DIR / "predictions_bcn.npz"),
    ], ignore_index=True)
    # The feature file says "external" for BCN. The prediction file does too.
    merged = opinions.merge(
        features[["image_id", "p_feat", "surprise"]],
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    merged["F"] = free_energy.free_energy(
        merged["p_img"].to_numpy(),
        merged["p_feat"].to_numpy(),
        merged["surprise"].to_numpy(),
    )
    return merged


def review_rate(actions) -> float:
    return float(np.mean(np.asarray(actions) == "review"))


def missed_per_100(labels, actions) -> float:
    labels = np.asarray(labels).astype(int)
    actions = np.asarray(actions)
    if len(labels) == 0:
        return float("nan")
    misses = np.sum((labels == 1) & (actions == "report"))
    return 100.0 * float(misses) / float(len(labels))


def fit_lambda(p_img, p_feat, score, target: float) -> tuple[float, float]:
    """λ whose validation review rate is closest to target. Val arrays only."""
    def rate(lam: float) -> float:
        return review_rate(decide.choose_action(p_img, p_feat, score, lam))

    grid = np.concatenate([np.array([0.0]), np.logspace(-4, 3, 57)])
    rates = np.array([rate(float(lam)) for lam in grid])
    pick = int(np.argmin(np.abs(rates - target)))
    # Review count cannot fall as λ grows, so a local step is enough to settle.
    lam = float(grid[pick])
    step = lam * 0.25 if lam > 0 else 0.01
    for _ in range(12):
        neighbors = [max(0.0, lam - step), lam, lam + step]
        neighbor_rates = [rate(value) for value in neighbors]
        best = int(np.argmin([abs(value - target) for value in neighbor_rates]))
        lam = float(neighbors[best])
        step *= 0.5
    return lam, rate(lam)


def confidence_threshold(p_img, target: float) -> tuple[float, float]:
    """Review the least confident opinions. Threshold is a validation quantile."""
    confidence = np.maximum(p_img, 1.0 - p_img)
    # At least this fraction should fall below the threshold.
    threshold = float(np.quantile(confidence, target))
    rate = float(np.mean(confidence <= threshold))
    return threshold, rate


def confidence_actions(p_img, threshold: float) -> np.ndarray:
    confidence = np.maximum(p_img, 1.0 - p_img)
    actions = np.where(p_img >= 0.5, "urgent", "report").astype(object)
    actions[confidence <= threshold] = "review"
    return actions


def expected_random_missed_per_100(labels, p_img, review_fraction: float) -> float:
    """Expected misses if the same fraction is reviewed at random.

    A melanoma is a miss only when the image opinion is below 0.5 and the
    random draw does not review it. One unlucky draw is not the comparison.
    """
    labels = np.asarray(labels).astype(int)
    p_img = np.asarray(p_img, dtype=np.float64)
    if len(labels) == 0:
        return float("nan")
    missable = float(np.sum((labels == 1) & (p_img < 0.5)))
    stay = 1.0 - float(np.clip(review_fraction, 0.0, 1.0))
    return 100.0 * missable * stay / float(len(labels))


def bootstrap_stat(labels, actions, rng: np.random.Generator, n: int = config.BOOTSTRAP_RESAMPLES):
    point = missed_per_100(labels, actions)
    draws = np.empty(n, dtype=np.float64)
    size = len(labels)
    for i in range(n):
        index = rng.integers(0, size, size)
        draws[i] = missed_per_100(labels[index], actions[index])
    low, high = np.percentile(draws, [2.5, 97.5])
    return point, float(low), float(high)


def domain_auc(isic_score, bcn_score) -> float:
    """How well a larger score marks a BCN image rather than an ISIC test image."""
    scores = np.concatenate([isic_score, bcn_score])
    labels = np.concatenate([
        np.zeros(len(isic_score), dtype=int),
        np.ones(len(bcn_score), dtype=int),
    ])
    return classifier.roc_auc(labels, scores)


def uncertainty_of_opinion(p_img) -> np.ndarray:
    p = np.clip(np.asarray(p_img, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def main() -> None:
    table = load_joined()
    counts = table.groupby("split").size().to_dict()
    print("joined", {key: int(value) for key, value in counts.items()})
    val = table[table["split"] == "val"]
    if len(val) == 0:
        raise SystemExit("Validation rows are missing. F and λ cannot be chosen.")
    temperature = float(val["temperature"].iloc[0])
    f_ref = free_energy.percentile_reference(val["F"].to_numpy())
    policies = []
    for target in config.REFERRAL_RATES:
        lam, achieved = fit_lambda(
            val["p_img"].to_numpy(),
            val["p_feat"].to_numpy(),
            val["F"].to_numpy(),
            target,
        )
        threshold, conf_rate = confidence_threshold(val["p_img"].to_numpy(), target)
        policies.append({
            "target_review_rate": target,
            "lambda": lam,
            "val_review_rate": achieved,
            "confidence_threshold": threshold,
            "val_confidence_review_rate": conf_rate,
        })
        print(
            f"val target {target:.0%}  λ {lam:.4f}  review {achieved:.1%}"
            f"  confidence threshold {threshold:.4f}  review {conf_rate:.1%}"
        )

    policy_path = config.OUT_DIR / "validation_policy.json"
    policy_path.write_text(json.dumps({
        "temperature": temperature,
        "f_ref_percentile": config.F_REF_PERCENTILE,
        "f_ref": f_ref,
        "f_val_mean": float(val["F"].mean()),
        "referral_definition": "action == review",
        "missed_melanoma": "label == melanoma and action == report",
        "policies": policies,
    }, indent=2))
    print("wrote", policy_path)
    print(f"F 90th percentile on validation {f_ref:.4f} nats")

    rng = np.random.default_rng(config.SEED)
    rows = []
    for split in ("val", "test", "external"):
        part = table[table["split"] == split]
        labels = part["label"].to_numpy()
        p_img = part["p_img"].to_numpy()
        p_cal = part["p_img"].to_numpy()
        rows.append({
            "split": split,
            "rule": "calibration",
            "target_review_rate": None,
            "review_rate": None,
            "missed_per_100": None,
            "ci_low": None,
            "ci_high": None,
            "auc": classifier.roc_auc(labels, p_cal),
            "ece": classifier.expected_calibration_error(p_cal, labels),
            "brier": float(np.mean((p_cal - labels) ** 2)),
            "mean_F": float(part["F"].mean()),
            "median_F": float(part["F"].median()),
        })
        for policy in policies:
            g_actions = decide.choose_action(
                p_img, part["p_feat"].to_numpy(), part["F"].to_numpy(), policy["lambda"],
            )
            c_actions = confidence_actions(p_img, policy["confidence_threshold"])
            g_rate = review_rate(g_actions)
            for rule, actions in (("G", g_actions), ("confidence", c_actions)):
                point, low, high = bootstrap_stat(labels, actions, rng)
                rows.append({
                    "split": split,
                    "rule": rule,
                    "target_review_rate": policy["target_review_rate"],
                    "lambda": policy["lambda"] if rule == "G" else None,
                    "review_rate": review_rate(actions),
                    "missed_per_100": point,
                    "ci_low": low,
                    "ci_high": high,
                    "auc": None,
                    "ece": None,
                    "brier": None,
                    "mean_F": float(part["F"].mean()),
                    "median_F": float(part["F"].median()),
                })
            random_point = expected_random_missed_per_100(labels, p_img, g_rate)
            random_draws = np.empty(config.BOOTSTRAP_RESAMPLES, dtype=np.float64)
            size = len(labels)
            for i in range(config.BOOTSTRAP_RESAMPLES):
                index = rng.integers(0, size, size)
                random_draws[i] = expected_random_missed_per_100(labels[index], p_img[index], g_rate)
            random_low, random_high = np.percentile(random_draws, [2.5, 97.5])
            rows.append({
                "split": split,
                "rule": "random",
                "target_review_rate": policy["target_review_rate"],
                "lambda": None,
                "review_rate": g_rate,
                "missed_per_100": random_point,
                "ci_low": float(random_low),
                "ci_high": float(random_high),
                "auc": None,
                "ece": None,
                "brier": None,
                "mean_F": float(part["F"].mean()),
                "median_F": float(part["F"].median()),
            })

    test = table[table["split"] == "test"]
    external = table[table["split"] == "external"]
    shift = {
        "F_auc_bcn_vs_isic_test": domain_auc(test["F"].to_numpy(), external["F"].to_numpy()),
        "entropy_auc_bcn_vs_isic_test": domain_auc(
            uncertainty_of_opinion(test["p_img"]),
            uncertainty_of_opinion(external["p_img"]),
        ),
        "mean_F_test": float(test["F"].mean()),
        "mean_F_bcn": float(external["F"].mean()),
        "mean_F_val": float(val["F"].mean()),
    }
    result = pd.DataFrame(rows)
    result_path = config.OUT_DIR / "h1_h4.csv"
    result.to_csv(result_path, index=False)
    shift_path = config.OUT_DIR / "h3_shift.json"
    shift_path.write_text(json.dumps(shift, indent=2))
    print("wrote", result_path)
    print("wrote", shift_path)
    print(
        f"H3  mean F val {shift['mean_F_val']:.3f}  test {shift['mean_F_test']:.3f}"
        f"  BCN {shift['mean_F_bcn']:.3f}"
    )
    print(
        f"H3  BCN-vs-test AUC  F {shift['F_auc_bcn_vs_isic_test']:.3f}"
        f"  entropy {shift['entropy_auc_bcn_vs_isic_test']:.3f}"
    )
    show = result[result["rule"].isin(["G", "confidence", "random", "calibration"])]
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
