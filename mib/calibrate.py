"""Post-decision correctness calibration of the emitted confidence.

This module is the RUNTIME half of the correctness calibrator researched in
`scripts/sweep_trusted_text_classifier.py` and recorded in `results.tsv` at
`74c52be` (+0.633 combined over the unmodified blend, winning 5 of 5 paired
repeats with grouped template/damage confirmation).

It lives in `mib/` rather than `scripts/` for the same non-negotiable reason as
`mib/blend.py`: `.dockerignore` excludes `scripts/` from the build context, so a
featurizer defined there cannot run in the container. The sweep imports
`build_calibration_features` from here so training and inference share one
implementation — train/serve skew in a 25-column space fails silently and looks
like a weak model.

What this can and cannot do
---------------------------
It changes `confidence` and nothing else. The nine extracted fields and the
adjudication are already final when it runs, and it is given no way to reach
them. That is the invariant the promotion gates check: enabling or disabling the
artifact must leave every field and every adjudication byte-identical.

Cases settled by a visible adjudicator finding bypass it entirely and retain the
baseline confidence, matching how they were excluded from training. The
deterministic path owns those rows end to end.

Why JSON coefficients rather than a pickle
------------------------------------------
The retained candidate is `Ridge(alpha=10.0)`, whose inference is one dot
product. Serialising the coefficients as plain JSON removes both defects that
had to be fixed while wiring `mib/blend.py`: there is no `pickle.load` in the
runtime path, and no scikit-learn version coupling (a cross-version unpickle
warns rather than errors and still returns plausible numbers). The sha256 pin is
kept anyway.

The sweep also measured a 50/50 Ridge + ExtraTrees ensemble at +0.675, i.e.
0.063 better than Ridge alone (`results.tsv:5164b7f`). That was rejected here:
300 trees cannot be expressed as coefficients, so it would reintroduce the
pickle and the version coupling to buy six hundredths of a point.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .decide import CLASSES

DEFAULT_CALIBRATOR_PATH = Path(__file__).resolve().parent.parent / "rules" / "correctness.json"

# Column layout of the feature matrix, in order. This tuple is the contract
# between training and inference: the artifact carries its own copy and
# `load_calibrator` refuses to load one that disagrees. Agreement by
# construction, not by convention — see the module docstring.
FEATURE_ORDER: tuple[str, ...] = (
    *(f"runtime_probability[{label}]" for label in CLASSES),
    *(f"policy_posterior[{label}]" for label in CLASSES),
    *(f"model_probability[{label}]" for label in CLASSES),
    *(f"abs_policy_minus_model[{label}]" for label in CLASSES),
    "confidence",
    "margin",
    "disagreement",
    *(f"confidence_if_predicted[{label}]" for label in CLASSES),
    *(f"margin_if_predicted[{label}]" for label in CLASSES),
    *(f"predicted_is[{label}]" for label in CLASSES),
    "settled",
)


def _as_vector(probabilities: dict[str, float] | None) -> np.ndarray:
    """Order a posterior dict onto CLASSES, treating absence as zero.

    A settled row never reaches the model, so its model probabilities are the
    zero vector at inference exactly as they were during training.
    """
    if not probabilities:
        return np.zeros(len(CLASSES), dtype=float)
    return np.asarray(
        [float(probabilities.get(label, 0.0)) for label in CLASSES], dtype=float
    )


def build_calibration_features(
    runtime_probability: dict[str, float],
    policy_posterior: dict[str, float],
    model_probability: dict[str, float] | None,
    prediction: str,
    confidence: float,
    settled: bool,
) -> np.ndarray:
    """Visible, identity-free features for predicting final correctness.

    Mirrors `confidence_features` in the sweep column for column. No case id,
    filename, page number, or quarantined text participates — every input is a
    number the decision layer has already produced.
    """
    runtime = _as_vector(runtime_probability)
    policy = _as_vector(policy_posterior)
    model = _as_vector(model_probability)

    ordered = np.sort(runtime)
    margin = float(ordered[-1] - ordered[-2]) if len(ordered) >= 2 else 0.0
    disagreement = float(np.abs(policy - model).sum() / 2.0)
    predicted_one_hot = np.asarray(
        [1.0 if prediction == label else 0.0 for label in CLASSES], dtype=float
    )

    features = np.concatenate(
        [
            runtime,
            policy,
            model,
            np.abs(policy - model),
            [float(confidence)],
            [margin],
            [disagreement],
            float(confidence) * predicted_one_hot,
            margin * predicted_one_hot,
            predicted_one_hot,
            [1.0 if settled else 0.0],
        ]
    )
    features = np.clip(
        np.nan_to_num(features, nan=0.0, posinf=1_000_000.0, neginf=-1_000_000.0),
        -1_000_000.0,
        1_000_000.0,
    )
    if features.shape[0] != len(FEATURE_ORDER):
        raise RuntimeError(
            f"built {features.shape[0]} features, FEATURE_ORDER declares "
            f"{len(FEATURE_ORDER)}"
        )
    return features


def load_calibrator(
    path: str | Path = DEFAULT_CALIBRATOR_PATH,
    *,
    expected_sha256: str | None = None,
) -> dict | None:
    """Load the calibrator, tolerating its absence but never its corruption.

    Absence returns None and the caller then emits the baseline confidence —
    provably identical to today's output. A present-but-wrong artifact raises,
    because silently calibrating with the wrong coefficients is the failure mode
    that looks like a modelling result.
    """
    path = Path(path)
    if not path.exists():
        return None

    raw = path.read_bytes()
    if expected_sha256 is not None:
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(
                f"{path}: sha256 {digest} != pinned {expected_sha256}; "
                "refusing to load"
            )

    artifact = json.loads(raw)
    for key in ("feature_order", "coef", "intercept"):
        if key not in artifact:
            raise RuntimeError(f"{path}: artifact missing '{key}'")
    if tuple(artifact["feature_order"]) != FEATURE_ORDER:
        raise RuntimeError(
            f"{path}: feature order does not match mib.calibrate.FEATURE_ORDER. "
            "The artifact was fitted against a different column layout; using it "
            "would silently score the wrong coefficients against each feature."
        )
    if len(artifact["coef"]) != len(FEATURE_ORDER):
        raise RuntimeError(
            f"{path}: {len(artifact['coef'])} coefficients for "
            f"{len(FEATURE_ORDER)} features"
        )
    artifact["_coef"] = np.asarray(artifact["coef"], dtype=float)
    return artifact


def calibrated_confidence(
    artifact: dict | None,
    features: np.ndarray,
    baseline_confidence: float,
) -> float:
    """Ridge correctness probability, or the baseline when disabled.

    Returns `baseline_confidence` unchanged when no artifact is loaded, so the
    caller needs no branch and the no-artifact path is provably inert.
    """
    if artifact is None:
        return float(baseline_confidence)
    value = float(features @ artifact["_coef"] + float(artifact["intercept"]))
    if not np.isfinite(value):
        raise RuntimeError("correctness calibrator produced a non-finite value")
    # The sweep clipped the Ridge output to [0, 1] before scoring it; the caller
    # applies the pipeline's own [0.02, 0.99] clamp afterwards.
    return float(min(1.0, max(0.0, value)))
