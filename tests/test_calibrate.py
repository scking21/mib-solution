"""Tests for the post-decision correctness calibrator.

The equivalence test is the load-bearing one. `scripts/sweep_trusted_text_classifier.py`
now delegates its feature construction to `mib.calibrate`, and the +0.633 combined
result recorded in `results.tsv` was measured against the *original* vectorised
formula. If the delegation changed a single column the selection no longer
applies to what we ship, so the original arithmetic is reproduced here and
asserted bit-identical rather than merely close.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from mib.calibrate import (
    FEATURE_ORDER,
    build_calibration_features,
    calibrated_confidence,
    load_calibrator,
)
from mib.decide import CLASSES


def _original_confidence_features(
    base_probability, oof_posterior, oof_base_model, predictions, confidence, settled
):
    """The pre-refactor implementation, verbatim, as the equivalence oracle."""
    sorted_probability = np.sort(base_probability, axis=1)
    margin = sorted_probability[:, -1] - sorted_probability[:, -2]
    disagreement = np.abs(oof_posterior - oof_base_model).sum(axis=1) / 2.0
    predicted_one_hot = np.column_stack(
        [
            np.asarray([prediction == label for prediction in predictions])
            for label in CLASSES
        ]
    )
    confidence_by_prediction = np.asarray(confidence)[:, None] * predicted_one_hot
    margin_by_prediction = margin[:, None] * predicted_one_hot
    features = np.column_stack(
        [
            base_probability,
            oof_posterior,
            oof_base_model,
            np.abs(oof_posterior - oof_base_model),
            np.asarray(confidence),
            margin,
            disagreement,
            confidence_by_prediction,
            margin_by_prediction,
            predicted_one_hot,
            settled.astype(float),
        ]
    )
    return np.clip(
        np.nan_to_num(features, nan=0.0, posinf=1_000_000.0, neginf=-1_000_000.0),
        -1_000_000.0,
        1_000_000.0,
    )


def _random_batch(rows: int, seed: int):
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.ones(len(CLASSES)), size=rows)
    policy = rng.dirichlet(np.ones(len(CLASSES)), size=rows)
    model = rng.dirichlet(np.ones(len(CLASSES)), size=rows)
    settled = rng.random(rows) < 0.3
    # Settled rows never reach the model, exactly as in training.
    model[settled] = 0.0
    predictions = [CLASSES[i] for i in rng.integers(0, len(CLASSES), size=rows)]
    confidence = rng.random(rows)
    return base, policy, model, predictions, confidence, settled


def test_feature_builder_matches_the_original_vectorised_formula():
    base, policy, model, predictions, confidence, settled = _random_batch(400, 7)
    expected = _original_confidence_features(
        base, policy, model, predictions, confidence, settled
    )
    actual = np.vstack(
        [
            build_calibration_features(
                dict(zip(CLASSES, base[i])),
                dict(zip(CLASSES, policy[i])),
                dict(zip(CLASSES, model[i])),
                predictions[i],
                float(confidence[i]),
                bool(settled[i]),
            )
            for i in range(len(predictions))
        ]
    )
    assert actual.shape == expected.shape == (400, len(FEATURE_ORDER))
    # Bit-identical, not approximate: the same arithmetic in the same order.
    assert np.array_equal(actual, expected)


def test_absent_model_probabilities_are_the_zero_vector():
    """A settled row passes None where training passed a zero row."""
    posterior = dict(zip(CLASSES, (0.6, 0.3, 0.1)))
    with_none = build_calibration_features(
        posterior, posterior, None, "APPROVED", 0.6, True
    )
    with_zeros = build_calibration_features(
        posterior, posterior, dict.fromkeys(CLASSES, 0.0), "APPROVED", 0.6, True
    )
    assert np.array_equal(with_none, with_zeros)


def test_calibration_is_inert_without_an_artifact():
    features = build_calibration_features(
        dict(zip(CLASSES, (0.5, 0.4, 0.1))),
        dict(zip(CLASSES, (0.5, 0.4, 0.1))),
        None,
        "APPROVED",
        0.5,
        False,
    )
    assert calibrated_confidence(None, features, 0.4321) == 0.4321


def test_missing_artifact_loads_as_none(tmp_path):
    assert load_calibrator(tmp_path / "nope.json") is None


def _write(tmp_path, payload):
    path = tmp_path / "correctness.json"
    path.write_text(json.dumps(payload))
    return path


def test_feature_order_mismatch_is_refused(tmp_path):
    path = _write(
        tmp_path,
        {
            "feature_order": ["wrong"] + list(FEATURE_ORDER[1:]),
            "coef": [0.0] * len(FEATURE_ORDER),
            "intercept": 0.0,
        },
    )
    with pytest.raises(RuntimeError, match="feature order"):
        load_calibrator(path)


def test_coefficient_count_mismatch_is_refused(tmp_path):
    path = _write(
        tmp_path,
        {
            "feature_order": list(FEATURE_ORDER),
            "coef": [0.0] * (len(FEATURE_ORDER) - 1),
            "intercept": 0.0,
        },
    )
    with pytest.raises(RuntimeError):
        load_calibrator(path)


def test_digest_mismatch_is_refused(tmp_path):
    path = _write(
        tmp_path,
        {
            "feature_order": list(FEATURE_ORDER),
            "coef": [0.0] * len(FEATURE_ORDER),
            "intercept": 0.5,
        },
    )
    with pytest.raises(RuntimeError, match="sha256"):
        load_calibrator(path, expected_sha256="0" * 64)
    # The true digest loads.
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_calibrator(path, expected_sha256=digest) is not None


def test_output_is_clipped_to_unit_interval(tmp_path):
    path = _write(
        tmp_path,
        {
            "feature_order": list(FEATURE_ORDER),
            "coef": [0.0] * len(FEATURE_ORDER),
            "intercept": 5.0,
        },
    )
    artifact = load_calibrator(path)
    features = np.zeros(len(FEATURE_ORDER))
    assert calibrated_confidence(artifact, features, 0.3) == 1.0

    path2 = tmp_path / "neg.json"
    path2.write_text(
        json.dumps(
            {
                "feature_order": list(FEATURE_ORDER),
                "coef": [0.0] * len(FEATURE_ORDER),
                "intercept": -5.0,
            }
        )
    )
    assert calibrated_confidence(load_calibrator(path2), features, 0.3) == 0.0


def test_runtime_disable_switch_bypasses_calibrator(monkeypatch):
    import mib.cli as cli

    previous = (cli._CALIBRATOR, cli._CALIBRATOR_LOADED)
    try:
        monkeypatch.setenv("MIB_DISABLE_CONFIDENCE_CALIBRATOR", "1")
        cli._CALIBRATOR = object()
        cli._CALIBRATOR_LOADED = False
        assert cli._get_calibrator() is None
    finally:
        cli._CALIBRATOR, cli._CALIBRATOR_LOADED = previous


def test_runtime_invalid_calibrator_falls_back_to_baseline(monkeypatch):
    import mib.cli as cli

    previous = (cli._CALIBRATOR, cli._CALIBRATOR_LOADED)
    original_loader = cli.load_calibrator
    try:
        monkeypatch.delenv("MIB_DISABLE_CONFIDENCE_CALIBRATOR", raising=False)

        def broken_loader(*args, **kwargs):
            raise RuntimeError("bad calibrator")

        cli.load_calibrator = broken_loader
        cli._CALIBRATOR = object()
        cli._CALIBRATOR_LOADED = False
        assert cli._get_calibrator() is None
    finally:
        cli.load_calibrator = original_loader
        cli._CALIBRATOR, cli._CALIBRATOR_LOADED = previous
