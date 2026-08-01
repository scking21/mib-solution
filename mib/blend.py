"""Candidate-trained classifier blended with the deterministic cascade posterior.

This module is the RUNTIME half of lever 4. It exists as a `mib/` module rather
than living in `scripts/` for one non-negotiable reason: `.dockerignore` excludes
`scripts/` from the build context, so a featurizer defined there cannot run in
the container. Having training import `build_features` from here is what
guarantees the model is served the same vectors it was trained on — train/serve
skew in a 64-feature space fails silently and looks like a bad model.

What is permitted, and why this is not a foundation model
---------------------------------------------------------
`EVALUATION.md:70` bans LLMs, VLMs, multimodal foundation models and cloud OCR.
It explicitly allows "small task-specific models, and candidate-trained models".
This is a gradient-boosted tree over 64 hand-specified evidence/coverage/damage
features, fitted offline on the public training set, shipped as a 3.6 MiB
artifact, running on CPU with no network.

Trust boundary
--------------
* No case id, filename, or quarantined/injected text is ever a feature. A model
  given any of those is a leak, not a model.
* `policy.allowed_labels` is still applied ON TOP of the blended posterior, so a
  rule the policy forbids stays forbidden however confident the model is.
* Cases settled by a visible adjudicator finding never reach the model at all —
  they are excluded from training and short-circuited at inference. The
  deterministic path owns them.

Blend weight
------------
0.4, selected out of fold on the challenge payoff matrix, paired against
weight 0 on identical splits over 5 folds x 5 repeats: -2.60 false approvals
(SE 0.87) and +0.110 classification points, improving in 5 of 5 repeats. Past
~0.5 the model swamps the policy prior and the score collapses.
"""

from __future__ import annotations

import hashlib
import pickle  # nosemgrep: avoid-pickle - digest-pinned, see load_blend()
from datetime import date
from pathlib import Path

import numpy as np

SCORED_FIELDS = (
    "applicant_name", "species_code", "home_world", "visa_class", "sponsor_id",
    "arrival_date", "declared_purpose", "risk_flags", "fee_status",
)
DOC_TYPES = (
    "intake_form", "fee_receipt", "biometric_slip", "sponsor_attestation",
    "registry_extract", "adjudicator_note", "other",
)
RISK_VALUES = (
    "none", "illegible_biometrics", "biohazard_red", "planetary_embargo",
    "identity_conflict", "rescinded_denial",
)
FEE_VALUES = ("paid", "waived", "unpaid", "unknown", "")
VISA_VALUES = ("DIP-1", "MED-3", "XW-1", "XW-2", "TRANSIT-7", "")
EPOCH = date(2026, 1, 1)

DEFAULT_BLEND_PATH = Path(__file__).resolve().parent.parent / "rules" / "blend.pkl"


def parse_date(value: str):
    try:
        parts = [int(p) for p in str(value).split("-")]
        return date(*parts)
    except (ValueError, TypeError):
        return None


def build_features(packet, fields: dict, agreement: dict, case) -> dict[str, float]:
    """Feature vector for one packet.

    Takes the already-extracted `fields`/`agreement`/`case` rather than
    re-deriving them. `_extract_packet` is the expensive step and the caller has
    always just run it; recomputing here would double the per-PDF cost against a
    6 s average budget.
    """
    pages = packet.pages
    doc_counts = {d: 0 for d in DOC_TYPES}
    for page in pages:
        doc_counts[page.doc_type] = doc_counts.get(page.doc_type, 0) + 1

    feats: dict[str, float] = {
        "page_count": float(len(pages)),
        "damaged_pages": float(sum(p.needs_ocr for p in pages)),
        "image_pages": float(sum(bool(p.image_count) for p in pages)),
        "quarantined": float(bool(packet.quarantined_text)),
        "injection": float(bool(packet.had_injection)),
        "visible_alnum": float(sum(p.visible_alnum for p in pages)),
        "char_count": float(sum(p.char_count for p in pages)),
        "missing_fields": float(
            sum(not fields.get(f, ("", 0.0))[0] for f in SCORED_FIELDS)
        ),
        "mean_confidence": float(
            np.mean([fields.get(f, ("", 0.0))[1] for f in SCORED_FIELDS])
        ),
        "min_confidence": float(
            min(fields.get(f, ("", 0.0))[1] for f in SCORED_FIELDS)
        ),
        "arrival_trusted": float(case.arrival_date_trusted),
        "risk_evidence_missing": float(bool(case.risk_evidence_missing)),
        "has_finding": float(bool(case.adjudicator_finding)),
        "has_waiver": float(bool(case.has_visible_hardship_waiver)),
        "has_diplomatic_note": float(bool(case.has_diplomatic_note)),
        "has_clean_biohazard": float(bool(case.has_clean_biohazard_check)),
        "sponsor_revoked": float(bool(case.sponsor_revoked_by_document)),
        "error": 0.0,
    }
    for doc, count in doc_counts.items():
        feats[f"doc_{doc}"] = float(count)
    for field in SCORED_FIELDS:
        feats[f"conf_{field}"] = float(fields.get(field, ("", 0.0))[1])
        feats[f"agree_{field}"] = float(agreement.get(field, 0.0))
    for value in RISK_VALUES:
        feats[f"risk_is_{value}"] = float(
            value in (case.risk_flags or "none").split("|")
        )
    for value in FEE_VALUES:
        feats[f"fee_is_{value or 'blank'}"] = float(case.fee_status == value)
    for value in VISA_VALUES:
        feats[f"visa_is_{value or 'blank'}"] = float(case.visa_class == value)

    arrival = parse_date(case.arrival_date)
    receipt = parse_date(case.receipt_date)
    feats["arrival_offset"] = float((arrival - EPOCH).days) if arrival else 0.0
    feats["has_arrival"] = float(arrival is not None)
    feats["has_receipt"] = float(receipt is not None)
    feats["staleness_days"] = (
        float((arrival - receipt).days) if arrival and receipt else 0.0
    )
    return feats


def load_blend(path: Path | str = DEFAULT_BLEND_PATH, *, expected_sha256: str | None = None):
    """Load the blend artifact, or return None if it is not installed.

    Absence is a supported state: the pipeline is fully functional without the
    artifact and falls back to the deterministic posterior, which is exactly
    weight 0. That keeps the 151-test suite and every dev script runnable
    without a 3.6 MiB binary in the tree.

    Corruption is NOT a supported state. If the file exists it must load, match
    its digest when one is pinned, and carry the sklearn version it was fitted
    under — a cross-version sklearn unpickle WARNS rather than errors and still
    returns plausible-looking probabilities, which is the quietest possible way
    to ship a broken model.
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
                "refusing to deserialise"
            )
    artifact = pickle.loads(raw)  # nosemgrep: avoid-pickle - digest checked above

    import sklearn

    fitted_under = artifact.get("sklearn_version")
    if fitted_under != sklearn.__version__:
        raise RuntimeError(
            f"{path}: fitted under scikit-learn {fitted_under}, "
            f"running {sklearn.__version__}. A cross-version unpickle warns "
            "rather than errors and still predicts, so this must fail loudly."
        )
    for key in ("model", "feature_names", "blend_weight", "classes"):
        if key not in artifact:
            raise RuntimeError(f"{path}: artifact missing '{key}'")
    return artifact


def model_probabilities(artifact, features: dict[str, float]
                        ) -> dict[str, float] | None:
    """The model's own calibrated probabilities, before any blending.

    Split out of `blended_posterior` so the correctness calibrator
    (`mib/calibrate.py`) can read the same vector the blend consumed without
    running inference twice or reimplementing the feature ordering.
    """
    if artifact is None:
        return None
    names = artifact["feature_names"]
    vector = np.array([[features.get(n, 0.0) for n in names]], dtype=float)
    proba = artifact["model"].predict_proba(vector)[0]
    return dict(zip(artifact["classes"], (float(p) for p in proba)))


def blended_posterior(artifact, posterior: dict[str, float],
                      features: dict[str, float]) -> dict[str, float]:
    """Convex blend of the model's calibrated probabilities with the posterior.

    Returns the deterministic posterior unchanged when no artifact is loaded, so
    the caller needs no branch and the no-artifact path is provably weight 0.
    """
    if artifact is None:
        return posterior
    weight = float(artifact["blend_weight"])
    model_posterior = model_probabilities(artifact, features)
    blended = {
        label: (1.0 - weight) * posterior.get(label, 0.0)
        + weight * model_posterior.get(label, 0.0)
        for label in set(posterior) | set(model_posterior)
    }
    total = sum(blended.values())
    return {k: v / total for k, v in blended.items()} if total > 0 else posterior
