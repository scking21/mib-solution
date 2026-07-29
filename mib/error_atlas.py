"""Deterministic packet-state features for counterfactual error analysis.

The public evaluator tells us *which* predictions failed, while the trusted
evidence cache tells us what the runtime could actually see.  This module joins
those views without using case ids as features and describes each packet using
small, reviewable facts: document types, damaged pages, explicit damage
markers, extraction missingness, and the policy terminal.

It is development tooling only.  Runtime adjudication does not import it.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from .cli import DECISIVE, _extract_packet, build_case, evidence_key
from .decide import CLASSES, POINTS
from .policy import Policy

SCORED_FIELDS = (
    "applicant_name",
    "species_code",
    "home_world",
    "visa_class",
    "sponsor_id",
    "arrival_date",
    "declared_purpose",
    "risk_flags",
    "fee_status",
)

DOCUMENT_TYPES = (
    "adjudicator_note",
    "intake_form",
    "biometric_slip",
    "sponsor_attestation",
    "registry_extract",
    "fee_receipt",
)

DAMAGE_MARKERS: dict[str, re.Pattern[str]] = {
    "risk": re.compile(
        r"risk\s+panel\s+(?:missing|illegible|obscured)"
        r"|biometric\w*\s+(?:missing|illegible|obscured)",
        re.I,
    ),
    "arrival": re.compile(
        r"(?:arrival\s+)?date\s+(?:missing|washed\s+out|illegible|obscured)",
        re.I,
    ),
    "fee": re.compile(
        r"fee(?:\s+status)?\s+(?:missing|illegible|obscured|washed\s+out)",
        re.I,
    ),
    "name": re.compile(
        r"(?:applicant\s+)?name\s+(?:missing|cut\s+out|illegible|obscured)",
        re.I,
    ),
    "purpose": re.compile(
        r"(?:declared\s+)?purpose\s+(?:missing|illegible|obscured|washed\s+out)",
        re.I,
    ),
}


def stable_fold(case_id: str, folds: int = 5) -> int:
    """Assign a case to a reproducible fold without numeric-id ordering."""
    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % folds


def _add_threshold_features(
    features: set[str], prefix: str, value: int, thresholds: tuple[int, ...]
) -> None:
    for threshold in thresholds:
        if value >= threshold:
            features.add(f"{prefix}>={threshold}")


def describe_packet(packet, prediction: dict, truth: str, policy: Policy) -> dict:
    """Return one label-bearing atlas row for an already-ingested packet."""
    fields, _agreement = _extract_packet(packet, policy)
    case = build_case(packet.case_id, fields)
    terminal = policy.terminal(case)
    key = evidence_key(terminal, fields)

    doc_counts = Counter(page.doc_type for page in packet.pages)
    page_count = len(packet.pages)
    damaged_pages = sum(page.needs_ocr for page in packet.pages)
    other_pages = doc_counts["other"]
    missing_fields = sum(
        not fields.get(field, ("", 0.0))[0] for field in SCORED_FIELDS
    )
    missing_decisive = sum(
        fields.get(field, ("", 0.0))[1] <= 0 for field in DECISIVE
    )
    visible_text = packet.visible_text
    markers = {
        name for name, pattern in DAMAGE_MARKERS.items()
        if pattern.search(visible_text)
    }

    features: set[str] = {
        f"terminal:{terminal}",
        f"evidence_key:{key}",
    }
    if page_count == 1:
        features.add("packet:one_page")
    if page_count <= 2:
        features.add("packet:two_or_fewer_pages")
    if page_count <= 3:
        features.add("packet:three_or_fewer_pages")
    if page_count >= 4:
        features.add("packet:four_plus_pages")

    for doc_type in DOCUMENT_TYPES:
        if doc_counts[doc_type]:
            features.add(f"has_doc:{doc_type}")
        else:
            features.add(f"missing_doc:{doc_type}")

    if other_pages:
        features.add("doc:other_present")
    if page_count and other_pages * 2 >= page_count:
        features.add("doc:other_at_least_half")

    _add_threshold_features(
        features, "damage:ocr_pages", damaged_pages, (1, 2, 3)
    )
    if page_count and damaged_pages == page_count:
        features.add("damage:all_pages_need_ocr")
    if markers:
        features.add("damage:any_visible_marker")
        features.update(f"damage:{name}_marker" for name in markers)
    if packet.quarantined_text:
        features.add("quarantine:present")
    if packet.had_injection:
        features.add("quarantine:injection")

    _add_threshold_features(
        features, "evidence:missing_fields", missing_fields, (1, 2, 3, 4)
    )
    _add_threshold_features(
        features, "evidence:missing_decisive", missing_decisive, (1, 2)
    )
    if missing_decisive == 0:
        features.add("evidence:all_decisive_read")

    risk_value = fields.get("risk_flags", ("", 0.0))[0] or "none"
    if risk_value == "none":
        features.add("risk:none")
        if not doc_counts["biometric_slip"]:
            features.add("risk:none_without_biometric_page")
        if doc_counts["biometric_slip"] and any(
            page.needs_ocr and page.doc_type == "biometric_slip"
            for page in packet.pages
        ):
            features.add("risk:none_on_damaged_biometric")

    # A few predeclared, semantically meaningful interactions.  Avoid general
    # pair mining: hundreds of arbitrary conjunctions would turn CV into a
    # multiple-comparisons search and invite a public-set-only rule.
    if (
        "risk:none" in features
        and "missing_doc:biometric_slip" in features
        and "damage:ocr_pages>=1" in features
    ):
        features.add("interaction:risk_none_no_biometric_damaged_packet")
    if (
        "terminal:clean" in features
        and "damage:any_visible_marker" in features
    ):
        features.add("interaction:clean_with_damage_marker")
    if (
        "terminal:clean" in features
        and "missing_doc:biometric_slip" in features
    ):
        features.add("interaction:clean_without_biometric_page")

    pred = prediction["adjudication"]
    return {
        "case_id": packet.case_id,
        "truth": truth,
        "prediction": pred,
        "confidence": float(prediction["confidence"]),
        "terminal": terminal,
        "evidence_key": key,
        "features": sorted(features),
        "facts": {
            "page_count": page_count,
            "doc_counts": dict(sorted(doc_counts.items())),
            "damaged_pages": damaged_pages,
            "other_pages": other_pages,
            "missing_fields": missing_fields,
            "missing_decisive": missing_decisive,
            "damage_markers": sorted(markers),
        },
        "classification_points": POINTS[truth][pred],
        "catastrophic_false_approval": truth == "DENIED" and pred == "APPROVED",
    }


def score_feature(
    rows: list[dict],
    feature: str,
    folds: int = 5,
    min_train_support: int = 20,
) -> dict:
    """Score one counterfactual gate on currently-approved cases.

    For each held-out fold, the other folds select the highest-scoring action
    for matching cases.  If support is too small, the fold keeps APPROVED.
    This is a discovery screen, not permission to promote a rule.
    """
    matched = [
        row for row in rows
        if row["prediction"] == "APPROVED" and feature in row["features"]
    ]
    truth_counts = Counter(row["truth"] for row in matched)
    current_raw = sum(POINTS[row["truth"]]["APPROVED"] for row in matched)
    review_raw = sum(POINTS[row["truth"]]["NEEDS_REVIEW"] for row in matched)
    denied_raw = sum(POINTS[row["truth"]]["DENIED"] for row in matched)

    cv_raw = current_raw
    cv_action_counts: Counter[str] = Counter()
    cv_delta_by_fold: list[float] = []
    for fold in range(folds):
        train = [
            row for row in matched
            if stable_fold(row["case_id"], folds) != fold
        ]
        held = [
            row for row in matched
            if stable_fold(row["case_id"], folds) == fold
        ]
        action = "APPROVED"
        if len(train) >= min_train_support:
            totals = {
                candidate: sum(POINTS[row["truth"]][candidate] for row in train)
                for candidate in CLASSES
            }
            # Conservative deterministic tie break.
            order = {"NEEDS_REVIEW": 0, "DENIED": 1, "APPROVED": 2}
            action = min(CLASSES, key=lambda x: (-totals[x], order[x]))
        cv_action_counts[action] += len(held)
        baseline = sum(POINTS[row["truth"]]["APPROVED"] for row in held)
        counterfactual = sum(POINTS[row["truth"]][action] for row in held)
        cv_raw += counterfactual - baseline
        cv_delta_by_fold.append(counterfactual - baseline)

    return {
        "feature": feature,
        "approved_support": len(matched),
        "truth_counts": dict(sorted(truth_counts.items())),
        "false_approvals": truth_counts["DENIED"],
        "current_raw": current_raw,
        "review_raw": review_raw,
        "denied_raw": denied_raw,
        "review_delta_raw": review_raw - current_raw,
        "denied_delta_raw": denied_raw - current_raw,
        "cv_delta_raw": cv_raw - current_raw,
        "cv_delta_classification_points": (cv_raw - current_raw) / 100.0,
        "cv_delta_by_fold": cv_delta_by_fold,
        "cv_action_counts": dict(sorted(cv_action_counts.items())),
    }
