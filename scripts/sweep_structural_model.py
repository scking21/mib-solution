#!/usr/bin/env python3
"""Leakage-safe A/B sweep for packet-level adjudication models.

The runtime posterior table sees only ``policy terminal × evidence bucket``.
This development tool measures whether a small structural model can safely use
more of the evidence the runtime already has: document types, damaged-page
counts, field presence/confidence, and closed-vocabulary values. It deliberately
excludes case ids, paths, applicant names, and sponsor ids.

Fold 4 is a locked confirmation set. Candidate selection uses leave-one-fold-out
predictions on folds 0-3; only the printed winner is evaluated on fold 4.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from mib.cli import (
    DECISIVE,
    _extract_packet,
    build_case,
    evidence_key,
)
from mib.decide import CLASSES, POINTS, decide, fit_posteriors, posterior_for
from mib.error_atlas import DAMAGE_MARKERS, DOCUMENT_TYPES, SCORED_FIELDS, stable_fold
from mib.evidence_cache import packet_from_record
from mib.policy import Policy

LOCKED_FOLD = 4
MIN_POSTERIOR_SUPPORT = 25


def _bucket(value: int, cuts: tuple[int, ...]) -> str:
    for cut in cuts:
        if value <= cut:
            return f"<={cut}"
    return f">{cuts[-1]}"


def structural_features(packet, fields: dict, agreement: dict, terminal: str) -> dict:
    """Return bounded runtime-observable features, excluding identity fields."""
    doc_counts = Counter(page.doc_type for page in packet.pages)
    page_count = len(packet.pages)
    damaged_pages = sum(page.needs_ocr for page in packet.pages)
    visible_chars = sum(page.visible_alnum for page in packet.pages)
    image_count = sum(page.image_count for page in packet.pages)

    out: dict[str, object] = {
        "terminal": terminal,
        "evidence_key": evidence_key(terminal, fields),
        "page_count": _bucket(page_count, (1, 2, 3, 4, 6)),
        "damaged_pages": _bucket(damaged_pages, (0, 1, 2, 3)),
        "other_pages": _bucket(doc_counts["other"], (0, 1, 2, 3)),
        "visible_chars": _bucket(visible_chars, (200, 500, 1000, 2000, 4000)),
        "image_count": _bucket(image_count, (0, 1, 2, 4)),
        "quarantine": bool(packet.quarantined_text),
        "injection": bool(packet.had_injection),
    }

    for doc_type in DOCUMENT_TYPES:
        out[f"doc:{doc_type}"] = _bucket(doc_counts[doc_type], (0, 1, 2))

    for marker, pattern in DAMAGE_MARKERS.items():
        out[f"marker:{marker}"] = bool(pattern.search(packet.visible_text))

    for field in SCORED_FIELDS:
        value, confidence = fields.get(field, ("", 0.0))
        out[f"present:{field}"] = bool(value)
        out[f"confidence:{field}"] = (
            "zero" if confidence <= 0 else "low" if confidence < 0.8 else "high"
        )
        out[f"agreement:{field}"] = _bucket(int(agreement.get(field, 0)), (0, 1, 2))

    # Values are included only for small, policy-relevant vocabularies. Names,
    # ids, raw text, dates, and paths are intentionally excluded.
    for field in (
        "species_code",
        "home_world",
        "visa_class",
        "declared_purpose",
        "fee_status",
    ):
        out[f"value:{field}"] = fields.get(field, ("", 0.0))[0] or "__missing__"

    risk = fields.get("risk_flags", ("", 0.0))[0]
    out["risk:none"] = not risk or risk == "none"
    for flag in filter(None, risk.split("|")):
        if flag != "none":
            out[f"risk:{flag}"] = True

    missing = sum(not fields.get(field, ("", 0.0))[0] for field in SCORED_FIELDS)
    missing_decisive = sum(
        fields.get(field, ("", 0.0))[1] <= 0 for field in DECISIVE
    )
    out["missing_fields"] = _bucket(missing, (0, 1, 2, 3, 4, 6))
    out["missing_decisive"] = _bucket(missing_decisive, (0, 1, 2, 3))
    return out


def load_rows(cache_path: str, labels_path: str) -> list[dict]:
    truth = {
        row["case_id"]: row["adjudication"]
        for row in csv.DictReader(open(labels_path, newline=""))
    }
    policy = Policy.load()
    rows = []
    with open(cache_path) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            if packet.case_id not in truth:
                continue
            fields, agreement = _extract_packet(packet, policy)
            terminal = policy.terminal(build_case(packet.case_id, fields))
            rows.append(
                {
                    "case_id": packet.case_id,
                    "truth": truth[packet.case_id],
                    "terminal": terminal,
                    "evidence_key": evidence_key(terminal, fields),
                    "features": structural_features(
                        packet, fields, agreement, terminal
                    ),
                }
            )
    return rows


def metrics(rows: list[dict], predictions: list[tuple[str, float]]) -> dict:
    raw = 0.0
    briers = []
    cm: Counter[tuple[str, str]] = Counter()
    for row, (label, confidence) in zip(rows, predictions):
        truth = row["truth"]
        raw += POINTS[truth][label]
        briers.append((confidence - float(truth == label)) ** 2)
        cm[(truth, label)] += 1
    n = len(rows)
    classification = 80.0 * raw / (8.0 * n)
    calibration = 20.0 * max(0.0, 1.0 - 2.0 * sum(briers) / n)
    return {
        "n": n,
        "classification": classification,
        "calibration": calibration,
        "combined": classification + calibration,
        "accuracy": sum(cm[(label, label)] for label in CLASSES) / n,
        "false_approvals": cm[("DENIED", "APPROVED")],
    }


def _fit_posterior_table(rows: list[dict]) -> dict:
    key_counts = Counter(row["evidence_key"] for row in rows)
    fitted = fit_posteriors(
        [
            (row["evidence_key"], row["truth"])
            for row in rows
            if key_counts[row["evidence_key"]] >= MIN_POSTERIOR_SUPPORT
        ]
    )
    fitted.update(
        {
            key: value
            for key, value in fit_posteriors(
                [(row["terminal"], row["truth"]) for row in rows]
            ).items()
            if key != "__prior__"
        }
    )
    return fitted


def baseline_predict(train: list[dict], held: list[dict], policy: Policy):
    table = _fit_posterior_table(train)
    result = []
    for row in held:
        posterior = posterior_for(
            table, row["evidence_key"], row["terminal"]
        )
        label, confidence, _ = decide(
            posterior, policy.allowed_labels(row["terminal"])
        )
        result.append((label, confidence))
    return result


def model_specs():
    for c in (0.05, 0.1, 0.25, 0.5, 1.0):
        yield (
            f"logreg:C={c:g}",
            lambda c=c: make_pipeline(
                DictVectorizer(sparse=True),
                LogisticRegression(
                    C=c,
                    max_iter=2000,
                    random_state=8090,
                ),
            ),
        )
    for leaf in (10, 20, 40):
        yield (
            f"rf:leaf={leaf}",
            lambda leaf=leaf: make_pipeline(
                DictVectorizer(sparse=True),
                RandomForestClassifier(
                    n_estimators=400,
                    max_features="sqrt",
                    min_samples_leaf=leaf,
                    class_weight=None,
                    n_jobs=-1,
                    random_state=8090,
                ),
            ),
        )
    for leaf in (10, 20, 40):
        yield (
            f"extra:leaf={leaf}",
            lambda leaf=leaf: make_pipeline(
                DictVectorizer(sparse=True),
                ExtraTreesClassifier(
                    n_estimators=400,
                    max_features="sqrt",
                    min_samples_leaf=leaf,
                    class_weight=None,
                    n_jobs=-1,
                    random_state=8090,
                ),
            ),
        )


def model_predict(model, train: list[dict], held: list[dict], policy: Policy, shrink):
    model.fit(
        [row["features"] for row in train],
        [row["truth"] for row in train],
    )
    probabilities = model.predict_proba([row["features"] for row in held])
    model_classes = list(model.classes_)
    prior_counts = Counter(row["truth"] for row in train)
    prior_total = sum(prior_counts.values()) + len(CLASSES)
    prior = {
        label: (prior_counts[label] + 1.0) / prior_total for label in CLASSES
    }
    result = []
    for row, vector in zip(held, probabilities):
        posterior = {
            label: (1.0 - shrink) * float(vector[model_classes.index(label)])
            + shrink * prior[label]
            for label in CLASSES
        }
        label, confidence, _ = decide(
            posterior, policy.allowed_labels(row["terminal"])
        )
        result.append((label, confidence))
    return result


def discovery_predictions(rows, predictor):
    predicted_rows = []
    predictions = []
    for fold in range(LOCKED_FOLD):
        train = [row for row in rows if stable_fold(row["case_id"]) not in (fold, LOCKED_FOLD)]
        held = [row for row in rows if stable_fold(row["case_id"]) == fold]
        predicted_rows.extend(held)
        predictions.extend(predictor(train, held))
    return predicted_rows, predictions


def print_metrics(name: str, result: dict) -> None:
    print(
        f"{name:24} n={result['n']:3d} "
        f"class={result['classification']:6.2f} "
        f"cal={result['calibration']:5.2f} "
        f"sum={result['combined']:6.2f} "
        f"acc={result['accuracy']:6.1%} "
        f"FA={result['false_approvals']:2d}"
    )


def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()

    rows = load_rows(args.cache, args.labels)
    policy = Policy.load()
    print(f"loaded {len(rows)} rows; fold {LOCKED_FOLD} is locked\n")

    base_rows, base_preds = discovery_predictions(
        rows, lambda train, held: baseline_predict(train, held, policy)
    )
    baseline_result = metrics(base_rows, base_preds)
    print_metrics("baseline:posterior", baseline_result)

    candidates = []
    for name, factory in model_specs():
        for shrink in (0.0, 0.25, 0.5):
            pred_rows, preds = discovery_predictions(
                rows,
                lambda train, held, factory=factory, shrink=shrink: model_predict(
                    factory(), train, held, policy, shrink
                ),
            )
            result = metrics(pred_rows, preds)
            candidate_name = f"{name}:shrink={shrink:g}"
            print_metrics(candidate_name, result)
            candidates.append((result["combined"], candidate_name, factory, shrink, result))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    _, winner_name, winner_factory, winner_shrink, winner_result = candidates[0]
    if winner_result["combined"] <= baseline_result["combined"]:
        print(
            f"\nbest model rejected on discovery: {winner_name} "
            f"({winner_result['combined']:.2f} <= "
            f"{baseline_result['combined']:.2f} posterior baseline)"
        )
    else:
        print(f"\nlocked confirmation candidate: {winner_name}")

    discovery = [
        row for row in rows if stable_fold(row["case_id"]) != LOCKED_FOLD
    ]
    locked = [
        row for row in rows if stable_fold(row["case_id"]) == LOCKED_FOLD
    ]
    print_metrics(
        "baseline:locked",
        metrics(locked, baseline_predict(discovery, locked, policy)),
    )
    print_metrics(
        "winner:locked",
        metrics(
            locked,
            model_predict(
                winner_factory(), discovery, locked, policy, winner_shrink
            ),
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
