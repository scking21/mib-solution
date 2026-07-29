#!/usr/bin/env python3
"""Locked comparison of transferable techniques disclosed by public leaders.

This is a development-only experiment.  It tests three predeclared hypotheses
against the current fold-local posterior baseline:

1. ``layout``: a strict visible-evidence review-to-approval rule requiring
   DIP-1/XW-2, paid $809, explicit clean risk evidence, a trusted arrival date,
   and exact registry/applicant agreement.
2. ``geometry``: fold-local posterior probabilities, per-action expected
   values, the expected-value margin, policy masks, terminal, and evidence
   bucket.
3. ``provenance``: per-field authority, source count, extraction path, and
   conflict shape derived from already-trusted structured evidence.

The learned candidates use the current HGB + isotonic estimator and the frozen
0.4 blend weight.  No weight, threshold, or feature is selected from the output
of this run.  A same-width deterministic noise candidate is included as a
negative control.  Visible adjudicator findings remain on the deterministic
path and never receive model or layout overrides.

Important limitation: the layout hypothesis was disclosed by competitors who
developed against the same public 1,000 labels.  Cross-validation measures the
implementation, but cannot turn that externally selected rule into an
independent discovery.  Treat it as a candidate for private transfer, not as a
confirmed gain.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.blend import SCORED_FIELDS, build_features
from mib.cli import (
    SENTINEL_SPONSOR,
    _extract_packet,
    _pages_for_active_case,
    build_case,
    evidence_key,
)
from mib.decide import CLASSES, POINTS, decide, expected_points, fit_posteriors, posterior_for
from mib.evidence_cache import packet_from_record
from mib.extract import extract_fields
from mib.policy import Policy, parse_flags


MIN_SUPPORT = 25
BLEND_WEIGHT = 0.4
LAYOUT_CONFIDENCE = 0.61
ESTIMATOR_KWARGS = dict(
    max_iter=200,
    learning_rate=0.06,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    l2_regularization=1.0,
)
CALIBRATION_KWARGS = dict(method="isotonic", cv=3)

_AMOUNT_809 = re.compile(r"(?:Amount\s*[:|]?\s*)?\$\s*809(?:[.,]00)?", re.I)
_REGISTRY_NAME = re.compile(
    r"Registry[ \t]+Name[ \t]*:?[ \t]*"
    r"([A-Z][A-Za-z'-]+[ \t]+[A-Z][A-Za-z'-]+)",
    re.I,
)
_APPLICANT_NAME = re.compile(
    r"Applicant[ \t]*:?[ \t]*"
    r"([A-Z][A-Za-z'-]+[ \t]+[A-Z][A-Za-z'-]+)",
    re.I,
)
_EXPLICIT_RISK_NONE = re.compile(
    r"(?:Observed\s+Flags|Risk\s+Flags?)\s*:?\s*(?:none|clear)\b",
    re.I,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_both(rows: list[tuple[str, str, str]]) -> dict[str, dict[str, float]]:
    """Fit conditioned evidence keys and bare terminals with runtime support."""
    key_counts = Counter(key for key, _, _ in rows)
    fitted = fit_posteriors(
        [(key, truth) for key, _, truth in rows if key_counts[key] >= MIN_SUPPORT]
    )
    fitted.update(
        {
            terminal: dist
            for terminal, dist in fit_posteriors(
                [(terminal, truth) for _, terminal, truth in rows]
            ).items()
            if terminal != "__prior__"
        }
    )
    return fitted


def _normalise_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z' -]", " ", value)
    return " ".join(value.casefold().split())


def layout_signals(packet, case) -> dict[str, object]:
    """Return label-free signals for the frozen strict layout candidate."""
    pages = _pages_for_active_case(packet)
    trusted_text = "\n".join(page.text for page in pages)
    registry_names = {
        name
        for raw in _REGISTRY_NAME.findall(trusted_text)
        if (name := _normalise_name(raw))
    }
    applicant_names = {
        name
        for raw in _APPLICANT_NAME.findall(trusted_text)
        if (name := _normalise_name(raw))
    }
    doc_types = {page.doc_type for page in pages}
    required_docs = {
        "intake_form",
        "registry_extract",
        "fee_receipt",
        "biometric_slip",
    }
    reasons = {
        "eligible_visa": case.visa_class in {"DIP-1", "XW-2"},
        "paid": case.fee_status == "paid",
        "amount_809": bool(_AMOUNT_809.search(trusted_text)),
        "risk_value_clean": not parse_flags(case.risk_flags),
        "risk_explicit_clean": bool(_EXPLICIT_RISK_NONE.search(trusted_text)),
        "risk_evidence_present": not case.risk_evidence_missing,
        "arrival_trusted": bool(case.arrival_date and case.arrival_date_trusted),
        "purpose_safe": case.declared_purpose not in {"medical consult", "transit"},
        "sponsor_safe": (
            case.visa_class == "DIP-1"
            or (
                case.sponsor_id not in {"", SENTINEL_SPONSOR}
                and case.sponsor_id not in case.extras.get("revoked_sponsors", set())
            )
        ),
        "name_consensus": (
            len(registry_names) == 1
            and len(applicant_names) == 1
            and registry_names == applicant_names
        ),
        "core_documents": required_docs.issubset(doc_types),
        "no_finding": not bool(case.adjudicator_finding),
    }
    return {
        "eligible": all(reasons.values()),
        "reasons": reasons,
        "registry_names": sorted(registry_names),
        "applicant_names": sorted(applicant_names),
    }


def provenance_features(packet, policy: Policy) -> dict[str, float]:
    """Structured provenance absent from the current 64-feature vector."""
    observations: dict[str, list[tuple[str, str, int, bool]]] = {
        field: [] for field in SCORED_FIELDS
    }
    for page in _pages_for_active_case(packet):
        if not page.text.strip():
            continue
        page_fields = extract_fields(page.text, policy, words=page.words)
        if page.doc_type not in {"intake_form", "sponsor_attestation", "other"}:
            page_fields["declared_purpose"] = ("", 0.0)
        for field in SCORED_FIELDS:
            value = page_fields.get(field, ("", 0.0))[0]
            if value:
                observations[field].append(
                    (value, page.doc_type, page.authority, not page.needs_ocr)
                )

    out: dict[str, float] = {}
    for field, values in observations.items():
        unique_values = {value.casefold() for value, _, _, _ in values}
        sources = {source for _, source, _, _ in values}
        out[f"prov_obs_{field}"] = float(len(values))
        out[f"prov_sources_{field}"] = float(len(sources))
        out[f"prov_authority_{field}"] = float(
            min((authority for _, _, authority, _ in values), default=7)
        )
        out[f"prov_native_{field}"] = float(
            sum(native for _, _, _, native in values)
        )
        out[f"prov_ocr_{field}"] = float(
            sum(not native for _, _, _, native in values)
        )
        out[f"prov_conflicts_{field}"] = float(max(0, len(unique_values) - 1))
    return out


def geometry_features(
    posterior: dict[str, float],
    terminal: str,
    key: str,
    policy: Policy,
) -> dict[str, float]:
    """Fold-local policy geometry; posterior must not contain held-out labels."""
    allowed = policy.allowed_labels(terminal)
    chosen, _, evs = decide(posterior, allowed)
    ordered = sorted((evs[label], label) for label in allowed)
    gap = ordered[-1][0] - ordered[-2][0] if len(ordered) > 1 else 0.0
    out: dict[str, float] = {
        f"geom_p_{label}": float(posterior.get(label, 0.0)) for label in CLASSES
    }
    out.update({f"geom_ev_{label}": float(evs[label]) for label in CLASSES})
    out["geom_ev_gap"] = float(gap)
    out.update({f"geom_allowed_{label}": float(label in allowed) for label in CLASSES})
    out.update({f"geom_chosen_{label}": float(label == chosen) for label in CLASSES})
    out[f"geom_terminal_{terminal}"] = 1.0
    bucket = key.rsplit("|", 1)[-1] if "|" in key else "unknown"
    out[f"geom_bucket_{bucket}"] = 1.0
    return out


def metrics(truth: np.ndarray, predictions: list[str], confidence: list[float]) -> dict:
    raw = sum(POINTS[t][p] for t, p in zip(truth, predictions))
    correct = np.array([t == p for t, p in zip(truth, predictions)], dtype=float)
    conf = np.asarray(confidence, dtype=float)
    brier = float(np.mean((conf - correct) ** 2))
    return {
        "classification": float(80.0 * raw / (8.0 * len(truth))),
        "calibration": float(20.0 * max(0.0, 1.0 - 2.0 * brier)),
        "combined": float(
            80.0 * raw / (8.0 * len(truth))
            + 20.0 * max(0.0, 1.0 - 2.0 * brier)
        ),
        "brier": brier,
        "accuracy": float(correct.mean()),
        "false_approvals": int(
            sum(t == "DENIED" and p == "APPROVED" for t, p in zip(truth, predictions))
        ),
        "conservative_reviews": int(
            sum(
                p == "NEEDS_REVIEW" and t != "NEEDS_REVIEW"
                for t, p in zip(truth, predictions)
            )
        ),
    }


def predict_from_probabilities(
    probabilities: np.ndarray,
    terminals: np.ndarray,
    settled: np.ndarray,
    baseline_probabilities: np.ndarray,
    policy: Policy,
) -> tuple[list[str], list[float]]:
    predictions: list[str] = []
    confidence: list[float] = []
    for index in range(len(probabilities)):
        row = baseline_probabilities[index] if settled[index] else probabilities[index]
        posterior = {label: float(row[pos]) for pos, label in enumerate(CLASSES)}
        label, conf, _ = decide(posterior, policy.allowed_labels(terminals[index]))
        predictions.append(label)
        confidence.append(float(conf))
    return predictions, confidence


def apply_layout_candidate(
    predictions: list[str],
    confidence: list[float],
    eligible: np.ndarray,
    settled: np.ndarray,
) -> tuple[list[str], list[float], list[int]]:
    out_predictions = list(predictions)
    out_confidence = list(confidence)
    changed: list[int] = []
    for index in range(len(out_predictions)):
        if (
            eligible[index]
            and not settled[index]
            and out_predictions[index] == "NEEDS_REVIEW"
        ):
            out_predictions[index] = "APPROVED"
            out_confidence[index] = LAYOUT_CONFIDENCE
            changed.append(index)
    return out_predictions, out_confidence, changed


def fit_model_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_settled: np.ndarray,
    test_x: np.ndarray,
    random_state: int,
) -> np.ndarray:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier

    fit_mask = ~train_settled
    model = CalibratedClassifierCV(
        HistGradientBoostingClassifier(
            random_state=random_state,
            **ESTIMATOR_KWARGS,
        ),
        **CALIBRATION_KWARGS,
    )
    model.fit(train_x[fit_mask], train_y[fit_mask])
    probabilities = model.predict_proba(test_x)
    order = [list(model.classes_).index(label) for label in CLASSES]
    return probabilities[:, order]


def matrix(rows: list[dict[str, float]], names: list[str]) -> np.ndarray:
    return np.asarray(
        [[float(row.get(name, 0.0)) for name in names] for row in rows],
        dtype=float,
    )


def summarise(repeats: list[dict]) -> dict:
    keys = (
        "classification",
        "calibration",
        "combined",
        "brier",
        "accuracy",
        "false_approvals",
        "conservative_reviews",
    )
    summary = {key: float(np.mean([row[key] for row in repeats])) for key in keys}
    for key in ("classification", "calibration", "combined", "false_approvals"):
        values = np.asarray([row[key] for row in repeats], dtype=float)
        summary[f"{key}_se"] = (
            float(values.std(ddof=1) / math.sqrt(len(values)))
            if len(values) > 1
            else 0.0
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    from sklearn.model_selection import StratifiedKFold

    policy = Policy.load()
    truth_by_id = {
        row["case_id"]: row["adjudication"]
        for row in csv.DictReader(args.labels.open(newline=""))
    }

    case_ids: list[str] = []
    packets = []
    base_rows: list[dict[str, float]] = []
    provenance_rows: list[dict[str, float]] = []
    keys: list[str] = []
    terminals: list[str] = []
    layout_rows: list[dict[str, object]] = []
    with args.cache.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            if packet.case_id not in truth_by_id:
                continue
            if packet.error:
                fields, agreement = {}, {}
                case = build_case(packet.case_id, fields)
                terminal = "unreadable"
                key = "unreadable"
                base = {"error": 1.0}
            else:
                fields, agreement = _extract_packet(packet, policy)
                case = build_case(packet.case_id, fields)
                terminal = policy.terminal(case)
                key = evidence_key(terminal, fields)
                base = build_features(packet, fields, agreement, case)
            case.extras["revoked_sponsors"] = (
                policy.revoked_sponsors | policy.inferred_revoked_sponsors
            )
            case_ids.append(packet.case_id)
            packets.append(packet)
            base_rows.append(base)
            provenance_rows.append(provenance_features(packet, policy))
            keys.append(key)
            terminals.append(terminal)
            layout_rows.append(layout_signals(packet, case))

    y = np.asarray([truth_by_id[case_id] for case_id in case_ids])
    keys_array = np.asarray(keys)
    terminals_array = np.asarray(terminals)
    settled = np.asarray(
        [row.get("has_finding", 0.0) > 0 for row in base_rows], dtype=bool
    )
    layout_eligible = np.asarray(
        [bool(row["eligible"]) for row in layout_rows], dtype=bool
    )

    base_names = sorted({name for row in base_rows for name in row})
    provenance_names = sorted(
        {name for row in provenance_rows for name in row}
    )
    static_base = matrix(base_rows, base_names)
    static_provenance = matrix(
        [
            base | provenance
            for base, provenance in zip(base_rows, provenance_rows)
        ],
        base_names + provenance_names,
    )
    rng = np.random.default_rng(8090)
    noise_names = [f"noise_{index:02d}" for index in range(24)]
    noise_values = rng.normal(size=(len(y), len(noise_names)))
    static_noise = np.column_stack([static_base, noise_values])

    print(
        f"{len(y)} rows; {len(base_names)} base features; "
        f"{len(provenance_names)} provenance features; "
        f"{settled.sum()} finding-settled; "
        f"{layout_eligible.sum()} layout-eligible",
        file=sys.stderr,
    )

    result_rows: dict[str, list[dict]] = {
        name: []
        for name in (
            "posterior",
            "base_blend",
            "geometry_blend",
            "provenance_blend",
            "noise_blend",
            "layout_on_base_blend",
        )
    }
    layout_changes: list[dict] = []

    for repeat in range(args.repeats):
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=1000 + repeat,
        )
        oof_posterior = np.zeros((len(y), len(CLASSES)), dtype=float)
        oof_base_model = np.zeros_like(oof_posterior)
        oof_geometry_model = np.zeros_like(oof_posterior)
        oof_provenance_model = np.zeros_like(oof_posterior)
        oof_noise_model = np.zeros_like(oof_posterior)

        for outer_fold, (train_idx, test_idx) in enumerate(
            splitter.split(static_base, y)
        ):
            outer_table = fit_both(
                [
                    (keys_array[index], terminals_array[index], y[index])
                    for index in train_idx
                ]
            )
            test_geometry_rows: list[dict[str, float]] = []
            for index in test_idx:
                posterior = posterior_for(
                    outer_table,
                    keys_array[index],
                    terminals_array[index],
                )
                oof_posterior[index] = [
                    posterior.get(label, 0.0) for label in CLASSES
                ]
                test_geometry_rows.append(
                    geometry_features(
                        posterior,
                        terminals_array[index],
                        keys_array[index],
                        policy,
                    )
                )

            # Cross-fitted stack features for the outer-training rows.  A row's
            # own label never contributes to its posterior geometry.
            train_geometry_by_index: dict[int, dict[str, float]] = {}
            inner_splitter = StratifiedKFold(
                n_splits=args.folds,
                shuffle=True,
                random_state=20000 + repeat * 100 + outer_fold,
            )
            outer_y = y[train_idx]
            for inner_train_pos, inner_valid_pos in inner_splitter.split(
                train_idx, outer_y
            ):
                inner_train_idx = train_idx[inner_train_pos]
                inner_valid_idx = train_idx[inner_valid_pos]
                inner_table = fit_both(
                    [
                        (keys_array[index], terminals_array[index], y[index])
                        for index in inner_train_idx
                    ]
                )
                for index in inner_valid_idx:
                    posterior = posterior_for(
                        inner_table,
                        keys_array[index],
                        terminals_array[index],
                    )
                    train_geometry_by_index[index] = geometry_features(
                        posterior,
                        terminals_array[index],
                        keys_array[index],
                        policy,
                    )

            train_geometry_rows = [
                train_geometry_by_index[index] for index in train_idx
            ]
            geometry_names = sorted(
                {
                    name
                    for row in train_geometry_rows + test_geometry_rows
                    for name in row
                }
            )
            geometry_train = np.column_stack(
                [
                    static_base[train_idx],
                    matrix(train_geometry_rows, geometry_names),
                ]
            )
            geometry_test = np.column_stack(
                [
                    static_base[test_idx],
                    matrix(test_geometry_rows, geometry_names),
                ]
            )

            random_state = 30000 + repeat * 100 + outer_fold
            oof_base_model[test_idx] = fit_model_predict(
                static_base[train_idx],
                y[train_idx],
                settled[train_idx],
                static_base[test_idx],
                random_state,
            )
            oof_geometry_model[test_idx] = fit_model_predict(
                geometry_train,
                y[train_idx],
                settled[train_idx],
                geometry_test,
                random_state,
            )
            oof_provenance_model[test_idx] = fit_model_predict(
                static_provenance[train_idx],
                y[train_idx],
                settled[train_idx],
                static_provenance[test_idx],
                random_state,
            )
            oof_noise_model[test_idx] = fit_model_predict(
                static_noise[train_idx],
                y[train_idx],
                settled[train_idx],
                static_noise[test_idx],
                random_state,
            )

        posterior_predictions, posterior_confidence = predict_from_probabilities(
            oof_posterior,
            terminals_array,
            settled,
            oof_posterior,
            policy,
        )
        result_rows["posterior"].append(
            metrics(y, posterior_predictions, posterior_confidence)
        )

        candidate_outputs: dict[str, tuple[list[str], list[float]]] = {}
        for name, model_probabilities in (
            ("base_blend", oof_base_model),
            ("geometry_blend", oof_geometry_model),
            ("provenance_blend", oof_provenance_model),
            ("noise_blend", oof_noise_model),
        ):
            blended = (
                (1.0 - BLEND_WEIGHT) * oof_posterior
                + BLEND_WEIGHT * model_probabilities
            )
            predictions, confidence = predict_from_probabilities(
                blended,
                terminals_array,
                settled,
                oof_posterior,
                policy,
            )
            candidate_outputs[name] = (predictions, confidence)
            result_rows[name].append(metrics(y, predictions, confidence))

        layout_predictions, layout_confidence, changed = apply_layout_candidate(
            *candidate_outputs["base_blend"],
            layout_eligible,
            settled,
        )
        result_rows["layout_on_base_blend"].append(
            metrics(y, layout_predictions, layout_confidence)
        )
        layout_changes.append(
            {
                "repeat": repeat,
                "n_changed": len(changed),
                "truth": dict(Counter(y[index] for index in changed)),
                "case_ids": [case_ids[index] for index in changed],
            }
        )

    summaries = {name: summarise(rows) for name, rows in result_rows.items()}
    baseline = summaries["base_blend"]
    deltas = {
        name: {
            "classification": summary["classification"]
            - baseline["classification"],
            "calibration": summary["calibration"] - baseline["calibration"],
            "combined": summary["combined"] - baseline["combined"],
            "false_approvals": summary["false_approvals"]
            - baseline["false_approvals"],
        }
        for name, summary in summaries.items()
        if name != "base_blend"
    }

    print(
        f"\n{'candidate':24s} {'class':>8s} {'cal':>8s} {'sum':>8s} "
        f"{'FA':>6s} {'dSum':>8s}"
    )
    for name, summary in summaries.items():
        delta = summary["combined"] - baseline["combined"]
        print(
            f"{name:24s} {summary['classification']:8.3f} "
            f"{summary['calibration']:8.3f} {summary['combined']:8.3f} "
            f"{summary['false_approvals']:6.2f} {delta:+8.3f}"
        )

    reason_failures = Counter()
    for row in layout_rows:
        for reason, passed in row["reasons"].items():
            if not passed:
                reason_failures[reason] += 1

    output = {
        "contract": {
            "cache": str(args.cache),
            "cache_sha256": sha256(args.cache),
            "cache_rows": len(y),
            "labels": str(args.labels),
            "labels_sha256": sha256(args.labels),
            "folds": args.folds,
            "repeats": args.repeats,
            "outer_seeds": [1000 + repeat for repeat in range(args.repeats)],
            "blend_weight": BLEND_WEIGHT,
            "layout_confidence": LAYOUT_CONFIDENCE,
            "estimator": ESTIMATOR_KWARGS,
            "calibration": CALIBRATION_KWARGS,
        },
        "feature_counts": {
            "base": len(base_names),
            "provenance_added": len(provenance_names),
            "noise_added": len(noise_names),
        },
        "layout": {
            "eligible": int(layout_eligible.sum()),
            "eligibility_truth": dict(Counter(y[layout_eligible])),
            "reason_failures": dict(reason_failures),
            "changes_by_repeat": layout_changes,
        },
        "per_repeat": result_rows,
        "summary": summaries,
        "delta_vs_base_blend": deltas,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
