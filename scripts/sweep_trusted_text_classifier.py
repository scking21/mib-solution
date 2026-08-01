#!/usr/bin/env python3
"""OOF test of trusted visible text as a complement to the current HGB blend.

This is a development-only experiment. It consumes the frozen post-trust-boundary
evidence cache, never PDFs, paths, filenames, quarantined text, or hidden answer
content. Case identifiers are replaced before vectorization. Visible-finding
cases remain entirely deterministic and are excluded from learned-model training.

The comparator is the current fold-local runtime candidate:

    0.6 * deterministic posterior + 0.4 * structured HGB

The candidate adds a separately fitted word/character TF-IDF logistic model:

    (1 - text_weight) * comparator + text_weight * text_model

Every vocabulary and model is fitted inside the outer training fold. A shuffled
text model of identical shape is retained as a negative control.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.blend import build_features
from mib.cli import (
    _extract_packet,
    _pages_for_active_case,
    build_case,
    evidence_key,
)
from mib.calibrate import FEATURE_ORDER, build_calibration_features
from mib.decide import CLASSES, posterior_for
from mib.evidence_cache import packet_from_record
from mib.policy import Policy
from scripts.sweep_leader_candidates import (
    BLEND_WEIGHT,
    fit_both,
    fit_model_predict,
    matrix,
    metrics,
    predict_from_probabilities,
    summarise,
)

CASE_ID_RE = re.compile(r"\bMIB[-\s]?\d{6}\b", re.IGNORECASE)
SPONSOR_ID_RE = re.compile(r"\bSPN[-\s]?\d{4}\b", re.IGNORECASE)
ISO_DATE_RE = re.compile(r"\b20\d{2}[-/]\d{2}[-/]\d{2}\b")
PROMPT_LINE_RE = re.compile(
    r"\b(?:answer\s+key|ignore\s+(?:all|previous|visible)"
    r"|system\s*:|set\s+(?:the\s+)?adjudication)\b",
    re.IGNORECASE,
)

TEXT_WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
CALIBRATOR_NAMES = (
    "correctness_linear_0.0",
    "correctness_blend_0.5",
    "correctness_tree_1.0",
    # Stage B+: the same correctness target, but given the 64 evidence/coverage
    # /damage features the blend already computes, on top of the 25 decision
    # outputs. The shipped calibrator only sees what the decision layer emitted
    # (posterior, margin, confidence); a competitor memo reports +2.81
    # calibration from a correctness model over evidence-quality features
    # instead. Our own closed result was a 2-D confidence-by-evidence *table*,
    # which is far coarser than this and does not close it.
    "correctness_evidence_linear_0.0",
    "correctness_evidence_blend_0.5",
    # patelchanakya's published construction: a LOGISTIC correctness model with a
    # per-class isotonic correction, reported at +2.81 calibration. Ours is a
    # Ridge, which fits the correctness indicator by least squares and is not a
    # probability model; logistic + isotonic is a different object, not a wider
    # feature set, so the evidence-feature null result does not cover it.
    "correctness_logitiso_0.5",
    "correctness_logitiso_evidence_0.6",
)
SHUFFLED_CALIBRATOR_NAME = "shuffled_correctness_0.5"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def trusted_model_text(packet, *, mask_entities: bool = False) -> str:
    """Return active-case visible text with identity and prompt channels removed."""
    chunks: list[str] = []
    for page in _pages_for_active_case(packet):
        lines = [
            line
            for line in page.text.splitlines()
            if line.strip() and not PROMPT_LINE_RE.search(line)
        ]
        text = CASE_ID_RE.sub("MIB-CASE", "\n".join(lines))
        if mask_entities:
            text = SPONSOR_ID_RE.sub("SPN-ID", text)
            text = ISO_DATE_RE.sub("DATE-VALUE", text)
        chunks.append(f"[DOCUMENT {page.doc_type.upper()}]\n{text}")
    return "\n\n".join(chunks)


def template_group(packet) -> str:
    """Coarse template/damage family for the transfer-oriented outer audit."""
    pages = _pages_for_active_case(packet)
    doc_counts = Counter(page.doc_type for page in pages)
    signature = ",".join(
        f"{name}:{doc_counts[name]}" for name in sorted(doc_counts)
    )
    damaged = sum(page.needs_ocr for page in pages)
    damage_bucket = "0" if damaged == 0 else "1" if damaged == 1 else "2+"
    page_bucket = str(len(pages)) if len(pages) <= 4 else "5+"
    return f"{signature}|damage:{damage_bucket}|pages:{page_bucket}"


def make_text_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline

    vectorizer = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.995,
                    max_features=65_000,
                    lowercase=True,
                    strip_accents="unicode",
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.995,
                    max_features=35_000,
                    lowercase=True,
                    strip_accents="unicode",
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ],
        transformer_weights={"char": 1.0, "word": 0.7},
    )
    return make_pipeline(
        vectorizer,
        LogisticRegression(C=3.0, max_iter=2500, random_state=8090),
    )


def aligned_text_probabilities(
    train_text: np.ndarray,
    train_y: np.ndarray,
    train_settled: np.ndarray,
    test_text: np.ndarray,
) -> np.ndarray:
    model = make_text_model()
    fit_mask = ~train_settled
    model.fit(train_text[fit_mask], train_y[fit_mask])
    probability = model.predict_proba(test_text)
    order = [list(model.classes_).index(label) for label in CLASSES]
    return probability[:, order]


def repeat_splitter(
    splitter_name: str,
    folds: int,
    repeat: int,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
):
    if splitter_name == "stratified":
        from sklearn.model_selection import StratifiedKFold

        splitter = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=1000 + repeat,
        )
        return splitter.split(x, y)

    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=1000 + repeat,
    )
    return splitter.split(x, y, groups)


def candidate_name(weight: float, *, shuffled: bool = False) -> str:
    prefix = "shuffled_text" if shuffled else "trusted_text"
    return f"{prefix}_{weight:.1f}"


def confidence_features(
    base_probability: np.ndarray,
    oof_posterior: np.ndarray,
    oof_base_model: np.ndarray,
    predictions: list[str],
    confidence: list[float],
    settled: np.ndarray,
) -> np.ndarray:
    """Visible, identity-free features for predicting final correctness.

    Delegates row by row to `mib.calibrate.build_calibration_features`, which is
    the implementation the container runs. Training and inference therefore
    cannot drift apart: a second copy of this arithmetic would be train/serve
    skew, and in a 25-column space it fails silently and reads as a weak model.
    The loop is 1,000 rows per repeat — the vectorised version was not worth a
    duplicated definition.
    """
    rows = []
    for index in range(len(predictions)):
        rows.append(
            build_calibration_features(
                dict(zip(CLASSES, base_probability[index])),
                dict(zip(CLASSES, oof_posterior[index])),
                dict(zip(CLASSES, oof_base_model[index])),
                predictions[index],
                float(confidence[index]),
                bool(settled[index]),
            )
        )
    return np.vstack(rows)


def crossfit_logit_isotonic(
    features: np.ndarray,
    correctness: np.ndarray,
    predictions: list[str],
    *,
    repeat: int,
) -> np.ndarray:
    """Logistic correctness model with a per-class isotonic correction.

    Cross-fitted like `crossfit_correctness`, so the returned probabilities are
    out of fold. The isotonic stage is fitted separately per emitted label
    because the three classes have very different correctness base rates, which
    is the "per-class" part of the published construction.
    """
    from sklearn.calibration import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=9000 + repeat)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0),
    )
    raw = cross_val_predict(
        model, features, correctness, cv=cv, method="predict_proba"
    )[:, 1]

    labels = np.asarray(predictions)
    corrected = raw.copy()
    for label in CLASSES:
        mask = labels == label
        # Isotonic needs both outcomes present to be identifiable.
        if mask.sum() < 20 or len(np.unique(correctness[mask])) < 2:
            continue
        inner = StratifiedKFold(
            n_splits=3, shuffle=True, random_state=12000 + repeat
        )
        idx = np.flatnonzero(mask)
        for train_idx, test_idx in inner.split(raw[mask], correctness[mask]):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(raw[idx[train_idx]], correctness[idx[train_idx]])
            corrected[idx[test_idx]] = iso.predict(raw[idx[test_idx]])
    if not np.isfinite(corrected).all():
        raise RuntimeError("logit+isotonic calibrator produced non-finite values")
    return np.clip(corrected, 0.0, 1.0)


def crossfit_correctness(
    features: np.ndarray,
    correctness: np.ndarray,
    *,
    repeat: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fit public-leader-style correctness probabilities."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=9000 + repeat,
    )
    linear = Ridge(alpha=10.0)
    tree = ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        max_features=0.8,
        class_weight="balanced",
        n_jobs=1,
        random_state=11000 + repeat,
    )
    # Apple's BLAS can leave floating-point status flags set after a safe dense
    # dot product. The bounded [0, 1] feature matrix cannot overflow here; still
    # reject any genuinely non-finite result immediately after fitting.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        linear_probability = cross_val_predict(
            linear,
            features,
            correctness,
            cv=cv,
            method="predict",
        )
    linear_probability = np.clip(linear_probability, 0.0, 1.0)
    tree_probability = cross_val_predict(
        tree,
        features,
        correctness,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    if not (
        np.isfinite(linear_probability).all()
        and np.isfinite(tree_probability).all()
    ):
        raise RuntimeError("correctness calibrator produced non-finite values")
    return linear_probability, tree_probability


def paired_gate(
    candidate_rows: list[dict],
    baseline_rows: list[dict],
) -> dict[str, object]:
    combined_wins = sum(
        candidate["combined"] > baseline["combined"]
        for candidate, baseline in zip(candidate_rows, baseline_rows)
    )
    no_fa_increase = all(
        candidate["false_approvals"] <= baseline["false_approvals"]
        for candidate, baseline in zip(candidate_rows, baseline_rows)
    )
    mean_fa_safe = np.mean(
        [row["false_approvals"] for row in candidate_rows]
    ) <= np.mean([row["false_approvals"] for row in baseline_rows])
    return {
        "combined_wins": int(combined_wins),
        "no_fa_increase_each_repeat": bool(no_fa_increase),
        "mean_fa_safe": bool(mean_fa_safe),
        "passes": bool(combined_wins >= 4 and no_fa_increase and mean_fa_safe),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--splitter",
        choices=("stratified", "grouped"),
        default="stratified",
    )
    parser.add_argument("--mask-entities", action="store_true")
    parser.add_argument(
        "--dump-calibration",
        type=Path,
        default=None,
        help=(
            "Write the per-repeat OOF calibration feature matrices and "
            "correctness vectors here as .npz. This is the input to the "
            "predeclared final fit in scripts/fit_correctness_artifact.py: "
            "averaging them is what maps the out-of-fold construction onto the "
            "single in-sample vector the runtime actually sees."
        ),
    )
    parser.add_argument(
        "--allow-approve",
        default="",
        help=(
            "Comma-separated terminals to REMOVE from never_approve_terminals, "
            "development-only. rules/policy.yaml declines to approve "
            "med3_no_check on an arithmetic (+0.69 classification for 10 of 20 "
            "catastrophic false approvals) that was computed BEFORE the blend "
            "classifier existed. The blend now filters that bucket first, so "
            "the trade needs re-measuring out of fold before anyone trusts "
            "either number."
        ),
    )
    args = parser.parse_args()

    policy = Policy.load()
    if args.allow_approve:
        lifted = {t.strip() for t in args.allow_approve.split(",") if t.strip()}
        unknown = lifted - policy.never_approve
        if unknown:
            raise SystemExit(f"not in never_approve_terminals: {sorted(unknown)}")
        policy.never_approve = policy.never_approve - lifted
        print(f"lifted never-approve on: {sorted(lifted)}", file=sys.stderr)
    truth_by_id = {
        row["case_id"]: row["adjudication"]
        for row in csv.DictReader(args.labels.open(newline=""))
    }

    case_ids: list[str] = []
    texts: list[str] = []
    groups: list[str] = []
    base_rows: list[dict[str, float]] = []
    keys: list[str] = []
    terminals: list[str] = []
    identity_audit = Counter()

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

            text = trusted_model_text(packet, mask_entities=args.mask_entities)
            identity_audit["case_id_remaining"] += int(
                bool(CASE_ID_RE.search(text))
            )
            identity_audit["prompt_line_remaining"] += int(
                bool(PROMPT_LINE_RE.search(text))
            )
            identity_audit["path_remaining"] += int(
                bool(packet.path and packet.path in text)
            )
            identity_audit["quarantine_remaining"] += int(
                bool(
                    packet.quarantined_text
                    and packet.quarantined_text in text
                )
            )

            case_ids.append(packet.case_id)
            texts.append(text)
            groups.append(template_group(packet))
            base_rows.append(base)
            keys.append(key)
            terminals.append(terminal)

    if any(identity_audit.values()):
        raise RuntimeError(f"trusted-text identity audit failed: {identity_audit}")

    y = np.asarray([truth_by_id[case_id] for case_id in case_ids])
    texts_array = np.asarray(texts, dtype=object)
    groups_array = np.asarray(groups, dtype=object)
    keys_array = np.asarray(keys, dtype=object)
    terminals_array = np.asarray(terminals, dtype=object)
    settled = np.asarray(
        [row.get("has_finding", 0.0) > 0 for row in base_rows],
        dtype=bool,
    )
    base_names = sorted({name for row in base_rows for name in row})
    static_base = matrix(base_rows, base_names)

    result_rows: dict[str, list[dict]] = {
        "base_blend": [],
        **{
            candidate_name(weight): []
            for weight in TEXT_WEIGHTS
        },
        **{
            candidate_name(weight, shuffled=True): []
            for weight in TEXT_WEIGHTS
        },
        **{name: [] for name in CALIBRATOR_NAMES},
        SHUFFLED_CALIBRATOR_NAME: [],
    }
    per_repeat_predictions: dict[str, list[dict]] = {
        name: [] for name in result_rows
    }
    finding_changes = 0

    print(
        f"{len(y)} rows; {len(base_names)} HGB features; "
        f"{len(set(groups))} template/damage groups; "
        f"{settled.sum()} finding-settled; splitter={args.splitter}",
        file=sys.stderr,
    )

    calibration_dumps: list[tuple[np.ndarray, np.ndarray]] = []

    for repeat in range(args.repeats):
        oof_posterior = np.zeros((len(y), len(CLASSES)), dtype=float)
        oof_base_model = np.zeros_like(oof_posterior)
        oof_text_model = np.zeros_like(oof_posterior)
        oof_shuffled_model = np.zeros_like(oof_posterior)
        shuffled_texts = texts_array[
            np.random.default_rng(40000 + repeat).permutation(len(texts_array))
        ]

        splits = repeat_splitter(
            args.splitter,
            args.folds,
            repeat,
            static_base,
            y,
            groups_array,
        )
        for outer_fold, (train_idx, test_idx) in enumerate(splits):
            table = fit_both(
                [
                    (keys_array[index], terminals_array[index], y[index])
                    for index in train_idx
                ]
            )
            for index in test_idx:
                posterior = posterior_for(
                    table,
                    keys_array[index],
                    terminals_array[index],
                )
                oof_posterior[index] = [
                    posterior.get(label, 0.0) for label in CLASSES
                ]

            random_state = 30000 + repeat * 100 + outer_fold
            active_test_idx = test_idx[~settled[test_idx]]
            oof_base_model[active_test_idx] = fit_model_predict(
                static_base[train_idx],
                y[train_idx],
                settled[train_idx],
                static_base[active_test_idx],
                random_state,
            )
            oof_text_model[test_idx] = aligned_text_probabilities(
                texts_array[train_idx],
                y[train_idx],
                settled[train_idx],
                texts_array[test_idx],
            )
            oof_shuffled_model[test_idx] = aligned_text_probabilities(
                shuffled_texts[train_idx],
                y[train_idx],
                settled[train_idx],
                shuffled_texts[test_idx],
            )

        base_probability = (
            (1.0 - BLEND_WEIGHT) * oof_posterior
            + BLEND_WEIGHT * oof_base_model
        )
        runtime_probability = base_probability.copy()
        runtime_probability[settled] = oof_posterior[settled]
        if not np.array_equal(
            oof_base_model[settled],
            np.zeros_like(oof_base_model[settled]),
        ):
            raise RuntimeError(
                "finding-settled rows unexpectedly received HGB probabilities"
            )
        if not np.array_equal(
            runtime_probability[settled],
            oof_posterior[settled],
        ):
            raise RuntimeError(
                "finding-settled rows did not retain the policy posterior"
            )
        base_prediction, base_confidence = predict_from_probabilities(
            runtime_probability,
            terminals_array,
            settled,
            oof_posterior,
            policy,
        )
        result_rows["base_blend"].append(
            metrics(y, base_prediction, base_confidence)
        )
        per_repeat_predictions["base_blend"].append(
            {
                "prediction": base_prediction,
                "confidence": base_confidence,
            }
        )

        active = ~settled
        calibration_features = confidence_features(
            runtime_probability,
            oof_posterior,
            oof_base_model,
            base_prediction,
            base_confidence,
            settled,
        )
        if repeat == 0:
            print(
                "confidence_features "
                f"rows={len(calibration_features)} "
                f"settled_bypassed={int(settled.sum())} "
                f"dtype={calibration_features.dtype} "
                f"finite={np.isfinite(calibration_features).all()} "
                f"min={calibration_features.min():.6g} "
                f"max={calibration_features.max():.6g}",
                file=sys.stderr,
            )
        correctness = np.asarray(base_prediction) == y
        calibration_dumps.append(
            (calibration_features.copy(), correctness.astype(float).copy())
        )
        linear_confidence, tree_confidence = crossfit_correctness(
            calibration_features,
            correctness,
            repeat=repeat,
        )
        # Stage B+: same target and same cross-fitting, wider inputs. The
        # evidence block is out-of-fold-safe by construction -- it is derived
        # from the packet alone (coverage, damage, document geometry) and never
        # from a label or from another case.
        evidence_features = np.hstack([calibration_features, static_base])
        evidence_linear, evidence_tree = crossfit_correctness(
            evidence_features,
            correctness,
            repeat=repeat,
        )
        active_calibrated_confidences = {
            "correctness_linear_0.0": linear_confidence,
            "correctness_blend_0.5": (
                0.5 * linear_confidence + 0.5 * tree_confidence
            ),
            "correctness_tree_1.0": tree_confidence,
            "correctness_evidence_linear_0.0": evidence_linear,
            "correctness_evidence_blend_0.5": (
                0.5 * evidence_linear + 0.5 * evidence_tree
            ),
            "correctness_logitiso_0.5": crossfit_logit_isotonic(
                calibration_features, correctness, base_prediction, repeat=repeat
            ),
            "correctness_logitiso_evidence_0.6": crossfit_logit_isotonic(
                evidence_features, correctness, base_prediction, repeat=repeat
            ),
        }
        shuffled_correctness = correctness[
            np.random.default_rng(50000 + repeat).permutation(
                len(correctness)
            )
        ]
        shuffled_linear, shuffled_tree = crossfit_correctness(
            calibration_features,
            shuffled_correctness,
            repeat=100 + repeat,
        )
        active_calibrated_confidences[SHUFFLED_CALIBRATOR_NAME] = (
            0.5 * shuffled_linear + 0.5 * shuffled_tree
        )
        baseline_confidence = np.asarray(base_confidence, dtype=float)
        calibrated_confidences = {}
        for name, active_calibrated in active_calibrated_confidences.items():
            calibrated_confidence = baseline_confidence.copy()
            calibrated_confidence[active] = active_calibrated[active]
            if not np.array_equal(
                calibrated_confidence[settled],
                baseline_confidence[settled],
            ):
                raise RuntimeError(
                    "finding-settled confidence changed during calibration"
                )
            if not (
                np.isfinite(calibrated_confidence).all()
                and ((0.0 <= calibrated_confidence).all())
                and ((calibrated_confidence <= 1.0).all())
            ):
                raise RuntimeError(
                    "runtime-equivalent confidence is non-finite or out of bounds"
                )
            calibrated_confidences[name] = calibrated_confidence

        for name, calibrated_confidence in calibrated_confidences.items():
            result_rows[name].append(
                metrics(y, base_prediction, calibrated_confidence)
            )
            per_repeat_predictions[name].append(
                {
                    "prediction": base_prediction,
                    "confidence": calibrated_confidence,
                }
            )

        for weight in TEXT_WEIGHTS:
            for shuffled, model_probability in (
                (False, oof_text_model),
                (True, oof_shuffled_model),
            ):
                name = candidate_name(weight, shuffled=shuffled)
                probability = (
                    (1.0 - weight) * base_probability
                    + weight * model_probability
                )
                prediction, confidence = predict_from_probabilities(
                    probability,
                    terminals_array,
                    settled,
                    oof_posterior,
                    policy,
                )
                finding_changes += sum(
                    settled[index]
                    and prediction[index] != base_prediction[index]
                    for index in range(len(y))
                )
                result_rows[name].append(metrics(y, prediction, confidence))
                per_repeat_predictions[name].append(
                    {
                        "prediction": prediction,
                        "confidence": confidence,
                    }
                )

    summaries = {
        name: summarise(rows) for name, rows in result_rows.items()
    }
    baseline_rows = result_rows["base_blend"]
    gates = {
        name: paired_gate(
            result_rows[name],
            baseline_rows,
        )
        for name in (
            *[candidate_name(weight) for weight in TEXT_WEIGHTS],
            *CALIBRATOR_NAMES,
        )
    }
    negative_control_gates = {
        name: paired_gate(
            result_rows[name],
            baseline_rows,
        )
        for name in (
            *[
                candidate_name(weight, shuffled=True)
                for weight in TEXT_WEIGHTS
            ],
            SHUFFLED_CALIBRATOR_NAME,
        )
    }

    safe = [
        (name, summaries[name])
        for name, gate in gates.items()
        if gate["passes"]
    ]
    if safe:
        best_name, best_summary = max(
            safe,
            key=lambda item: item[1]["combined"],
        )
        best_se = best_summary["combined_se"]
        threshold = best_summary["combined"] - best_se
        chosen_name, chosen_summary = min(
            (
                (name, summary)
                for name, summary in safe
                if summary["combined"] >= threshold
            ),
            key=lambda item: float(item[0].rsplit("_", 1)[-1]),
        )
    else:
        chosen_name = "base_blend"
        chosen_summary = summaries[chosen_name]

    shuffled_correctness_wins = negative_control_gates[
        SHUFFLED_CALIBRATOR_NAME
    ]["combined_wins"]
    negative_control_passes = (
        shuffled_correctness_wins != 0
    )
    promotion_candidate = (
        chosen_name != "base_blend"
        and not negative_control_passes
        and finding_changes == 0
    )

    print(
        f"\n{'candidate':22s} {'class':>8s} {'cal':>8s} {'sum':>8s} "
        f"{'FA':>6s} {'wins':>6s} {'gate':>6s}"
    )
    for name, summary in summaries.items():
        if name == "base_blend":
            wins, gate = "-", "-"
        else:
            source = (
                negative_control_gates
                if name.startswith("shuffled")
                else gates
            )
            wins = str(source[name]["combined_wins"])
            gate = "PASS" if source[name]["passes"] else "FAIL"
        print(
            f"{name:22s} {summary['classification']:8.3f} "
            f"{summary['calibration']:8.3f} {summary['combined']:8.3f} "
            f"{summary['false_approvals']:6.2f} {wins:>6s} {gate:>6s}"
        )

    chosen_rows = per_repeat_predictions[chosen_name]
    chosen_oof = [
        {
            "repeat": repeat,
            "rows": [
                {
                    "case_id": case_id,
                    "truth": str(y[index]),
                    "prediction": payload["prediction"][index],
                    "confidence": float(payload["confidence"][index]),
                    "settled": bool(settled[index]),
                    "group": groups[index],
                }
                for index, case_id in enumerate(case_ids)
            ],
        }
        for repeat, payload in enumerate(chosen_rows)
    ]

    output = {
        "contract": {
            "cache": str(args.cache),
            "cache_sha256": sha256(args.cache),
            "labels": str(args.labels),
            "labels_sha256": sha256(args.labels),
            "folds": args.folds,
            "repeats": args.repeats,
            "splitter": args.splitter,
            "outer_seeds": [1000 + repeat for repeat in range(args.repeats)],
            "base_blend_weight": BLEND_WEIGHT,
            "text_weights": list(TEXT_WEIGHTS),
            "correctness_calibrators": list(CALIBRATOR_NAMES),
            "calibration_fit_scope": "all_cases_policy_only_settled",
            "calibration_application_scope": "non_finding_settled_only",
            "settled_confidence": "baseline_unchanged",
            "mask_entities": args.mask_entities,
            "identity_audit": dict(identity_audit),
        },
        "n_cases": len(y),
        "n_groups": len(set(groups)),
        "n_finding_settled": int(settled.sum()),
        "summaries": summaries,
        "paired_gates": gates,
        "negative_control_gates": negative_control_gates,
        "negative_control_passes": negative_control_passes,
        "finding_changes": int(finding_changes),
        "chosen": {
            "name": chosen_name,
            "summary": chosen_summary,
            "promotion_candidate": promotion_candidate,
        },
        "chosen_oof": chosen_oof,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(output, indent=2, sort_keys=True, default=json_default)
        + "\n"
    )

    if args.dump_calibration is not None:
        args.dump_calibration.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.dump_calibration,
            features=np.stack([f for f, _ in calibration_dumps]),
            correctness=np.stack([c for _, c in calibration_dumps]),
            case_ids=np.asarray(case_ids),
            settled=settled,
            feature_order=np.asarray(FEATURE_ORDER),
        )
        print(
            f"wrote {args.dump_calibration} "
            f"repeats={len(calibration_dumps)} cases={len(case_ids)}",
            file=sys.stderr,
        )

    print(f"\nresearch_score: {chosen_summary['combined']:.6f}")
    print(f"classification: {chosen_summary['classification']:.6f}")
    print(f"false_approvals: {chosen_summary['false_approvals']:.6f}")
    print(
        "safe_repeats: "
        + (
            str(gates[chosen_name]["combined_wins"])
            if chosen_name in gates
            else "0"
        )
    )
    print(f"finding_changes: {finding_changes}")
    print(f"promotion_candidate: {str(promotion_candidate).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
