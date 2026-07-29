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
APPROVE_THRESHOLDS = (0.75, 0.80, 0.85, 0.90, 0.95)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def approve_candidate_name(
    threshold: float,
    *,
    shuffled: bool = False,
) -> str:
    prefix = "shuffled_approve" if shuffled else "trusted_approve"
    return f"{prefix}_{threshold:.2f}"


def apply_review_approval_specialist(
    predictions: list[str],
    confidence: list[float],
    model_probability: np.ndarray,
    terminals: np.ndarray,
    settled: np.ndarray,
    threshold: float,
    policy: Policy,
) -> tuple[list[str], list[float], list[int]]:
    """Let trusted text resolve only very-high-confidence review cases.

    This specialist can never overturn a denial, touch a finding-settled case,
    or emit a label forbidden by policy. Confidence follows the specialist's
    probability for the emitted APPROVED label.
    """
    approved_pos = CLASSES.index("APPROVED")
    denied_pos = CLASSES.index("DENIED")
    review_pos = CLASSES.index("NEEDS_REVIEW")
    out_predictions = list(predictions)
    out_confidence = list(confidence)
    changed: list[int] = []
    for index, prediction in enumerate(predictions):
        approved_probability = float(model_probability[index, approved_pos])
        if (
            prediction == "NEEDS_REVIEW"
            and not settled[index]
            and "APPROVED" in policy.allowed_labels(terminals[index])
            and approved_probability >= threshold
            and approved_probability
            > float(model_probability[index, denied_pos])
            and approved_probability
            > float(model_probability[index, review_pos])
        ):
            out_predictions[index] = "APPROVED"
            out_confidence[index] = approved_probability
            changed.append(index)
    return out_predictions, out_confidence, changed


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
    args = parser.parse_args()

    policy = Policy.load()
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
        **{
            approve_candidate_name(threshold): []
            for threshold in APPROVE_THRESHOLDS
        },
        **{
            approve_candidate_name(threshold, shuffled=True): []
            for threshold in APPROVE_THRESHOLDS
        },
    }
    per_repeat_predictions: dict[str, list[dict]] = {
        name: [] for name in result_rows
    }
    route_audits: dict[str, list[dict[str, int]]] = {
        name: []
        for name in result_rows
        if "_approve_" in name
    }
    finding_changes = 0

    print(
        f"{len(y)} rows; {len(base_names)} HGB features; "
        f"{len(set(groups))} template/damage groups; "
        f"{settled.sum()} finding-settled; splitter={args.splitter}",
        file=sys.stderr,
    )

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
            oof_base_model[test_idx] = fit_model_predict(
                static_base[train_idx],
                y[train_idx],
                settled[train_idx],
                static_base[test_idx],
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
        base_prediction, base_confidence = predict_from_probabilities(
            base_probability,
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

        for threshold in APPROVE_THRESHOLDS:
            for shuffled, model_probability in (
                (False, oof_text_model),
                (True, oof_shuffled_model),
            ):
                name = approve_candidate_name(
                    threshold,
                    shuffled=shuffled,
                )
                prediction, confidence, changed = (
                    apply_review_approval_specialist(
                        base_prediction,
                        base_confidence,
                        model_probability,
                        terminals_array,
                        settled,
                        threshold,
                        policy,
                    )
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
                changed_truth = Counter(str(y[index]) for index in changed)
                route_audits[name].append(
                    {
                        "changed": len(changed),
                        "truth_approved": changed_truth["APPROVED"],
                        "truth_denied": changed_truth["DENIED"],
                        "truth_review": changed_truth["NEEDS_REVIEW"],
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
        for name in result_rows
        if name.startswith("trusted_")
    }
    negative_control_gates = {
        name: paired_gate(
            result_rows[name],
            baseline_rows,
        )
        for name in result_rows
        if name.startswith("shuffled_")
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

    negative_control_passes = any(
        gate["passes"] for gate in negative_control_gates.values()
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
            "approve_thresholds": list(APPROVE_THRESHOLDS),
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
        "approval_route_audits": route_audits,
        "finding_changes": int(finding_changes),
        "chosen": {
            "name": chosen_name,
            "summary": chosen_summary,
            "promotion_candidate": promotion_candidate,
        },
        "chosen_oof": chosen_oof,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")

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
