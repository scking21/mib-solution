#!/usr/bin/env python3
"""Syntax-adaptation probe for the frozen strict layout-consensus rule.

The first locked run found zero eligible rows because the externally copied
name regex allowed ``\\s`` to consume newlines, so it captured following labels
as part of each name.  This probe changes only that representation mismatch:
both names are exactly two same-line tokens.  Every semantic gate, confidence,
fold seed, and scoring rule remains frozen.

The baseline is the fold-local deterministic posterior.  If the rule does not
show a large, stable, false-approval-safe gain there, rerunning the expensive
learned blend is not justified.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.cli import _extract_packet, build_case, evidence_key
from mib.decide import CLASSES, decide, posterior_for
from mib.evidence_cache import packet_from_record
from mib.policy import Policy
from sweep_leader_candidates import (
    apply_layout_candidate,
    fit_both,
    layout_signals,
    metrics,
    sha256,
    summarise,
)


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
    keys: list[str] = []
    terminals: list[str] = []
    settled: list[bool] = []
    layout_rows: list[dict] = []

    with args.cache.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            if packet.case_id not in truth_by_id:
                continue
            fields, _ = _extract_packet(packet, policy)
            case = build_case(packet.case_id, fields)
            case.extras["revoked_sponsors"] = (
                policy.revoked_sponsors | policy.inferred_revoked_sponsors
            )
            terminal = policy.terminal(case)
            case_ids.append(packet.case_id)
            keys.append(evidence_key(terminal, fields))
            terminals.append(terminal)
            settled.append(bool(case.adjudicator_finding))
            layout_rows.append(layout_signals(packet, case))

    y = np.asarray([truth_by_id[case_id] for case_id in case_ids])
    keys_array = np.asarray(keys)
    terminals_array = np.asarray(terminals)
    settled_array = np.asarray(settled, dtype=bool)
    eligible = np.asarray([bool(row["eligible"]) for row in layout_rows])

    baseline_rows: list[dict] = []
    candidate_rows: list[dict] = []
    change_rows: list[dict] = []
    for repeat in range(args.repeats):
        probabilities = np.zeros((len(y), len(CLASSES)))
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=1000 + repeat,
        )
        for train_idx, test_idx in splitter.split(probabilities, y):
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
                probabilities[index] = [
                    posterior.get(label, 0.0) for label in CLASSES
                ]

        predictions: list[str] = []
        confidence: list[float] = []
        for index, row in enumerate(probabilities):
            posterior = {
                label: float(row[position])
                for position, label in enumerate(CLASSES)
            }
            label, conf, _ = decide(
                posterior,
                policy.allowed_labels(terminals_array[index]),
            )
            predictions.append(label)
            confidence.append(conf)
        baseline_rows.append(metrics(y, predictions, confidence))
        changed_predictions, changed_confidence, changed = apply_layout_candidate(
            predictions,
            confidence,
            eligible,
            settled_array,
        )
        candidate_rows.append(metrics(y, changed_predictions, changed_confidence))
        change_rows.append(
            {
                "repeat": repeat,
                "count": len(changed),
                "truth": dict(Counter(y[index] for index in changed)),
                "case_ids": [case_ids[index] for index in changed],
            }
        )

    baseline = summarise(baseline_rows)
    candidate = summarise(candidate_rows)
    ordered_gates = (
        "no_finding",
        "eligible_visa",
        "paid",
        "amount_809",
        "risk_value_clean",
        "risk_explicit_clean",
        "risk_evidence_present",
        "arrival_trusted",
        "purpose_safe",
        "sponsor_safe",
        "name_consensus",
        "core_documents",
    )
    survivors = np.ones(len(layout_rows), dtype=bool)
    gate_flow = []
    for gate in ordered_gates:
        survivors &= np.asarray(
            [bool(row["reasons"][gate]) for row in layout_rows]
        )
        gate_flow.append({"gate": gate, "survivors": int(survivors.sum())})

    output = {
        "contract": {
            "kind": "syntax-adaptation-only",
            "adaptation": "same-line exactly-two-token name regex",
            "cache_sha256": sha256(args.cache),
            "labels_sha256": sha256(args.labels),
            "folds": args.folds,
            "repeats": args.repeats,
            "seeds": [1000 + repeat for repeat in range(args.repeats)],
        },
        "layout": {
            "eligible": int(eligible.sum()),
            "eligible_truth": dict(Counter(y[eligible])),
            "gate_flow": gate_flow,
            "changes": change_rows,
        },
        "baseline": baseline,
        "candidate": candidate,
        "delta": {
            key: candidate[key] - baseline[key]
            for key in (
                "classification",
                "calibration",
                "combined",
                "false_approvals",
            )
        },
        "per_repeat": {
            "baseline": baseline_rows,
            "candidate": candidate_rows,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(
        f"eligible={eligible.sum()} truth={dict(Counter(y[eligible]))}\n"
        f"class {baseline['classification']:.3f} -> "
        f"{candidate['classification']:.3f}; "
        f"cal {baseline['calibration']:.3f} -> "
        f"{candidate['calibration']:.3f}; "
        f"combined delta {candidate['combined'] - baseline['combined']:+.3f}; "
        f"FA delta {candidate['false_approvals'] - baseline['false_approvals']:+.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
