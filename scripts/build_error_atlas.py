#!/usr/bin/env python3
"""Build a counterfactual atlas from cached evidence and public labels."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.error_atlas import describe_packet, score_feature
from mib.evidence_cache import packet_from_record
from mib.policy import Policy


def _load_jsonl(path: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = row.get("case_id")
            if not case_id:
                raise SystemExit(f"{path}:{line_number}: missing case_id")
            if case_id in rows:
                raise SystemExit(f"{path}:{line_number}: duplicate {case_id}")
            rows[case_id] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", required=True, help="per-case atlas JSONL")
    parser.add_argument(
        "--summary",
        required=True,
        help="aggregate counterfactual feature report JSON",
    )
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--min-train-support", type=int, default=20)
    args = parser.parse_args()

    predictions = _load_jsonl(args.predictions)
    with open(args.truth, newline="") as handle:
        truth = {row["case_id"]: row["adjudication"] for row in csv.DictReader(handle)}
    policy = Policy.load()

    rows: list[dict] = []
    with open(args.cache) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                packet = packet_from_record(json.loads(line))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise SystemExit(f"{args.cache}:{line_number}: {exc}") from exc
            if packet.case_id not in truth or packet.case_id not in predictions:
                raise SystemExit(
                    f"{args.cache}:{line_number}: unmatched {packet.case_id}"
                )
            rows.append(
                describe_packet(
                    packet,
                    predictions[packet.case_id],
                    truth[packet.case_id],
                    policy,
                )
            )

    feature_names = sorted(
        {feature for row in rows for feature in row["features"]}
    )
    scored = [
        score_feature(
            rows,
            feature,
            min_train_support=max(1, args.min_train_support),
        )
        for feature in feature_names
    ]
    scored = [
        item for item in scored
        if item["approved_support"] >= max(1, args.min_support)
    ]
    scored.sort(
        key=lambda item: (
            -item["cv_delta_raw"],
            -item["review_delta_raw"],
            -item["approved_support"],
            item["feature"],
        )
    )

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w") as handle:
        for row in sorted(rows, key=lambda item: item["case_id"]):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, output)

    report = {
        "cases": len(rows),
        "currently_approved": sum(
            row["prediction"] == "APPROVED" for row in rows
        ),
        "catastrophic_false_approvals": sum(
            row["catastrophic_false_approval"] for row in rows
        ),
        "features_tested": len(scored),
        "features": scored,
    }
    summary = Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    temporary_summary = summary.with_name(summary.name + ".tmp")
    temporary_summary.write_text(json.dumps(report, indent=2, sort_keys=True))
    os.replace(temporary_summary, summary)

    print(
        f"wrote {len(rows)} atlas rows and {len(scored)} supported features",
        file=sys.stderr,
    )
    print(
        "feature".ljust(52)
        + " n  truth A/D/R   review  CV(class)  folds"
    )
    for item in scored[:20]:
        counts = item["truth_counts"]
        truth_text = (
            f"{counts.get('APPROVED', 0):3}/"
            f"{counts.get('DENIED', 0):2}/"
            f"{counts.get('NEEDS_REVIEW', 0):2}"
        )
        folds = ",".join(f"{delta:+g}" for delta in item["cv_delta_by_fold"])
        print(
            item["feature"][:51].ljust(52)
            + f"{item['approved_support']:3}  {truth_text}"
            + f"  {item['review_delta_raw']:+6.0f}"
            + f"  {item['cv_delta_classification_points']:+8.2f}"
            + f"  {folds}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
