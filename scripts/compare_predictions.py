#!/usr/bin/env python3
"""Compare two JSONL predictions against public labels by changed field."""

from __future__ import annotations

import argparse
import csv
import json

FIELDS = (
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


def _rows(path: str) -> dict[str, dict]:
    with open(path) as handle:
        return {
            row["case_id"]: row
            for line in handle
            if line.strip()
            for row in [json.loads(line)]
        }


def _norm(value: object) -> str:
    return " ".join(str(value or "").strip().split()).casefold()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()

    before = _rows(args.before)
    after = _rows(args.after)
    with open(args.labels, newline="") as handle:
        truth = {row["case_id"]: row for row in csv.DictReader(handle)}

    for field in FIELDS + ("adjudication",):
        changed = fixes = regressions = changed_wrong = 0
        examples = []
        for case_id in sorted(set(before) & set(after) & set(truth)):
            old = before[case_id].get(field, "")
            new = after[case_id].get(field, "")
            if _norm(old) == _norm(new):
                continue
            changed += 1
            expected = truth[case_id].get(field, "")
            old_correct = _norm(old) == _norm(expected)
            new_correct = _norm(new) == _norm(expected)
            if new_correct and not old_correct:
                fixes += 1
                category = "fix"
            elif old_correct and not new_correct:
                regressions += 1
                category = "regression"
            else:
                changed_wrong += 1
                category = "wrong_to_wrong"
            examples.append(
                f"{case_id}:{category}:{old!r}->{new!r} truth={expected!r}"
            )
        if changed:
            print(
                f"{field}: changed={changed} fixes={fixes} "
                f"regressions={regressions} wrong_to_wrong={changed_wrong}"
            )
            for example in examples:
                print(f"  {example}")

    confidence_changes = sum(
        before[case_id].get("confidence") != after[case_id].get("confidence")
        for case_id in set(before) & set(after)
    )
    print(f"confidence: changed={confidence_changes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
