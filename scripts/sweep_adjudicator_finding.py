#!/usr/bin/env python3
"""Sweep conservative fuzzy recovery of adjudicator Finding lines.

The public labels are used only to evaluate thresholds. Runtime candidates are
derived solely from text on a page already typed as an adjudicator note.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.evidence_cache import packet_from_record
from mib.extract import extract_fields
from mib.policy import Policy

_VALUES = ("APPROVED", "DENIED", "NEEDS_REVIEW")


def _compact(value: str) -> str:
    return re.sub(r"[^A-Z]", "", value.upper())


def finding_candidate(text: str, threshold: float) -> tuple[str, float, str]:
    """Return one unique label-anchored decision candidate."""
    candidates: list[tuple[float, str, str]] = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for index, line in enumerate(lines):
        words = re.findall(r"[A-Za-z_]{3,}", line)
        label_score = max(
            (fuzz.ratio(word.casefold(), "finding") for word in words),
            default=0.0,
        )
        # OCR can split the label across two adjacent words.
        label_score = max(
            label_score,
            max(
                (
                    fuzz.ratio(
                        (words[i] + words[i + 1]).casefold(), "finding"
                    )
                    for i in range(len(words) - 1)
                ),
                default=0.0,
            ),
        )
        if label_score < 65:
            continue

        # The decision may be one token (DENIEC), two (NEEDS REVIEW), or split
        # by OCR punctuation. Compare compact one-to-three-token windows.
        for width in (1, 2, 3):
            for start in range(max(0, len(words) - width + 1)):
                raw = " ".join(words[start : start + width])
                compact = _compact(raw)
                if len(compact) < 5:
                    continue
                for value in _VALUES:
                    score = fuzz.ratio(compact, _compact(value))
                    if score >= threshold:
                        candidates.append((score, value, line))

        # Layout OCR sometimes puts the label and value on adjacent lines.
        if index + 1 < len(lines):
            raw = lines[index + 1]
            compact = _compact(raw)
            for value in _VALUES:
                score = fuzz.ratio(compact, _compact(value))
                if score >= threshold:
                    candidates.append((score, value, f"{line} | {raw}"))

    if not candidates:
        return "", 0.0, ""
    values = {value for _score, value, _line in candidates}
    if len(values) != 1:
        return "", 0.0, ""
    value = next(iter(values))
    best_score, _value, line = max(
        candidates, key=lambda candidate: candidate[0]
    )
    return value, best_score / 100.0, line


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()

    with open(args.labels, newline="") as handle:
        truth = {row["case_id"]: row for row in csv.DictReader(handle)}
    policy = Policy.load()

    pages = []
    with open(args.cache) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            for page in packet.pages:
                if page.doc_type != "adjudicator_note":
                    continue
                current = extract_fields(
                    page.text, policy, words=page.words
                ).get("adjudicator_finding", ("", 0.0))[0]
                pages.append((packet.case_id, page, current))

    for threshold in range(70, 96, 2):
        target_exact = target_wrong = target_abstain = 0
        control_same = control_conflict = control_abstain = 0
        for case_id, page, current in pages:
            value, _confidence, _line = finding_candidate(
                page.text, threshold
            )
            if current:
                if not value:
                    control_abstain += 1
                elif value == current:
                    control_same += 1
                else:
                    control_conflict += 1
            elif not value:
                target_abstain += 1
            elif value == truth[case_id]["adjudication"]:
                target_exact += 1
            else:
                target_wrong += 1
        print(
            f"threshold={threshold / 100:.2f} "
            f"target_exact={target_exact} target_wrong={target_wrong} "
            f"target_abstain={target_abstain} control_same={control_same} "
            f"control_conflict={control_conflict} "
            f"control_abstain={control_abstain}"
        )

    threshold = 0.84
    print(f"\nselected threshold={threshold:.2f}")
    for case_id, page, current in pages:
        if current:
            continue
        value, confidence, source = finding_candidate(
            page.text, threshold * 100
        )
        print(
            json.dumps(
                {
                    "case_id": case_id,
                    "page": page.number,
                    "truth": truth[case_id]["adjudication"],
                    "candidate": value,
                    "confidence": confidence,
                    "source": source,
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
