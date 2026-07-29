#!/usr/bin/env python3
"""Inventory adjudicator-note pages that still lack a recovered finding.

This is a development audit, not a runtime lookup. It reads a trusted evidence
cache and reports page-level targets for bounded OCR experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.cli import _extract_packet
from mib.evidence_cache import packet_from_record
from mib.extract import extract_fields
from mib.policy import Policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()

    with open(args.labels, newline="") as handle:
        truth = {row["case_id"]: row for row in csv.DictReader(handle)}

    policy = Policy.load()
    rows: list[dict] = []
    packet_findings = 0
    note_pages = 0
    missing_note_pages = 0
    with open(args.cache) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                packet = packet_from_record(json.loads(line))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise SystemExit(f"{args.cache}:{line_number}: {exc}") from exc

            fields, _agreement = _extract_packet(packet, policy)
            packet_finding = fields.get("adjudicator_finding", ("", 0.0))[0]
            packet_findings += bool(packet_finding)
            for page in packet.pages:
                if page.doc_type != "adjudicator_note":
                    continue
                note_pages += 1
                page_finding = extract_fields(
                    page.text, policy, words=page.words
                ).get("adjudicator_finding", ("", 0.0))[0]
                if page_finding:
                    continue
                missing_note_pages += 1
                rows.append(
                    {
                        "case_id": packet.case_id,
                        "page": page.number,
                        "truth_adjudication": truth.get(
                            packet.case_id, {}
                        ).get("adjudication", ""),
                        "packet_finding": packet_finding,
                        "needs_ocr": page.needs_ocr,
                        "visible_alnum": page.visible_alnum,
                        "image_count": page.image_count,
                        "roi_attempted": any(
                            reason == "roi_ocr:adjudicator_finding"
                            for reason in page.reasons
                        ),
                        "reasons": page.reasons,
                        "head": " | ".join(page.text.splitlines()[:4]),
                    }
                )

    print(f"packet findings: {packet_findings}")
    print(f"typed adjudicator pages: {note_pages}")
    print(f"typed pages without finding: {missing_note_pages}")
    for row in rows:
        print(json.dumps(row, sort_keys=True))

    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
