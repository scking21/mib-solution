#!/usr/bin/env python3
"""One extraction pass, one rich per-case record, many questions answered.

Every policy question worth asking — which population sits at a terminal, how
pure it is, what evidence the extractor actually recovered — needs the same
expensive thing: a full extraction pass over the corpus (~17 minutes). Answering
them one at a time re-pays that cost each time. This dumps everything the
pipeline knows about each case to JSONL so the analysis becomes a cheap read.

Includes the fields that never reach `predictions.jsonl` because the challenge
schema has no column for them — `waiver_code`, `receipt_date`,
`adjudicator_finding`, page document types — which are exactly the fields policy
decisions turn on.

Usage:
  python3 scripts/dump_case_diagnostics.py \
      --pdf-dir ../mib-doc-challenge/data/train \
      --out out/case_diagnostics.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.cli import _extract_packet, build_case, evidence_key
from mib.decide import decide
from mib.ingest import load_packet
from mib.policy import Policy

_POLICY: Policy | None = None


def _init() -> None:
    global _POLICY
    _POLICY = Policy.load()


def diagnose(pdf_path: str) -> dict:
    case_id = Path(pdf_path).stem
    try:
        packet = load_packet(pdf_path, case_id)
        if packet.error:
            return {"case_id": case_id, "error": packet.error}
        fields, agreement = _extract_packet(packet, _POLICY)
        if not fields:
            return {"case_id": case_id, "error": "no readable text"}

        case = build_case(case_id, fields)
        terminal = _POLICY.terminal(case)
        return {
            "case_id": case_id,
            "terminal": terminal,
            "evidence_key": evidence_key(terminal, fields),
            "pages": len(packet.pages),
            "page_types": [p.doc_type for p in packet.pages],
            "page_needs_ocr": [bool(p.needs_ocr) for p in packet.pages],
            "fields": {k: list(v) for k, v in fields.items()},
            "agreement": agreement,
            # Policy-relevant derived state that no scored field exposes.
            "waiver_code": case.waiver_code,
            "receipt_date": case.receipt_date,
            "adjudicator_finding": case.adjudicator_finding,
            "has_diplomatic_note": case.has_diplomatic_note,
            "has_clean_biohazard_check": case.has_clean_biohazard_check,
            "sponsor_revoked_by_document": case.sponsor_revoked_by_document,
            "quarantined_chars": len(packet.quarantined_text),
        }
    except Exception as exc:  # noqa: BLE001 — a diagnostic must never abort the sweep
        return {"case_id": case_id, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out", default="out/case_diagnostics.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))
    print(f"diagnosing {len(pdfs)} packets...", file=sys.stderr)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
        rows = list(pool.map(diagnose, [str(p) for p in pdfs], chunksize=16))

    with open(args.out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    errors = sum(1 for r in rows if "error" in r)
    print(f"wrote {args.out}: {len(rows)} rows, {errors} errors", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
