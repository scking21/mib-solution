#!/usr/bin/env python3
"""Add template-region OCR to an existing trusted evidence cache.

This preserves the baseline cache as an immutable A/B control and avoids
repeating whole-page OCR while developing region crops.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.evidence_cache import packet_from_record, packet_to_record
from mib.ingest import fill_template_regions


def _augment_one(args: tuple[dict, str]) -> dict:
    record, pdf_dir = args
    packet = packet_from_record(record)
    pdf_path = Path(pdf_dir) / f"{packet.case_id}.pdf"
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    fill_template_regions(packet, str(pdf_path))
    return packet_to_record(packet)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    records: list[dict] = []
    with open(args.cache) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{args.cache}:{line_number}: {exc}") from exc

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    workers = max(1, min(int(args.workers), 4))
    tasks = ((record, args.pdf_dir) for record in records)
    enriched = 0
    with temporary.open("w") as handle:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for record in pool.map(_augment_one, tasks, chunksize=8):
                enriched += sum(
                    any(str(reason).startswith("roi_ocr:") for reason in page["reasons"])
                    for page in record["pages"]
                )
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(temporary, output)

    print(
        f"augmented {len(records)} packets to {output} "
        f"({enriched} pages with ROI evidence)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
