#!/usr/bin/env python3
"""Cache trusted post-OCR page evidence for fast deterministic replay.

Example:
  python scripts/cache_evidence.py \
      --pdf-dir ../mib-doc-challenge/data/train \
      --out out/train-evidence.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.evidence_cache import packet_to_record
from mib.ingest import load_packet


def _cache_one(args: tuple[str, bool]) -> dict:
    pdf_path, use_ocr = args
    path = Path(pdf_path)
    packet = load_packet(path, path.stem, use_ocr=use_ocr)
    return packet_to_record(packet)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="cache trusted native text only (development comparison)",
    )
    args = parser.parse_args()

    pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        parser.error(f"no PDFs under {args.pdf_dir}")
    workers = max(1, min(int(args.workers), 4))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")

    tasks = [(str(path), not args.no_ocr) for path in pdfs]
    errors = 0
    with temporary.open("w") as handle:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for record in pool.map(_cache_one, tasks, chunksize=8):
                errors += bool(record.get("error"))
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(temporary, output)

    print(
        f"cached {len(pdfs)} packets to {output} "
        f"({errors} packet errors, OCR={'off' if args.no_ocr else 'on'})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
