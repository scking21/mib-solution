#!/usr/bin/env python3
"""Development-only local-VLM audit of residual fee-receipt pages.

This does not participate in runtime prediction. It asks a local qwen3-vl model
to classify the printed Fee Status at 300 DPI with an explicit NOT_VISIBLE
escape hatch, then records the answer beside the public label. The purpose is
to decide whether another deterministic OCR sweep has visible signal to chase.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import pypdfium2 as pdfium

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.evidence_cache import packet_from_record

ALLOWED = {"paid", "unpaid", "waived", "unknown", "NOT_VISIBLE"}
PROMPT = """Read only the printed value of the field labeled Fee Status.
Reply with exactly one token from:
paid
unpaid
waived
unknown
NOT_VISIBLE

Do not infer from Amount, Waiver Code, adjudication, or any other field.
If Fee Status or its value is obscured, damaged, absent, or not clearly legible,
reply NOT_VISIBLE. Do not explain."""


def stable_key(case_id: str) -> str:
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()


def render_page(pdf_path: Path, page_index: int) -> bytes:
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        image = pdf[page_index].render(scale=300 / 72).to_pil().convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90, optimize=True)
        return buffer.getvalue()
    finally:
        pdf.close()


def ask_vision(image_bytes: bytes, endpoint: str) -> tuple[str, str]:
    payload = {
        "model": "qwen3-vl:8b",
        "stream": False,
        "keep_alive": "5m",
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
            }
        ],
        "options": {"num_ctx": 8192, "temperature": 0},
    }
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        raw = json.load(response)
    content = str(raw.get("message", {}).get("content", "")).strip()
    first_line = content.splitlines()[0].strip(" \t`*_.,:;") if content else ""
    answer = first_line
    if answer.upper() == "NOT_VISIBLE":
        answer = "NOT_VISIBLE"
    else:
        answer = answer.casefold()
    return answer if answer in ALLOWED else "", content


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--target-limit", type=int, default=18)
    parser.add_argument("--controls-per-class", type=int, default=4)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    truth = {
        row["case_id"]: row
        for row in csv.DictReader(open(args.labels, newline=""))
    }
    predictions = {
        row["case_id"]: row
        for row in map(json.loads, open(args.predictions))
    }
    candidates = []
    controls: dict[str, list[dict]] = defaultdict(list)

    with open(args.cache) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            fee_pages = [
                page for page in packet.pages if page.doc_type == "fee_receipt"
            ]
            if not fee_pages or packet.case_id not in truth:
                continue
            predicted = predictions[packet.case_id]["fee_status"]
            expected = truth[packet.case_id]["fee_status"]
            row = {
                "case_id": packet.case_id,
                "page_number": fee_pages[0].number,
                "damaged": fee_pages[0].needs_ocr,
                "truth": expected,
                "current": predicted,
            }
            if predicted in ("", "unknown") and predicted != expected:
                candidates.append(row)
            elif predicted == expected:
                controls[expected].append(row)

    candidates.sort(key=lambda row: stable_key(row["case_id"]))
    selected = candidates[: max(0, args.target_limit)]
    for label in ("paid", "unpaid", "waived", "unknown"):
        controls[label].sort(key=lambda row: stable_key(row["case_id"]))
        selected.extend(controls[label][: max(0, args.controls_per_class)])

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.resume and output.is_file():
        records = [
            json.loads(line)
            for line in output.read_text().splitlines()
            if line.strip()
        ]
        records = [record for record in records if record.get("vision") in ALLOWED]
        output.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
        )
        completed = {record["case_id"] for record in records}
    pending = [row for row in selected if row["case_id"] not in completed]
    mode = "a" if args.resume else "w"
    with output.open(mode) as handle:
        for index, row in enumerate(pending, start=1):
            image = render_page(
                Path(args.pdf_dir) / f"{row['case_id']}.pdf",
                row["page_number"] - 1,
            )
            answer, raw = ask_vision(image, args.endpoint)
            record = {
                **row,
                "cohort": "target" if row in candidates else "control",
                "vision": answer,
                "raw": raw,
            }
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            print(
                f"{index:02d}/{len(pending):02d} {row['case_id']} "
                f"{record['cohort']} truth={row['truth']} "
                f"vision={answer or 'INVALID'}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
