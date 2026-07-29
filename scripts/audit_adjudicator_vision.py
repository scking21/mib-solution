#!/usr/bin/env python3
"""Development-only local-VLM triage of unresolved adjudicator pages.

The VLM is not runtime evidence. It only sizes whether a further deterministic
OCR experiment is worth running. Every request includes a NOT_VISIBLE escape
hatch and asks for the explicit printed Finding, never an inferred decision.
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
from mib.extract import extract_fields, extract_fuzzy_finding
from mib.policy import Policy

ALLOWED = {"APPROVED", "DENIED", "NEEDS_REVIEW", "NOT_VISIBLE"}
PROMPT = """Read only the explicit visible adjudicator Finding or decision stamp.
Reply with exactly one token from:
APPROVED
DENIED
NEEDS_REVIEW
NOT_VISIBLE

Do not infer from the reason, visa class, fee, risk flags, or surrounding prose.
If the explicit Finding or stamp is absent, obscured, damaged, or not clearly
legible, reply NOT_VISIBLE. Do not explain."""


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
    answer = content.splitlines()[0].strip(" \t`*_.,:;").upper() if content else ""
    return answer if answer in ALLOWED else "", content


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--controls-per-class", type=int, default=4)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    truth = {
        row["case_id"]: row["adjudication"]
        for row in csv.DictReader(open(args.labels, newline=""))
    }
    policy = Policy.load()
    targets: list[dict] = []
    controls: dict[str, list[dict]] = defaultdict(list)
    with open(args.cache) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            if packet.case_id not in truth:
                continue
            for page in packet.pages:
                if page.doc_type != "adjudicator_note":
                    continue
                exact = extract_fields(
                    page.text, policy, words=page.words
                )["adjudicator_finding"][0]
                fuzzy = extract_fuzzy_finding(page.text)[0] if not exact else ""
                current = exact or fuzzy
                row = {
                    "case_id": packet.case_id,
                    "page_number": page.number,
                    "truth": truth[packet.case_id],
                    "current": current,
                }
                if current:
                    controls[current].append(row)
                else:
                    targets.append(row)

    targets.sort(key=lambda row: stable_key(row["case_id"]))
    selected = list(targets)
    for label in ("APPROVED", "DENIED", "NEEDS_REVIEW"):
        controls[label].sort(key=lambda row: stable_key(row["case_id"]))
        selected.extend(controls[label][: max(0, args.controls_per_class)])

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[tuple[str, int]] = set()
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
        completed = {
            (record["case_id"], record["page_number"]) for record in records
        }

    pending = [
        row for row in selected
        if (row["case_id"], row["page_number"]) not in completed
    ]
    target_keys = {
        (row["case_id"], row["page_number"]) for row in targets
    }
    with output.open("a" if args.resume else "w") as handle:
        for index, row in enumerate(pending, start=1):
            image = render_page(
                Path(args.pdf_dir) / f"{row['case_id']}.pdf",
                row["page_number"] - 1,
            )
            answer, raw = ask_vision(image, args.endpoint)
            record = {
                **row,
                "cohort": (
                    "target"
                    if (row["case_id"], row["page_number"]) in target_keys
                    else "control"
                ),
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
