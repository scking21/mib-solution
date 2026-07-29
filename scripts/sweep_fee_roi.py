#!/usr/bin/env python3
"""Benchmark narrow-row OCR variants for damaged Fee Status fields."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.ocr import preprocess, render_page
from mib.cli import _extract_packet
from mib.evidence_cache import packet_from_record
from mib.policy import Policy

FEE_VALUES = ("unpaid", "waived", "unknown", "paid")
FEE_LINE = (25.0, 68.0, 360.0, 145.0)
ROI_DPI = 450


def read_fee(text: str) -> tuple[str, float]:
    """Return one fee value from a narrow line, or abstain on conflict."""
    exact = [
        value
        for value in FEE_VALUES
        if re.search(rf"\b{value}\b", text, re.I)
    ]
    if len(exact) == 1:
        return exact[0], 1.0
    if len(exact) > 1:
        return "", 0.0

    best = ("", 0.0)
    for token in re.findall(r"[A-Za-z]{4,9}", text):
        for value in FEE_VALUES:
            # Whole-token similarity only: substring matching turns `unpaid`
            # into `paid`, the known failure this sweep must not reintroduce.
            confidence = fuzz.ratio(token.casefold(), value) / 100.0
            if confidence > best[1]:
                best = (value, confidence)
    return best if best[1] >= 0.72 else ("", 0.0)


def crop_fee_line(pdf_path: str, page_index: int) -> dict[str, Image.Image]:
    image = render_page(pdf_path, page_index, ROI_DPI)
    if image is None:
        return {}
    processed = preprocess(image)
    scale = ROI_DPI / 72.0
    box = tuple(round(value * scale) for value in FEE_LINE)
    raw = image.convert("L").crop(box)
    gray = processed.convert("L").crop(box)
    array = np.array(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(array)
    eroded = cv2.erode(
        array, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    )
    otsu = cv2.threshold(
        array, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]
    adaptive = cv2.adaptiveThreshold(
        array,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )
    return {
        "raw_psm7": raw,
        "raw_psm11": raw,
        "gray_psm7": gray,
        "autocontrast_psm7": ImageOps.autocontrast(gray, cutoff=1),
        "autocontrast_psm11": ImageOps.autocontrast(gray, cutoff=1),
        "clahe_psm7": Image.fromarray(clahe),
        "clahe_psm11": Image.fromarray(clahe),
        "erode2_psm7": Image.fromarray(eroded),
        "erode2_psm11": Image.fromarray(eroded),
        "otsu_psm7": Image.fromarray(otsu),
        "adaptive_psm7": Image.fromarray(adaptive),
        "gray_psm11": gray,
        "gray_psm12": gray,
        "gray_psm13": gray,
    }


def ocr_variants(pdf_path: str, page_index: int) -> dict[str, dict]:
    result = {}
    for name, image in crop_fee_line(pdf_path, page_index).items():
        psm = int(name.rsplit("psm", 1)[1])
        text = pytesseract.image_to_string(
            image, lang="eng", config=f"--oem 1 --psm {psm}"
        ).strip()
        value, confidence = read_fee(text)
        result[name] = {
            "text": text,
            "value": value,
            "confidence": round(confidence, 4),
        }
    return result


def selected_reading(readings: dict[str, dict]) -> tuple[str, float]:
    """Choose one supported status; conflicting alternatives cause abstention."""
    votes: dict[str, list[float]] = {}
    for reading in readings.values():
        # `unknown` is already the output fallback for a blank fee. Injecting
        # it cannot improve extraction and can only sharpen policy evidence
        # around a value the page did not reliably establish.
        if reading["value"] and reading["value"] != "unknown":
            votes.setdefault(reading["value"], []).append(reading["confidence"])
    if not votes:
        return "", 0.0
    ranked = sorted(
        votes.items(),
        key=lambda item: (-len(item[1]), -max(item[1]), item[0]),
    )
    if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
        return "", 0.0
    value, confidences = ranked[0]
    if len(confidences) < 2:
        return "", 0.0
    return value, max(confidences)


def stable_key(case_id: str) -> str:
    return hashlib.sha256(case_id.encode("utf-8")).hexdigest()


def rows_from_cache(cache_path: str, labels_path: str, controls_per_class: int):
    truth = {
        row["case_id"]: row["fee_status"]
        for row in csv.DictReader(open(labels_path, newline=""))
    }
    policy = Policy.load()
    targets = []
    controls: dict[str, list[dict]] = {}
    with open(cache_path) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            damaged_fee_pages = [
                page
                for page in packet.pages
                if page.doc_type == "fee_receipt" and page.needs_ocr
            ]
            if not damaged_fee_pages or packet.case_id not in truth:
                continue
            fields, _ = _extract_packet(packet, policy)
            current = fields.get("fee_status", ("", 0.0))[0]
            row = {
                "case_id": packet.case_id,
                "page_number": damaged_fee_pages[0].number,
                "damaged": True,
                "truth": truth[packet.case_id],
                "current": current,
            }
            if not current:
                row["cohort"] = "target"
                targets.append(row)
            elif current == truth[packet.case_id]:
                row["cohort"] = "control"
                controls.setdefault(current, []).append(row)

    targets.sort(key=lambda row: stable_key(row["case_id"]))
    selected = list(targets)
    for value in FEE_VALUES:
        group = controls.get(value, [])
        group.sort(key=lambda row: stable_key(row["case_id"]))
        selected.extend(group[: max(0, controls_per_class)])
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit")
    parser.add_argument("--cache")
    parser.add_argument("--labels")
    parser.add_argument("--controls-per-class", type=int, default=30)
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.audit:
        rows = list(map(json.loads, open(args.audit)))
    elif args.cache and args.labels:
        rows = rows_from_cache(
            args.cache, args.labels, args.controls_per_class
        )
    else:
        parser.error("provide --audit or both --cache and --labels")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for index, row in enumerate(rows, start=1):
            readings = ocr_variants(
                str(Path(args.pdf_dir) / f"{row['case_id']}.pdf"),
                row["page_number"] - 1,
            )
            selected, confidence = selected_reading(readings)
            record = {
                **row,
                "readings": readings,
                "selected": selected,
                "selected_confidence": round(confidence, 4),
            }
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            print(
                f"{index:02d}/{len(rows):02d} {row['case_id']} "
                f"{row['cohort']} truth={row['truth']} selected={selected or 'ABSTAIN'}",
                flush=True,
            )

    results = list(map(json.loads, open(output)))
    print("\nvariant summary")
    for variant in next(iter(results))["readings"]:
        counts = Counter()
        for row in results:
            value = row["readings"][variant]["value"]
            outcome = (
                "exact" if value == row["truth"]
                else "abstain" if not value
                else "wrong"
            )
            counts[(row["cohort"], outcome)] += 1
        print(variant, dict(sorted(counts.items())))
    for cohort in ("target", "control"):
        selected = [row for row in results if row["cohort"] == cohort]
        counts = Counter(
            "exact" if row["selected"] == row["truth"]
            else "abstain" if not row["selected"]
            else "wrong"
            for row in selected
        )
        print("selected", cohort, dict(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
