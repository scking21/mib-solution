#!/usr/bin/env python3
"""Benchmark deterministic OCR variants on unresolved biometric risk regions.

This is development-only model selection.  It evaluates every candidate on all
packets whose current prediction says ``risk_flags=none`` and that contain a
visible biometric page, including the true-none controls.  A variant that
recovers one flag while inventing another is therefore exposed rather than
promoted from a single showcase page.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.evidence_cache import packet_from_record
from mib.ingest import words_to_text
from mib.ocr import preprocess, render_page
from mib.roi_ocr import ROI_DPI, TEMPLATE_REGIONS, _region_words, _risk_reading


def _variants(crop: Image.Image) -> dict[str, tuple[Image.Image, int]]:
    gray = np.array(crop.convert("L"))
    erode2 = cv2.erode(
        gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    )
    otsu = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )
    clahe = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(gray)
    return {
        "gray_psm11": (crop, 11),
        "gray_psm6": (crop, 6),
        "gray_psm12": (crop, 12),
        "erode2_psm11": (Image.fromarray(erode2), 11),
        "erode2_psm6": (Image.fromarray(erode2), 6),
        "otsu_psm11": (Image.fromarray(otsu), 11),
        "adaptive_psm11": (Image.fromarray(adaptive), 11),
        "clahe_psm11": (Image.fromarray(clahe), 11),
    }


def _scan_one(task: tuple[str, str, int]) -> dict:
    case_id, pdf_path, page_index = task
    image = render_page(pdf_path, page_index, ROI_DPI)
    if image is None:
        return {"case_id": case_id, "error": "render failed", "variants": {}}

    processed = preprocess(image)
    region = TEMPLATE_REGIONS["biometric_slip"]
    pixels_per_point = ROI_DPI / 72.0
    left, top, right, bottom = region.bbox
    crop = processed.crop(
        (
            max(0, round(left * pixels_per_point)),
            max(0, round(top * pixels_per_point)),
            min(processed.width, round(right * pixels_per_point)),
            min(processed.height, round(bottom * pixels_per_point)),
        )
    )
    scale = 72.0 / ROI_DPI
    variants: dict[str, dict] = {}
    for name, (variant_image, psm) in _variants(crop).items():
        try:
            data = pytesseract.image_to_data(
                variant_image,
                lang="eng",
                config=f"--oem 1 --psm {psm}",
                output_type=pytesseract.Output.DICT,
            )
            words = _region_words(data, scale, left, top)
            text = words_to_text(words)
            flag, confidence = _risk_reading(words)
            variants[name] = {
                "flag": flag or "none",
                "confidence": confidence,
                "text": text,
            }
        except Exception as exc:
            variants[name] = {
                "flag": "none",
                "confidence": 0.0,
                "text": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
    return {"case_id": case_id, "error": "", "variants": variants}


def _load_jsonl(path: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["case_id"]] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    predictions = _load_jsonl(args.predictions)
    with open(args.truth, newline="") as handle:
        truth = {row["case_id"]: row for row in csv.DictReader(handle)}

    tasks: list[tuple[str, str, int]] = []
    with open(args.cache) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            if predictions[packet.case_id]["risk_flags"] != "none":
                continue
            for page in packet.pages:
                if page.doc_type == "biometric_slip":
                    tasks.append(
                        (
                            packet.case_id,
                            str(Path(args.pdf_dir) / f"{packet.case_id}.pdf"),
                            page.number - 1,
                        )
                    )
                    break

    workers = max(1, min(int(args.workers), 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_scan_one, tasks, chunksize=2))

    variants = sorted({
        name for result in results for name in result["variants"]
    })
    summary: dict[str, dict] = {}
    for variant in variants:
        counts: Counter[str] = Counter()
        recovered: list[str] = []
        false_positive: list[str] = []
        wrong: list[str] = []
        for result in results:
            case_id = result["case_id"]
            expected = truth[case_id]["risk_flags"]
            found = result["variants"].get(variant, {}).get("flag", "none")
            if found == expected:
                counts["correct"] += 1
                if expected != "none":
                    recovered.append(case_id)
            elif expected == "none" and found != "none":
                counts["false_positive"] += 1
                false_positive.append(case_id)
            elif expected != "none" and found == "none":
                counts["missed"] += 1
            else:
                counts["wrong_flag"] += 1
                wrong.append(case_id)
        summary[variant] = {
            "counts": dict(sorted(counts.items())),
            "recovered": recovered,
            "false_positive": false_positive,
            "wrong_flag": wrong,
        }

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w") as handle:
        for result in sorted(results, key=lambda item: item["case_id"]):
            handle.write(json.dumps(result, sort_keys=True) + "\n")
    os.replace(temporary, output)

    report = {
        "cases": len(results),
        "truth_non_none": sum(
            truth[result["case_id"]]["risk_flags"] != "none"
            for result in results
        ),
        "truth_none": sum(
            truth[result["case_id"]]["risk_flags"] == "none"
            for result in results
        ),
        "variants": summary,
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_summary = summary_path.with_name(summary_path.name + ".tmp")
    temporary_summary.write_text(json.dumps(report, indent=2, sort_keys=True))
    os.replace(temporary_summary, summary_path)

    print(
        f"scanned {len(results)} unresolved biometric pages "
        f"({report['truth_non_none']} flagged, {report['truth_none']} controls)"
    )
    for variant in variants:
        data = summary[variant]
        counts = data["counts"]
        print(
            f"{variant:18} "
            f"correct={counts.get('correct', 0):3} "
            f"recovered={len(data['recovered']):2} "
            f"false+={len(data['false_positive']):2} "
            f"wrong={len(data['wrong_flag']):2}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
