#!/usr/bin/env python3
"""Sweep fixed OCR variants on note pages still lacking a Finding.

This is a development experiment. Runtime promotion, if any, must remain
additive, run only after exact and anchored fuzzy parsing abstain, and require
two independent readings with no tied conflict.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.evidence_cache import packet_from_record
from mib.extract import _extract_finding, extract_fields, extract_fuzzy_finding
from mib.ocr import preprocess, render_page
from mib.policy import Policy
from mib.roi_ocr import ROI_DPI, TEMPLATE_REGIONS

VALUES = ("APPROVED", "DENIED", "NEEDS_REVIEW")


def _compact(value: str) -> str:
    return re.sub(r"[^A-Z]", "", value.upper())


def _standalone_candidate(text: str) -> str:
    """One decision token on an already-typed note, or abstain."""
    found: set[str] = set()
    for token in re.findall(r"[A-Za-z_]{5,14}", text):
        compact = _compact(token)
        if compact in {"UNAPPROVED", "DISAPPROVED"}:
            continue
        matches = [
            value for value in VALUES
            if fuzz.ratio(compact, _compact(value)) >= 88
        ]
        if len(matches) == 1:
            found.add(matches[0])
    return next(iter(found)) if len(found) == 1 else ""


def candidate(text: str) -> str:
    return (
        _extract_finding(text)[0]
        or extract_fuzzy_finding(text)[0]
        or _standalone_candidate(text)
    )


def ocr_text(image: Image.Image, psm: int) -> str:
    return pytesseract.image_to_string(
        image,
        lang="eng",
        config=f"--oem 1 --psm {psm}",
    )


def variants(
    crop: Image.Image, prefix: str = ""
) -> list[tuple[str, Image.Image, int]]:
    gray = np.array(crop.convert("L"))
    clahe = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(gray)
    _threshold, otsu = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    eroded = cv2.erode(
        gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    )
    images = {
        "gray": Image.fromarray(gray),
        "autocontrast": ImageOps.autocontrast(Image.fromarray(gray)),
        "clahe": Image.fromarray(clahe),
        "otsu": Image.fromarray(otsu),
        "eroded": Image.fromarray(eroded),
    }
    out = [
        (f"{prefix}{name}", image, psm)
        for name, image in images.items()
        for psm in (6, 11, 12)
    ]
    out.extend(
        [
            (
                f"{prefix}rotate90",
                images["gray"].rotate(90, expand=True),
                11,
            ),
            (
                f"{prefix}rotate270",
                images["gray"].rotate(270, expand=True),
                11,
            ),
        ]
    )
    return out


def focused_variants(crop: Image.Image) -> list[tuple[str, Image.Image, int]]:
    """Extra readings of only the title/finding/reason band.

    The broad template crop includes most of the page table. On damaged scans,
    those rules and stamps can dominate layout analysis even though the
    finding line itself remains visibly legible.
    """
    gray = crop.convert("L")
    array = np.array(gray)
    images = {
        "focus-gray": gray,
        "focus-autocontrast": ImageOps.autocontrast(gray),
        "focus-otsu": Image.fromarray(
            cv2.threshold(
                array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )[1]
        ),
    }
    return [
        (name, image, psm)
        for name, image in images.items()
        for psm in (6, 7, 11, 12, 13)
    ]


def orientation_variants(
    page: Image.Image,
) -> list[tuple[str, Image.Image, int]]:
    """Read pages whose entire scan is quarter-turned inside the PDF."""
    gray = page.convert("L")
    return [
        (f"page-rotate{angle}", gray.rotate(angle, expand=True), psm)
        for angle in (90, 270)
        for psm in (6, 11)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    truth = {
        row["case_id"]: row["adjudication"]
        for row in csv.DictReader(open(args.labels, newline=""))
    }
    policy = Policy.load()
    targets: list[tuple[str, int]] = []
    with open(args.cache) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            for page in packet.pages:
                if page.doc_type != "adjudicator_note":
                    continue
                exact = extract_fields(
                    page.text, policy, words=page.words
                )["adjudicator_finding"][0]
                if not exact and not extract_fuzzy_finding(page.text)[0]:
                    targets.append((packet.case_id, page.number))

    region = TEMPLATE_REGIONS["adjudicator_note"]
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for index, (case_id, page_number) in enumerate(targets, start=1):
            image = render_page(
                str(Path(args.pdf_dir) / f"{case_id}.pdf"),
                page_number - 1,
                ROI_DPI,
            )
            if image is None:
                continue
            processed = preprocess(image)
            pixels_per_point = ROI_DPI / 72.0
            left, top, right, bottom = region.bbox
            crop = processed.crop(
                (
                    round(left * pixels_per_point),
                    round(top * pixels_per_point),
                    round(right * pixels_per_point),
                    round(bottom * pixels_per_point),
                )
            )
            focused = processed.crop(
                (
                    round(25.0 * pixels_per_point),
                    round(25.0 * pixels_per_point),
                    round(575.0 * pixels_per_point),
                    round(160.0 * pixels_per_point),
                )
            )
            readings = []
            votes: dict[str, list[str]] = defaultdict(list)
            all_variants = (
                variants(crop)
                + focused_variants(focused)
                + orientation_variants(processed)
            )
            for name, variant, psm in all_variants:
                text = ocr_text(variant, psm)
                value = candidate(text)
                readings.append(
                    {"variant": f"{name}-psm{psm}", "value": value, "text": text}
                )
                if value:
                    votes[value].append(f"{name}-psm{psm}")
            ranked = sorted(
                votes.items(),
                key=lambda item: (-len(item[1]), item[0]),
            )
            selected = ""
            if ranked and len(ranked[0][1]) >= 2:
                if len(ranked) == 1 or len(ranked[0][1]) > len(ranked[1][1]):
                    selected = ranked[0][0]
            record = {
                "case_id": case_id,
                "page_number": page_number,
                "truth": truth.get(case_id, ""),
                "selected": selected,
                "votes": {key: value for key, value in sorted(votes.items())},
                "readings": readings,
            }
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            print(
                f"{index:02d}/{len(targets):02d} {case_id} "
                f"truth={record['truth']} selected={selected or 'ABSTAIN'}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
