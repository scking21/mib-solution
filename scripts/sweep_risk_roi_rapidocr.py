#!/usr/bin/env python3
"""Asymmetric monotonic fusion of RapidOCR risk reads with the Tesseract baseline.

Development-only model selection. Nothing here is imported by ``mib/`` and
RapidOCR never enters the container runtime unless a separate, deliberate
promotion adds it to ``requirements.txt``.

The fusion rule under test, stated so it can be falsified:

  1. Every risk flag the existing trusted path already found is RETAINED.
     RapidOCR can never remove or overwrite a flag.
  2. A RapidOCR-only flag is ADDED only when it maps unambiguously onto the
     closed disqualifying vocabulary, read from the correct trusted ROI
     (``TEMPLATE_REGIONS["biometric_slip"]``). Review-only flags are ignored:
     they do not carry the monotonicity guarantee below.
  3. Therefore adjudication can only become more conservative, never more
     permissive.

Why (3) is a proof and not a hope. ``policy.cascade`` places
``disqualifying_flag`` fourth, above every terminal except ``note_approved`` /
``note_denied`` / ``note_review``, which fire first and are untouched. The fitted
posterior for that terminal is DENIED 0.972 / APPROVED 0.014, so the
expected-value rule in ``mib/decide.py`` scores APPROVED at -3.76 against DENIED
at +7.79. Adding a disqualifying flag can move a case onto ``disqualifying_flag``
and nowhere else, and that terminal cannot emit APPROVED. A new catastrophic
false approval is thus structurally impossible, independent of how badly
RapidOCR misreads. The residual risk is the *other* direction — converting a
truly-APPROVED case to DENIED, which costs 8 raw points and is what the
true-none controls in this sweep are here to expose.

Population deliberately includes controls: every packet whose current prediction
says ``risk_flags=none`` and that has a biometric slip, whether or not truth
carries a flag. A variant that recovers one flag while inventing another is
therefore priced, not showcased.

Usage:
  scan   render + RapidOCR over the candidate ROIs, write per-case readings
  fuse   apply the fusion, rebuild predictions, score against truth
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.evidence_cache import packet_from_record
from mib.ingest import Word, redact_visible_injection, words_to_text
from mib.ocr import preprocess, render_page
from mib.policy import DEFAULT_POLICY_PATH, Policy, parse_flags
from mib.roi_ocr import ROI_DPI, TEMPLATE_REGIONS, _risk_reading


def _load_jsonl(path: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["case_id"]] = row
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _crop_roi(pdf_path: str, page_index: int):
    """Render one page and return the trusted biometric-slip crop."""
    image = render_page(pdf_path, page_index, ROI_DPI)
    if image is None:
        return None, None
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
    return crop, (left, top)


def _rapid_words(result, scale: float, offset_x: float, offset_y: float) -> list[Word]:
    """Convert a RapidOCR result into the Word geometry the readers expect.

    Reusing mib.roi_ocr._risk_reading downstream is deliberate: the closed
    vocabulary mapping, the fuzzy threshold and the label-anchored window are
    then byte-identical between the Tesseract arm and this one, so the A/B
    measures the *engine* and not two different post-processors.
    """
    words: list[Word] = []
    if result is None or result.boxes is None or result.txts is None:
        return words
    for box, text in zip(result.boxes, result.txts):
        token = (text or "").strip()
        if not token:
            continue
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        words.append(
            Word(
                text=token,
                x0=offset_x + min(xs) * scale,
                top=offset_y + min(ys) * scale,
                x1=offset_x + max(xs) * scale,
                bottom=offset_y + max(ys) * scale,
            )
        )
    return words


def stage_scan(args: argparse.Namespace) -> int:
    from rapidocr import RapidOCR

    policy = Policy.load(args.policy)
    disqualifying = set(policy.spec["vocab"]["disqualifying_flags"])
    predictions = _load_jsonl(args.predictions)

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

    engine = RapidOCR()
    scale = 72.0 / ROI_DPI
    rows: list[dict] = []
    started = time.time()
    for index, (case_id, pdf_path, page_index) in enumerate(tasks, start=1):
        row = {"case_id": case_id, "flag": "", "confidence": 0.0, "text": "",
               "elapse_s": 0.0, "error": ""}
        try:
            crop, offset = _crop_roi(pdf_path, page_index)
            if crop is None:
                row["error"] = "render failed"
            else:
                array = np.array(crop.convert("RGB"))
                begin = time.time()
                result = engine(array)
                row["elapse_s"] = round(time.time() - begin, 4)
                words = _rapid_words(result, scale, offset[0], offset[1])
                row["raw_text"] = words_to_text(words)
                # A stronger detector surfaces MORE injected text, not less, so
                # this arm needs the same defence the Tesseract arm already gets
                # (mib/ingest.py:385). Without it the engine upgrade would be a
                # trust-boundary regression: an injected "answer key" naming a
                # disqualifying flag would be promoted to trusted evidence.
                words, redacted = redact_visible_injection(words)
                row["redacted"] = redacted
                row["text"] = words_to_text(words)
                flag, confidence = _risk_reading(words)
                # Rule 2: disqualifying vocabulary only. A review-only flag does
                # not route to the disqualifying_flag terminal, so it carries no
                # monotonicity guarantee and is dropped here rather than trusted.
                kept = sorted(set(parse_flags(flag)) & disqualifying)
                row["flag"] = "|".join(kept)
                row["confidence"] = round(float(confidence), 4)
        except Exception as exc:  # dev harness: record and continue
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        if index % 25 == 0:
            print(f"  scanned {index}/{len(tasks)}", flush=True)

    _write_jsonl(Path(args.out), sorted(rows, key=lambda r: r["case_id"]))
    timed = [r["elapse_s"] for r in rows if r["elapse_s"] > 0]
    found = sum(1 for r in rows if r["flag"])
    print(
        f"scanned {len(rows)} ROIs in {time.time() - started:.1f}s; "
        f"{found} disqualifying reads; "
        f"mean engine {np.mean(timed) if timed else 0:.3f}s, "
        f"p95 {np.percentile(timed, 95) if timed else 0:.3f}s"
    )
    return 0


def stage_fuse(args: argparse.Namespace) -> int:
    """Apply the fusion through the real prediction path and score it."""
    import mib.cli as cli
    from mib.policy import Policy as _Policy

    readings = _load_jsonl(args.readings)
    overrides = {
        case_id: row["flag"]
        for case_id, row in readings.items()
        if row.get("flag") and not row.get("error")
    }
    if args.min_confidence > 0:
        overrides = {
            case_id: flag
            for case_id, flag in overrides.items()
            if readings[case_id]["confidence"] >= args.min_confidence
        }

    # Patch the extraction seam rather than duplicating predict_packet, so the
    # case build, cascade, evidence_key bucketing, posterior lookup and EV rule
    # under test are the production ones and cannot drift from them.
    original_extract = cli._extract_packet

    def extract_with_fusion(packet, policy):
        fields, agreement = original_extract(packet, policy)
        extra = overrides.get(packet.case_id)
        if extra:
            current, current_confidence = fields.get("risk_flags", ("", 0.0))
            fused = sorted(set(parse_flags(current)) | set(parse_flags(extra)))
            value = "|".join(fused) if fused else "none"
            confidence = max(
                current_confidence, float(readings[packet.case_id]["confidence"])
            )
            fields["risk_flags"] = (value, confidence)
        return fields, agreement

    cli._extract_packet = extract_with_fusion
    try:
        policy = _Policy.load(args.policy)
        with open(args.posteriors) as handle:
            posteriors = json.load(handle)
        rows: list[dict] = []
        with open(args.cache) as handle:
            for line in handle:
                if not line.strip():
                    continue
                packet = packet_from_record(json.loads(line))
                rows.append(cli.predict_packet(packet, policy, posteriors))
    finally:
        cli._extract_packet = original_extract

    _write_jsonl(Path(args.out), sorted(rows, key=lambda r: r["case_id"]))

    # Control accounting against truth, independent of the evaluator.
    with open(args.truth, newline="") as handle:
        truth = {row["case_id"]: row for row in csv.DictReader(handle)}
    baseline = _load_jsonl(args.predictions)
    counts: Counter[str] = Counter()
    damage: list[str] = []
    for case_id, extra in overrides.items():
        expected = set(parse_flags(truth[case_id]["risk_flags"]))
        added = set(parse_flags(extra))
        if added <= expected:
            counts["correct_addition"] += 1
        elif added & expected:
            counts["partial_addition"] += 1
        else:
            counts["invented_flag"] += 1
            damage.append(case_id)
        before = baseline[case_id]["adjudication"]
        after = next(r for r in rows if r["case_id"] == case_id)["adjudication"]
        if before != after:
            counts[f"adjudication_{before}_to_{after}"] += 1

    print(f"fused {len(overrides)} cases")
    for key, value in sorted(counts.items()):
        print(f"  {key}: {value}")
    if damage:
        print(f"  invented-flag cases: {', '.join(sorted(damage)[:10])}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)

    scan = sub.add_parser("scan")
    scan.add_argument("--cache", required=True)
    scan.add_argument("--pdf-dir", required=True)
    scan.add_argument("--predictions", required=True)
    scan.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    scan.add_argument("--out", required=True)
    scan.set_defaults(func=stage_scan)

    fuse = sub.add_parser("fuse")
    fuse.add_argument("--cache", required=True)
    fuse.add_argument("--readings", required=True)
    fuse.add_argument("--predictions", required=True)
    fuse.add_argument("--truth", required=True)
    fuse.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    fuse.add_argument(
        "--posteriors",
        default=str(Path(__file__).resolve().parent.parent / "rules" / "posteriors.json"),
    )
    fuse.add_argument("--min-confidence", type=float, default=0.0)
    fuse.add_argument("--out", required=True)
    fuse.set_defaults(func=stage_fuse)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
