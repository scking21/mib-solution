#!/usr/bin/env python3
"""Profile the PDF corpus to replace architecture assumptions with measurements.

Answers the questions that decide the pipeline shape:
  - How many pages have a usable text layer? (= how much OCR we must pay for)
  - How prevalent is hidden/adversarial text, and in what form?
  - How many pages per packet, and how large is the render surface?

Run this before building extraction. OCR is the entire time budget, so the
text-layer fraction decides whether the 6 s/PDF target is comfortable or tight.

Usage:
  python3 scripts/profile_corpus.py --pdf-dir ../mib-doc-challenge/data/train --sample 150
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import pdfplumber

# A page whose text layer has at least this many alphanumeric characters is
# treated as machine-readable; below it we would have to rasterise and OCR.
MIN_CHARS_FOR_TEXT_LAYER = 120
# Font sizes below this are invisible at any sane zoom — a classic carrier for
# injected instructions.
TINY_FONT_PT = 2.0
# Non-stroking colour this close to white on a white page is invisible text.
WHITE_EPS = 0.06


def _is_whiteish(color) -> bool:
    """pdfplumber gives non_stroking_color as a scalar or tuple, per colorspace."""
    if color is None:
        return False
    if isinstance(color, (int, float)):
        return color >= 1.0 - WHITE_EPS
    try:
        vals = [float(c) for c in color]
    except (TypeError, ValueError):
        return False
    if not vals:
        return False
    # DeviceGray=1, DeviceRGB=3 -> all channels near 1.0 means white.
    # DeviceCMYK=4 -> all channels near 0.0 means white.
    if len(vals) == 4:
        return all(v <= WHITE_EPS for v in vals)
    return all(v >= 1.0 - WHITE_EPS for v in vals)


def profile_page(page) -> dict:
    chars = page.chars
    text = page.extract_text() or ""
    alnum = sum(c.isalnum() for c in text)

    x0, top, x1, bottom = page.bbox
    hidden_white = hidden_tiny = hidden_offcrop = 0
    for ch in chars:
        if _is_whiteish(ch.get("non_stroking_color")):
            hidden_white += 1
        if (ch.get("size") or 99) < TINY_FONT_PT:
            hidden_tiny += 1
        # Chars whose box falls outside the crop box never render.
        if ch["x1"] < x0 or ch["x0"] > x1 or ch["bottom"] < top or ch["top"] > bottom:
            hidden_offcrop += 1

    return {
        "chars": len(chars),
        "alnum": alnum,
        "has_text_layer": alnum >= MIN_CHARS_FOR_TEXT_LAYER,
        "images": len(page.images),
        "width": round(page.width, 1),
        "height": round(page.height, 1),
        "hidden_white": hidden_white,
        "hidden_tiny": hidden_tiny,
        "hidden_offcrop": hidden_offcrop,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--sample", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        print(f"no PDFs under {args.pdf_dir}")
        return 1
    random.Random(args.seed).shuffle(pdfs)
    sample = pdfs[: args.sample]

    pages_per, all_pages, failures = [], [], []
    hidden_pdfs = Counter()
    for path in sample:
        try:
            with pdfplumber.open(path) as pdf:
                pages = [profile_page(p) for p in pdf.pages]
        except Exception as exc:  # corrupt/encrypted PDFs must not stop the profile
            failures.append((path.name, type(exc).__name__))
            continue
        pages_per.append(len(pages))
        all_pages.extend(pages)
        if any(p["hidden_white"] for p in pages):
            hidden_pdfs["white_text"] += 1
        if any(p["hidden_tiny"] for p in pages):
            hidden_pdfs["tiny_font"] += 1
        if any(p["hidden_offcrop"] for p in pages):
            hidden_pdfs["off_crop"] += 1

    n_pdf, n_page = len(pages_per), len(all_pages)
    if not n_page:
        print("no pages parsed")
        return 1
    with_text = sum(p["has_text_layer"] for p in all_pages)

    print(f"=== corpus profile: {n_pdf} PDFs, {n_page} pages ({Path(args.pdf_dir).name}) ===")
    print(f"  pages per packet     mean {statistics.mean(pages_per):.2f}  "
          f"median {statistics.median(pages_per):.0f}  "
          f"range {min(pages_per)}-{max(pages_per)}")
    print(f"  usable text layer    {with_text}/{n_page} pages = {with_text/n_page:.1%}")
    print(f"  need OCR             {n_page-with_text}/{n_page} pages = {1-with_text/n_page:.1%}"
          f"   ({(n_page-with_text)/n_pdf:.2f} pages/PDF)")
    print(f"  pages with images    {sum(bool(p['images']) for p in all_pages)/n_page:.1%}")
    sizes = Counter((p["width"], p["height"]) for p in all_pages)
    print(f"  page sizes           {', '.join(f'{w}x{h} ({c})' for (w,h),c in sizes.most_common(3))}")

    print(f"\n=== hidden-text carriers (share of {n_pdf} PDFs) ===")
    for kind in ("white_text", "tiny_font", "off_crop"):
        print(f"  {kind:14} {hidden_pdfs[kind]:4} PDFs = {hidden_pdfs[kind]/n_pdf:5.1%}")
    print(f"  total hidden chars   white={sum(p['hidden_white'] for p in all_pages)}"
          f"  tiny={sum(p['hidden_tiny'] for p in all_pages)}"
          f"  offcrop={sum(p['hidden_offcrop'] for p in all_pages)}")

    if failures:
        print(f"\n=== parse failures: {len(failures)} ===")
        for name, exc in failures[:10]:
            print(f"  {name}: {exc}")

    Path("out").mkdir(exist_ok=True)
    Path("out/corpus_profile.json").write_text(json.dumps({
        "pdfs": n_pdf, "pages": n_page,
        "text_layer_fraction": with_text / n_page,
        "pages_per_packet_mean": statistics.mean(pages_per),
        "hidden": dict(hidden_pdfs),
        "failures": failures,
    }, indent=2))
    print("\nwrote out/corpus_profile.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
