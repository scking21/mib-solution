"""Template-aligned high-resolution OCR for decisive page regions.

Whole-page layout analysis is the right default, but it can discard a small
field as background when the rest of a damaged page is noisy. The corpus uses
US-Letter pages and a small, fixed template vocabulary, so decisive header/table
regions can be cropped in PDF-point coordinates and OCR'd independently.

This is deliberately narrow. It does not replace trusted native text or the
whole-page OCR pass; it contributes an additional visible-text reading for:

* biometric risk flags;
* rank-1 adjudicator findings;
* damaged fee receipts and intake forms.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps
from rapidfuzz import fuzz

from .extract import (
    LABELS,
    _extract_finding,
    _candidate_windows,
    _fuzzy_flag_tokens,
    extract_corrections,
    extract_fields,
    extract_fuzzy_finding,
)
from .ingest import Word, redact_visible_injection, words_to_text
from .normalize import normalize_flags
from .ocr import preprocess, render_page
from .policy import Policy

ROI_DPI = int(os.environ.get("MIB_ROI_DPI", "450"))
ROI_ENABLED = os.environ.get("MIB_ROI", "1") == "1"
ROI_MIN_WORD_CONF = float(os.environ.get("MIB_ROI_MIN_CONF", "20"))
ROI_ENSEMBLE = os.environ.get("MIB_ROI_ENSEMBLE", "1") == "1"
ROI_FLAG_MIN_CONF = float(os.environ.get("MIB_ROI_FLAG_MIN_CONF", "0.74"))
ROI_FEE_ENSEMBLE = os.environ.get("MIB_ROI_FEE_ENSEMBLE", "1") == "1"
ROI_ADJUDICATOR_ENSEMBLE = (
    os.environ.get("MIB_ROI_ADJUDICATOR_ENSEMBLE", "1") == "1"
)
ROI_TESSERACT_TIMEOUT_S = float(
    os.environ.get("MIB_ROI_TESSERACT_TIMEOUT_S", "8")
)

# Loaded once per worker. This is used only to normalize a risk reading already
# present inside the biometric crop; it does not adjudicate the packet.
_FLAG_POLICY = Policy.load()


@dataclass(frozen=True)
class TemplateRegion:
    """One page-template crop in PDF points, origin at the page top-left."""

    name: str
    bbox: tuple[float, float, float, float]
    psm: int = 11
    only_when_page_needs_ocr: bool = False


# These boxes are intentionally generous around the decisive table/header. A
# tight crop is brittle under the corpus's small rotations; a whole-page crop
# recreates the layout-analysis failure this module exists to avoid.
TEMPLATE_REGIONS: dict[str, TemplateRegion] = {
    "biometric_slip": TemplateRegion(
        "biometric_header", (25.0, 45.0, 380.0, 220.0), psm=11
    ),
    "adjudicator_note": TemplateRegion(
        "adjudicator_finding", (25.0, 45.0, 575.0, 360.0), psm=11
    ),
    "fee_receipt": TemplateRegion(
        "fee_table", (25.0, 45.0, 520.0, 320.0), psm=11,
        only_when_page_needs_ocr=True,
    ),
    "intake_form": TemplateRegion(
        "intake_table", (25.0, 45.0, 540.0, 500.0), psm=11,
        only_when_page_needs_ocr=True,
    ),
}

# Only these field-specific lines are allowed to leave each crop. Appending an
# entire high-resolution crop lets an OCR variant of an unrelated applicant or
# home world compete with a correct native value elsewhere in the packet. ROI
# is a scalpel: it supplies the decisive field the crop was designed for.
_FLAG_NAMES = (
    "memory_tampering",
    "planetary_embargo",
    "active_warrant",
    "biohazard_red",
    "identity_conflict",
    "sponsor_mismatch",
    "illegible_biometrics",
    "rescinded_denial",
)
_FEE_VALUES = ("unpaid", "waived", "unknown", "paid")
_FEE_LINE_BBOX = (25.0, 68.0, 360.0, 145.0)
_REGION_LINE_PATTERNS: dict[str, re.Pattern] = {
    "biometric_header": re.compile(
        r"observ\w*\s+f\w*|" + "|".join(re.escape(x) for x in _FLAG_NAMES),
        re.I,
    ),
    "adjudicator_finding": re.compile(
        r"\bfinding\b|\breason\b|revok|\bapproved\b|\bdenied\b|needs[_ ]review",
        re.I,
    ),
    "fee_table": re.compile(
        r"fee\s*status|waiver\s*code|\b(?:paid|unpaid|waived|unknown)\b",
        re.I,
    ),
    "intake_table": re.compile(
        r"\bspecies\b|\bvisa\b"
        r"|\barrival\b|\bdate\s+of\s+arrival\b|\bentry\s+date\b"
        r"|\bdeclared\s+purpose\b|\bpurpose\s+of\s+visit\b"
        r"|\b20\d\d[-/]\d\d[-/]\d\d\b",
        re.I,
    ),
}

_INTAKE_ROW_FIELDS: tuple[tuple[str, re.Pattern], ...] = (
    ("species_code", re.compile(r"\bspecies\b", re.I)),
    ("visa_class", re.compile(r"\bvisa\b", re.I)),
    (
        "declared_purpose",
        re.compile(r"\bdeclared\s+purpose\b|\bpurpose\s+of\s+visit\b", re.I),
    ),
    (
        "arrival_date",
        re.compile(
            r"\barrival\b|\bdate\s+of\s+arrival\b|\bentry\s+date\b"
            r"|\b20\d\d[-/]\d\d[-/]\d\d\b",
            re.I,
        ),
    ),
)


def region_for(doc_type: str, needs_ocr: bool) -> TemplateRegion | None:
    """Return the applicable region, if this page merits a second reading."""
    if not ROI_ENABLED:
        return None
    region = TEMPLATE_REGIONS.get(doc_type)
    if region is None:
        return None
    if region.only_when_page_needs_ocr and not needs_ocr:
        return None
    return region


def filter_region_text(
    region_name: str, words: list[Word], existing_text: str = ""
) -> str:
    """Keep only the decisive labelled lines for one template crop."""
    text = words_to_text(words)
    if region_name == "biometric_header":
        flag, confidence = _risk_reading(words)
        if flag and confidence >= ROI_FLAG_MIN_CONF:
            # Emit a canonical labelled reading. The normalizer is bounded to
            # the policy vocabulary, and the caller has already applied the
            # visible-injection quarantine to these exact OCR words.
            return f"Observed flags: {flag}"
    if region_name == "fee_line_ensemble":
        value, _confidence = _fee_reading(words)
        if value and value != "unknown":
            return f"Fee Status: {value}"
        return ""

    pattern = _REGION_LINE_PATTERNS.get(region_name)
    if pattern is None:
        return ""
    if region_name == "intake_table":
        # A second OCR reading may fill a blank but must never compete with a
        # value whole-page extraction already recovered. The broad-crop A/B
        # found four exact fixes but three regressions, including one decision
        # regression; every regression was caused by such competition.
        existing = (
            extract_fields(existing_text, _FLAG_POLICY) if existing_text else {}
        )
        kept = []
        for line in text.splitlines():
            field = next(
                (
                    candidate
                    for candidate, row_pattern in _INTAKE_ROW_FIELDS
                    if row_pattern.search(line)
                ),
                "",
            )
            if (
                field
                and not existing.get(field, ("", 0.0))[0]
                and pattern.search(line)
            ):
                kept.append(line)
        return "\n".join(kept)
    return "\n".join(
        line for line in text.splitlines() if pattern.search(line)
    )


def _region_words(
    data: dict, scale: float, offset_x: float, offset_y: float
) -> list[Word]:
    words: list[Word] = []
    for i, raw in enumerate(data.get("text", [])):
        token = (raw or "").strip()
        if not token:
            continue
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError, KeyError):
            confidence = -1.0
        if confidence < ROI_MIN_WORD_CONF:
            continue
        x = offset_x + data["left"][i] * scale
        y = offset_y + data["top"][i] * scale
        width = data["width"][i] * scale
        height = data["height"][i] * scale
        words.append(
            Word(
                text=token,
                x0=x,
                top=y,
                x1=x + width,
                bottom=y + height,
            )
        )
    return words


def _ocr_words(
    image: Image.Image,
    psm: int,
    scale: float,
    offset_x: float,
    offset_y: float,
) -> list[Word]:
    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT,
        timeout=ROI_TESSERACT_TIMEOUT_S,
    )
    return _region_words(data, scale, offset_x, offset_y)


def _risk_reading(words: list[Word]) -> tuple[str, float]:
    text = words_to_text(words)
    vocabulary = (
        list(_FLAG_POLICY.spec["vocab"]["disqualifying_flags"])
        + list(_FLAG_POLICY.spec["vocab"]["review_flags"])
    )
    exact = [
        flag for flag in vocabulary
        if re.search(rf"\b{re.escape(flag)}\b", text, re.I)
    ]
    fuzzy, fuzzy_confidence = _fuzzy_flag_tokens(text, vocabulary)
    if exact or fuzzy:
        flags = sorted(set(exact or fuzzy))
        return "|".join(flags), 1.0 if exact else fuzzy_confidence

    # Label-anchored snapping recovers damage such as
    # "Observed flags: sponsor mamatch". Require at least six letters in the
    # value window: without this, a three-letter fragment like "ics" scores
    # highly against "illegible_biometrics" through substring similarity.
    for window in _candidate_windows(text, [], LABELS["risk_flags"]):
        if len(re.sub(r"[^A-Za-z]", "", window)) < 6:
            continue
        flag, confidence = normalize_flags(window, vocabulary)
        if flag != "none" and confidence >= ROI_FLAG_MIN_CONF:
            return flag, confidence
    return "", 0.0


def _fee_reading(words: list[Word]) -> tuple[str, float]:
    """Read one status from a fee-line crop, abstaining on ambiguity."""
    text = words_to_text(words)
    exact = [
        value
        for value in _FEE_VALUES
        if re.search(rf"\b{value}\b", text, re.I)
    ]
    if len(exact) == 1:
        return exact[0], 1.0
    if len(exact) > 1:
        return "", 0.0

    best = ("", 0.0)
    for token in re.findall(r"[A-Za-z]{4,9}", text):
        for value in _FEE_VALUES:
            confidence = fuzz.ratio(token.casefold(), value) / 100.0
            if confidence > best[1]:
                best = (value, confidence)
    return best if best[1] >= 0.72 else ("", 0.0)


def _select_fee_candidate(candidates: list[list[Word]]) -> list[Word]:
    """Select one supported non-unknown reading; conflict means abstain."""
    votes: dict[str, list[tuple[float, int, list[Word]]]] = {}
    for index, candidate in enumerate(candidates):
        value, confidence = _fee_reading(candidate)
        if value and value != "unknown":
            votes.setdefault(value, []).append((confidence, -index, candidate))
    if not votes:
        return []
    ranked = sorted(
        votes.items(),
        key=lambda item: (
            -len(item[1]),
            -max(reading[0] for reading in item[1]),
            item[0],
        ),
    )
    if len(ranked[0][1]) < 2:
        return []
    if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
        return []
    return max(ranked[0][1], key=lambda item: (item[0], item[1]))[2]


def _adjudicator_reading(words: list[Word]) -> tuple[str, float]:
    """One explicit decision on an already-typed adjudicator note."""
    text = words_to_text(words)
    exact = _extract_finding(text)
    if exact[0]:
        # `_extract_finding` reports confidence 0.5 when two explicit findings
        # conflict. The ensemble must not turn line order into rank-1 evidence.
        return exact if exact[1] == 1.0 else ("", 0.0)
    fuzzy = extract_fuzzy_finding(text)
    if fuzzy[0]:
        return fuzzy

    values = ("APPROVED", "DENIED", "NEEDS_REVIEW")
    # The ensemble can safely admit the one-character terminal substitution
    # `DENIEC`: it still has a literal Finding label, and a second OCR variant
    # must independently agree before anything is emitted. Keep this local
    # rather than weakening the packet-wide fuzzy extractor.
    labelled: dict[str, float] = {}
    for match in re.finditer(
        r"\bFinding\s*[:.]?\s*([A-Za-z_]{5,14})",
        text,
        re.I,
    ):
        raw = match.group(1)
        if re.search(
            r"^(?:UNAPPROVED|DISAPPROVED)$",
            raw,
            re.I,
        ):
            continue
        scores = {
            value: fuzz.ratio(
                re.sub(r"[^A-Z]", "", raw.upper()),
                re.sub(r"[^A-Z]", "", value),
            )
            / 100.0
            for value in values
        }
        value, confidence = max(scores.items(), key=lambda item: item[1])
        if confidence >= 0.83:
            labelled[value] = max(labelled.get(value, 0.0), confidence)
    if len(labelled) == 1:
        value = next(iter(labelled))
        return value, labelled[value]
    if len(labelled) > 1:
        return "", 0.0

    # OCR may destroy the Finding label while preserving an isolated,
    # closed-vocabulary stamp line. Never scan arbitrary page prose: reason
    # lines and sample/watermark text can legitimately contain decision words
    # without being the adjudicator's finding.
    found: dict[str, float] = {}
    unsafe_context = re.compile(
        r"\b(?:reason|sample|watermark|prior|request|sponsor|registry"
        r"|never|not|void|rescinded?|crossed|unapproved|disapproved)\b",
        re.I,
    )
    for line in text.splitlines():
        tokens = re.findall(r"[A-Za-z_]{3,14}", line)
        if not tokens or len(tokens) > 2 or unsafe_context.search(line):
            continue
        line_found: dict[str, float] = {}
        for token in tokens:
            compact = re.sub(r"[^A-Z]", "", token.upper())
            scores = {
                value: fuzz.ratio(
                    compact, re.sub(r"[^A-Z]", "", value)
                ) / 100.0
                for value in values
            }
            value, confidence = max(
                scores.items(), key=lambda item: item[1]
            )
            if confidence >= 0.88:
                line_found[value] = max(
                    line_found.get(value, 0.0), confidence
                )
        if len(line_found) == 1:
            value = next(iter(line_found))
            found[value] = max(found.get(value, 0.0), line_found[value])
        elif len(line_found) > 1:
            return "", 0.0
    if len(found) != 1:
        return "", 0.0
    value = next(iter(found))
    return value, found[value]


def _select_adjudicator_candidate(
    candidates: list[list[Word]],
) -> tuple[str, list[Word]]:
    """Require two agreeing OCR variants; tied conflicts abstain."""
    votes: dict[str, list[tuple[float, int, list[Word]]]] = {}
    for index, candidate in enumerate(candidates):
        clean, redacted = redact_visible_injection(candidate)
        # Fail the entire ensemble closed if any reading sees an answer-key
        # marker. Voting first and redacting only the winner lets a cleaner OCR
        # variant hide the marker seen by another pass.
        if redacted:
            return "", []
        value, confidence = _adjudicator_reading(clean)
        if value:
            votes.setdefault(value, []).append((confidence, -index, clean))
    if not votes:
        return "", []
    ranked = sorted(
        votes.items(),
        key=lambda item: (
            -len(item[1]),
            -max(reading[0] for reading in item[1]),
            item[0],
        ),
    )
    if len(ranked[0][1]) < 2:
        return "", []
    if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
        return "", []
    value, readings = ranked[0]
    words = max(readings, key=lambda item: (item[0], item[1]))[2]
    return value, words


def adjudicator_value_present(visible_text: str) -> bool:
    """Whether ordinary extraction already recovered a note finding."""
    return bool(
        _extract_finding(visible_text)[0]
        or extract_fuzzy_finding(visible_text)[0]
    )


def ocr_adjudicator_ensemble_region(
    pdf_path: str, page_index: int
) -> tuple[str, list[Word], str]:
    """Run the selected readings on one unresolved adjudicator note."""
    if not ROI_ENABLED or not ROI_ADJUDICATOR_ENSEMBLE:
        return "", [], ""
    image = render_page(pdf_path, page_index, ROI_DPI)
    if image is None:
        return "", [], ""
    try:
        processed = preprocess(image)
        pixels_per_point = ROI_DPI / 72.0
        scale = 72.0 / ROI_DPI
        region = TEMPLATE_REGIONS["adjudicator_note"]
        left, top, right, bottom = region.bbox
        crop_box = (
            max(0, round(left * pixels_per_point)),
            max(0, round(top * pixels_per_point)),
            min(processed.width, round(right * pixels_per_point)),
            min(processed.height, round(bottom * pixels_per_point)),
        )
        gray = processed.convert("L").crop(crop_box)
        autocontrast = ImageOps.autocontrast(gray)
        candidates = [
            _ocr_words(autocontrast, 11, scale, left, top),
            _ocr_words(autocontrast, 12, scale, left, top),
            _ocr_words(gray, 11, scale, left, top),
            _ocr_words(gray, 12, scale, left, top),
        ]
        value, words = _select_adjudicator_candidate(candidates)
        if not value or not words:
            # A scan may be quarter-turned inside an otherwise ordinary PDF
            # page. Fixed template coordinates cannot reach its title band, so
            # rotate the already-rendered pixels and require two whole-page
            # layout modes to agree. Upright pages produce no decision here.
            rotated_candidates: list[list[Word]] = []
            full_gray = processed.convert("L")
            for angle in (90, 270):
                rotated = full_gray.rotate(angle, expand=True)
                rotated_candidates.extend(
                    [
                        _ocr_words(rotated, 6, scale, 0.0, 0.0),
                        _ocr_words(rotated, 11, scale, 0.0, 0.0),
                    ]
                )
            value, words = _select_adjudicator_candidate(
                rotated_candidates
            )
        if not value or not words:
            return "", [], ""
        return f"Finding: {value}", words, "adjudicator_ensemble"
    except Exception:
        return "", [], ""


def ocr_template_region(
    pdf_path: str,
    page_index: int,
    doc_type: str,
    needs_ocr: bool,
) -> tuple[str, list[Word], str]:
    """OCR one applicable template region.

    Returns ``(text, words, region_name)``. An inapplicable or failed scan is
    represented by three empty values so callers can safely treat this as an
    optional evidence source.
    """
    region = region_for(doc_type, needs_ocr)
    if region is None:
        return "", [], ""

    image = render_page(pdf_path, page_index, ROI_DPI)
    if image is None:
        return "", [], ""
    try:
        # Deskew the whole page before applying fixed PDF-point coordinates.
        # Deskewing a tiny crop has too little ink to estimate the page angle.
        processed = preprocess(image)
        pixels_per_point = ROI_DPI / 72.0
        left, top, right, bottom = region.bbox
        crop_box = (
            max(0, round(left * pixels_per_point)),
            max(0, round(top * pixels_per_point)),
            min(processed.width, round(right * pixels_per_point)),
            min(processed.height, round(bottom * pixels_per_point)),
        )
        crop = processed.crop(crop_box)
        data = pytesseract.image_to_data(
            crop,
            lang="eng",
            config=f"--oem 1 --psm {region.psm}",
            output_type=pytesseract.Output.DICT,
            timeout=ROI_TESSERACT_TIMEOUT_S,
        )
        scale = 72.0 / ROI_DPI
        words = _region_words(data, scale, left, top)

        if region.name == "biometric_header" and ROI_ENSEMBLE:
            # Measured over every unresolved biometric page: these four
            # readings recovered six exact flags plus one disqualifying subset
            # with zero invented flags across 256 true-none controls. Select
            # one best-supported reading rather than unioning variants, which
            # prevents a weak pass from adding a second hallucinated flag.
            gray = np.array(crop.convert("L"))
            clahe = cv2.createCLAHE(
                clipLimit=2.0, tileGridSize=(8, 8)
            ).apply(gray)
            eroded = cv2.erode(
                gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            )
            candidates = [
                words,
                _ocr_words(
                    Image.fromarray(clahe), 11, scale, left, top
                ),
                _ocr_words(
                    Image.fromarray(eroded), 11, scale, left, top
                ),
                _ocr_words(crop, 12, scale, left, top),
            ]
            scored = [
                (confidence, -index, candidate)
                for index, candidate in enumerate(candidates)
                if (reading := _risk_reading(candidate))[0]
                for confidence in [reading[1]]
            ]
            if scored:
                words = max(scored, key=lambda item: (item[0], item[1]))[2]

        return words_to_text(words), words, region.name
    except Exception:
        return "", [], ""


def fee_value_present(visible_text: str) -> bool:
    """Whether ordinary/legacy-ROI text already establishes a fee value."""
    corrections = extract_corrections(visible_text, _FLAG_POLICY)
    if corrections.get("fee_status", ("", 0.0))[0]:
        return True
    fields = extract_fields(visible_text, _FLAG_POLICY)
    return bool(fields.get("fee_status", ("", 0.0))[0])


def ocr_fee_line_region(
    pdf_path: str, page_index: int
) -> tuple[str, list[Word], str]:
    """Run the additive narrow Fee Status ensemble on one damaged receipt."""
    if not ROI_ENABLED or not ROI_FEE_ENSEMBLE:
        return "", [], ""
    image = render_page(pdf_path, page_index, ROI_DPI)
    if image is None:
        return "", [], ""
    try:
        processed = preprocess(image)
        pixels_per_point = ROI_DPI / 72.0
        scale = 72.0 / ROI_DPI
        left, top, right, bottom = _FEE_LINE_BBOX
        line_box = tuple(
            round(value * pixels_per_point)
            for value in (left, top, right, bottom)
        )
        raw_line = image.convert("L").crop(line_box)
        gray_line = processed.convert("L").crop(line_box)
        array = np.array(gray_line)
        autocontrast = ImageOps.autocontrast(gray_line, cutoff=1)
        clahe = Image.fromarray(
            cv2.createCLAHE(
                clipLimit=2.0, tileGridSize=(8, 8)
            ).apply(array)
        )
        eroded = Image.fromarray(
            cv2.erode(
                array,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
            )
        )
        otsu = Image.fromarray(
            cv2.threshold(
                array, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )[1]
        )
        adaptive = Image.fromarray(
            cv2.adaptiveThreshold(
                array,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                15,
            )
        )
        candidates = [
            _ocr_words(raw_line, 7, scale, left, top),
            _ocr_words(raw_line, 11, scale, left, top),
            _ocr_words(gray_line, 7, scale, left, top),
            _ocr_words(gray_line, 11, scale, left, top),
            _ocr_words(gray_line, 12, scale, left, top),
            _ocr_words(gray_line, 13, scale, left, top),
            _ocr_words(autocontrast, 7, scale, left, top),
            _ocr_words(autocontrast, 11, scale, left, top),
            _ocr_words(clahe, 7, scale, left, top),
            _ocr_words(clahe, 11, scale, left, top),
            _ocr_words(eroded, 7, scale, left, top),
            _ocr_words(eroded, 11, scale, left, top),
            _ocr_words(otsu, 7, scale, left, top),
            _ocr_words(adaptive, 7, scale, left, top),
        ]
        selected = _select_fee_candidate(candidates)
        if not selected:
            return "", [], ""
        return words_to_text(selected), selected, "fee_line_ensemble"
    except Exception:
        return "", [], ""
