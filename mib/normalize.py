"""Field normalizers — snap noisy OCR output onto the scored value space.

69% of the extraction points (31 of 45 raw) are closed enums of at most 13
items, so most OCR damage is repairable by fuzzy-matching to a known vocabulary
rather than by improving OCR itself. Everything here returns
(value, confidence) so the evidence ledger can record how much to trust it.

Confidences are calibration inputs, not decoration: a low-confidence value that
survives resolution should widen the class posteriors and pull the case toward
NEEDS_REVIEW.
"""

from __future__ import annotations

import datetime as _dt
import re
import unicodedata

from rapidfuzz import fuzz, process

# Glyphs OCR routinely swaps. Applied only in digit contexts, where the
# direction is unambiguous — never to free text, where 'O'->'0' would corrupt
# names. rn->m is the classic ligature confusion and is handled separately.
_DIGIT_LOOKALIKES = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "i": "1", "|": "1",
    "S": "5", "s": "5",
    "B": "8",
    "Z": "2", "z": "2",
    "G": "6",
    "T": "7",
})

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"), ("feb", "february"), ("mar", "march"),
            ("apr", "april"), ("may",), ("jun", "june"),
            ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"),
            ("oct", "october"), ("nov", "november"), ("dec", "december"),
        ],
        start=1,
    )
    for m in names
}


def _fold(s: str) -> str:
    """Aggressive fold for matching only — never for output.

    Strips accents, lowercases, maps the rn/m ligature confusion, and treats
    underscores, hyphens and spaces as equivalent so 'ORION GRAYS',
    'orion-grays' and 'ORION_GRAYS' all collide.
    """
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.casefold().replace("rn", "m")
    s = re.sub(r"[\s_\-]+", " ", s)
    return re.sub(r"[^a-z0-9 ]+", "", s).strip()


def snap_enum(
    raw: str, vocabulary: list[str], min_score: float = 70.0
) -> tuple[str, float]:
    """Snap noisy text to the closest vocabulary entry.

    Returns ('', 0.0) when the input is empty or nothing clears `min_score`,
    which the caller must treat as "unknown from trusted evidence" rather than
    silently substituting a plausible value.
    """
    folded = _fold(raw)
    if not folded or not vocabulary:
        return "", 0.0

    choices = {_fold(v): v for v in vocabulary}
    if folded in choices:
        return choices[folded], 1.0

    # WRatio handles substring and token-order damage better than plain ratio,
    # which matters when OCR splices a label into the value ("Species ORION").
    match = process.extractOne(folded, list(choices), scorer=fuzz.WRatio)
    if match is None or match[1] < min_score:
        return "", 0.0
    return choices[match[0]], round(match[1] / 100.0, 4)


def normalize_date(raw: str, prefer_month_first: bool = True) -> tuple[str, float]:
    """Parse a date out of messy text and return ('YYYY-MM-DD', confidence).

    Ambiguous all-numeric dates where both components are <= 12 cannot be
    resolved from the string alone, so they return a deliberately lower
    confidence — the ledger uses that to prefer an unambiguous source on
    another page. Never raises.
    """
    text = " ".join(str(raw or "").split())
    if not text:
        return "", 0.0

    def _build(y: int, m: int, d: int, conf: float) -> tuple[str, float]:
        try:
            return _dt.date(y, m, d).isoformat(), conf
        except ValueError:
            return "", 0.0

    def _year(tok: str) -> int:
        y = int(tok)
        if y >= 100:
            return y
        return 2000 + y if y <= 49 else 1900 + y

    # ISO first — unambiguous, and the format the evaluator wants back.
    if m := re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", text):
        return _build(int(m[1]), int(m[2]), int(m[3]), 1.0)

    # Textual month, either order. Also unambiguous.
    month_alt = "|".join(sorted(_MONTHS, key=len, reverse=True))
    if m := re.search(rf"\b(\d{{1,2}})\s*(?:st|nd|rd|th)?\s+({month_alt})\.?,?\s+(\d{{2,4}})\b", text, re.I):
        return _build(_year(m[3]), _MONTHS[m[2].lower()], int(m[1]), 0.97)
    if m := re.search(rf"\b({month_alt})\.?\s+(\d{{1,2}})\s*(?:st|nd|rd|th)?,?\s+(\d{{2,4}})\b", text, re.I):
        return _build(_year(m[3]), _MONTHS[m[1].lower()], int(m[2]), 0.97)

    # All-numeric. Order may be genuinely undecidable.
    if m := re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", text):
        a, b, year = int(m[1]), int(m[2]), _year(m[3])
        if a > 12 and b <= 12:
            return _build(year, b, a, 0.95)          # must be DD/MM
        if b > 12 and a <= 12:
            return _build(year, a, b, 0.95)          # must be MM/DD
        if a <= 12 and b <= 12:
            month, day = (a, b) if prefer_month_first else (b, a)
            return _build(year, month, day, 0.55)    # ambiguous — flag it
    return "", 0.0


def normalize_flags(raw: str, vocabulary: list[str]) -> tuple[str, float]:
    """Normalize a pipe-delimited risk-flag set.

    Mirrors evaluate.py:normalize_flags — sorted, deduplicated, '|'-joined, with
    empty/'none'/'null'/'unknown' all collapsing to 'none'. Parts that match no
    vocabulary entry are dropped rather than passed through, so OCR garbage
    cannot invent a disqualifying flag. Confidence is the weakest part, since
    one bad flag can flip an adjudication.
    """
    text = " ".join(str(raw or "").split()).casefold()
    if text in {"", "none", "null", "unknown"}:
        return "none", 1.0

    matched, confidences = set(), []
    for part in text.split("|"):
        if not part.strip():
            continue
        value, conf = snap_enum(part, vocabulary)
        if value:
            matched.add(value)
            confidences.append(conf)

    if not matched:
        # Something was written but nothing resolved — 'none' is the safe
        # rendering, but say so with low confidence.
        return "none", 0.3
    return "|".join(sorted(matched)), round(min(confidences), 4)


def normalize_id(raw: str, prefix: str, digits: int) -> tuple[str, float]:
    """Extract a PREFIX-NNNN identifier, repairing digit-position lookalikes.

    'SPN 1O42' -> ('SPN-1042', ...) because O can only be 0 in a digit slot.
    The strict validator rejects any sponsor_id not matching ^SPN-[0-9]{4}$, so
    a row carrying a malformed id is worse than one carrying a wrong id.
    """
    text = str(raw or "")
    if not text:
        return "", 0.0

    # Allow lookalike glyphs inside the digit run, then repair them.
    pattern = re.compile(
        rf"{re.escape(prefix)}\s*[-–—:]?\s*([0-9OoQDIlia|SsBZzGT]{{{digits}}})",
        re.I,
    )
    m = pattern.search(text)
    if not m:
        return "", 0.0

    body = m[1]
    repaired = body.translate(_DIGIT_LOOKALIKES)
    if not repaired.isdigit() or len(repaired) != digits:
        return "", 0.0

    # Exact digits are certain; repaired glyphs are a judgement call, so scale
    # confidence by how much substitution was needed.
    substitutions = sum(1 for a, b in zip(body, repaired) if a != b)
    confidence = 1.0 if substitutions == 0 else max(0.55, 1.0 - 0.15 * substitutions)
    return f"{prefix.upper()}-{repaired}", round(confidence, 4)
