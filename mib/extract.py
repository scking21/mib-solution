"""Field extraction from visible packet text.

Two strategies, chosen per field by how distinctive its vocabulary is:

  * Distinctive closed enums (`species_code`, `home_world`, `visa_class`,
    `risk_flags`) — scan the whole visible text for any vocabulary member.
    'ORION_GRAYS' and 'TRANSIT-7' cannot collide with prose, so this needs no
    label anchoring and survives layout variation.

  * Ambiguous vocabularies (`fee_status`, `declared_purpose`) — anchor on the
    field label and search a window after it. 'paid' is a substring of 'unpaid'
    and 'transit' is both a purpose and part of a visa class, so a bare scan
    would produce confident nonsense.

Everything returns (value, confidence). Extraction never invents a value: an
unresolved field comes back empty so the decision layer can widen its
posteriors rather than adjudicating on a guess.
"""

from __future__ import annotations

import datetime as dt
import re

from rapidfuzz import fuzz

from .normalize import normalize_date, normalize_flags, normalize_id, snap_enum

# Window (characters) searched after a label anchor. Wide enough to cross a
# newline and some whitespace padding, tight enough not to reach the next field.
LABEL_WINDOW = 60

LABELS = {
    "applicant_name": ["applicant name", "applicant", "name of applicant", "name"],
    "species_code": ["species code", "species"],
    "home_world": ["home world", "homeworld", "world of origin", "origin"],
    "visa_class": ["visa class", "visa", "class"],
    "sponsor_id": ["sponsor id", "sponsor", "sponsoring entity"],
    "arrival_date": ["arrival date", "date of arrival", "arrival", "entry date"],
    "declared_purpose": ["declared purpose", "purpose of visit", "purpose"],
    "risk_flags": ["risk flags", "risk flag", "flags", "risk"],
    "fee_status": ["fee status", "fee", "payment status", "payment"],
    "receipt_date": ["date received", "received", "receipt date", "intake date", "date of receipt"],
}

_VISIBLE_ISO_DATE = re.compile(r"\b20\d{2}[-/]\d{2}[-/]\d{2}\b")


def unique_visible_iso_date(text: str) -> str:
    """Return one unambiguous, calendar-valid ISO date visible in ``text``.

    This is a deliberately low-trust recovery primitive for damaged form pages
    whose arrival label was destroyed while the date itself survived. It does
    not guess among multiple dates and does not repair digits.
    """
    dates: set[str] = set()
    for raw in _VISIBLE_ISO_DATE.findall(text or ""):
        value = raw.replace("/", "-")
        try:
            dt.date.fromisoformat(value)
        except ValueError:
            continue
        dates.add(value)
    return next(iter(dates)) if len(dates) == 1 else ""


# A label word this similar to the real one is the real one, mis-read. Only
# consulted when the exact scan found nothing at all, so a clean page can never
# be re-anchored onto a fuzzy match.
#
# Two metrics, because OCR damages labels two different ways and neither metric
# catches both. Substitution keeps the length ("Apphcant" scores 82 whole-string
# but only 75 partial); truncation destroys it ("icant" scores 71 whole-string
# but 100 partial). Requiring either lets both through while still rejecting
# real words that merely rhyme — "grant" scores 43/75 and "merchant" 47/67
# against "applicant", so both stay out.
FUZZY_LABEL_MIN = 80.0
FUZZY_LABEL_PARTIAL_MIN = 90.0
# Short words collide by chance; every label word worth anchoring on is longer.
FUZZY_LABEL_MIN_LEN = 5


def _fuzzy_label_windows(text: str, labels: list[str]) -> list[str]:
    """Windows anchored on an OCR-damaged label.

    The exact anchor is all-or-nothing, and OCR mangles labels as readily as
    values: `Applicant: Veerix Xanvara` reads as `icant: Veerix Xanvara`, so the
    name sits in plain view with no anchor to find it by. Measured on the
    remaining name failures, roughly a quarter are of exactly this shape.

    Anchors on the most distinctive word of each label (its last), which is the
    part that carries the meaning — "name" alone is too generic to anchor on,
    "applicant" is not.
    """
    out: list[str] = []
    for label in labels:
        head = label.split()[-1]
        if len(head) < FUZZY_LABEL_MIN_LEN:
            continue
        # The delimiter is optional, matching the exact scan: OCR drops colons
        # as readily as it drops letters, and `Apphcant Zeta Reticuli` with no
        # colon is the same evidence as `Applicant: Zeta Reticuli`.
        for m in re.finditer(r"[A-Za-z]{%d,}\s*[:\-–]?\s+" % FUZZY_LABEL_MIN_LEN, text):
            word = re.match(r"[A-Za-z]+", m.group()).group()
            if word.casefold() == head.casefold():
                continue  # exact matches were already handled
            w, h = word.casefold(), head.casefold()
            if (fuzz.ratio(w, h) >= FUZZY_LABEL_MIN
                    or fuzz.partial_ratio(w, h) >= FUZZY_LABEL_PARTIAL_MIN):
                out.append(text[m.end(): m.end() + LABEL_WINDOW].split("\n", 1)[0])
    return out


def _windows(text: str, labels: list[str]) -> list[str]:
    """Text spans following each occurrence of any label, best labels first.

    String fallback, used when a page has no word geometry (e.g. OCR output
    without boxes). `_geometric_windows` is preferred whenever boxes exist.
    """
    out = []
    for label in labels:
        for m in re.finditer(rf"{re.escape(label)}\s*[:\-–]?\s*", text, re.I):
            # Stop at the newline: a value never spans lines on these forms, and
            # running past one swallows the following field's label.
            out.append(text[m.end(): m.end() + LABEL_WINDOW].split("\n", 1)[0])
    return out or _fuzzy_label_windows(text, labels)


# Geometry tolerances in PDF points. Values sit on the label's baseline to the
# right, or on the next line beneath it in roughly the same column.
_SAME_LINE_TOL = 4.0     # vertical centre distance counting as "same line"
_RIGHT_SPAN = 260.0      # how far right of a label a value may sit
_BELOW_SPAN = 26.0       # how far below (about one line height)
_COLUMN_TOL = 40.0       # horizontal drift allowed for a value below its label


def _geometric_windows(words, labels: list[str]) -> list[str]:
    """Value candidates found by box geometry rather than string distance.

    For each label match, collect the words to its right on the same line, and
    the words on the line below within the same column. This is the "bimodal
    layout mapping" idea: text plus coordinates beats text alone on forms,
    because it respects the visual structure the document actually has.
    """
    if not words:
        return []
    out: list[str] = []
    lowered = [(w, w.text.casefold().strip(" :-–")) for w in words]

    for label in labels:
        parts = label.split()
        n = len(parts)
        for i in range(len(lowered) - n + 1):
            span = lowered[i: i + n]
            if [t for _, t in span] != parts:
                continue
            anchor_first, anchor_last = span[0][0], span[-1][0]

            right = [
                w for w in words
                if abs(w.cy - anchor_last.cy) <= _SAME_LINE_TOL
                and anchor_last.x1 <= w.x0 <= anchor_last.x1 + _RIGHT_SPAN
            ]
            if right:
                out.append(" ".join(w.text for w in sorted(right, key=lambda w: w.x0)))

            below = [
                w for w in words
                if 0 < w.top - anchor_last.bottom <= _BELOW_SPAN
                and abs(w.x0 - anchor_first.x0) <= _COLUMN_TOL
            ]
            if below:
                out.append(" ".join(w.text for w in sorted(below, key=lambda w: w.x0)))
    return out


# Labels long enough that hitting one inside a value means the value ended,
# rather than a coincidence. Short ones ("fee", "name", "risk", "visa") occur
# too easily to cut on. Longest first so the alternation prefers "home world"
# over the bare "world" at the same position.
_BOUNDARY_LABELS = sorted(
    {lab for labels in LABELS.values() for lab in labels if len(lab) >= 5},
    key=len, reverse=True,
)
_NEXT_LABEL_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(lab) for lab in _BOUNDARY_LABELS) + r")\b", re.I
)


def _cut_at_next_label(window: str) -> str:
    """Truncate a window where the next field's label begins.

    A newline is the usual value terminator, but not every form puts one there.
    The registry extract states an entire record on a single line —

        Registry Name <name> Home World <world> Species Code <code>

    so anchoring on "name" yields a window running through three more fields,
    and the name pattern (which accepts 2-3 Title Case tokens) happily reads
    "<first> <last> Home". Cutting at the next known label restores the boundary
    the layout does not supply.

    Only cuts where real content precedes the label. A label sitting at the very
    start of a window means the window is mis-anchored, not that the value has
    ended — OCR on a scrambled form yields spans like
    `Purpose: 2026-03-12 Date: SPN-8219 Ip: XW-4`, where the arrival date is the
    only usable thing present and cutting at the leading `Purpose` threw the
    whole window away. Measured: that alone cost 5 arrival dates.
    """
    for m in _NEXT_LABEL_RE.finditer(window):
        if window[: m.start()].strip():
            return window[: m.start()]
    return window


def _candidate_windows(text: str, words, labels: list[str]) -> list[str]:
    """Geometry first, string proximity as a fallback."""
    return [
        _cut_at_next_label(w)
        for w in _geometric_windows(words, labels) + _windows(text, labels)
    ]


def _scan_vocabulary(text: str, vocabulary: list[str]) -> tuple[str, float]:
    """Find the vocabulary member that appears in the text.

    Exact substring match first (case-insensitive, separator-insensitive), so a
    clean text layer resolves with certainty. Falls back to fuzzy matching on
    label windows only — never fuzzy-matching the whole page, which would snap
    unrelated prose onto a vocabulary term.
    """
    folded = re.sub(r"[\s_\-]+", " ", text).casefold()
    hits = []
    for value in vocabulary:
        needle = re.sub(r"[\s_\-]+", " ", value).casefold()
        if needle and needle in folded:
            hits.append(value)
    if len(hits) == 1:
        return hits[0], 1.0
    if len(hits) > 1:
        # Ambiguous: prefer the longest (most specific) match but flag it.
        return max(hits, key=len), 0.6
    return "", 0.0


# A flag token must clear this similarity to a vocabulary entry before OCR
# damage is forgiven. Set high on purpose: `normalize_flags` deliberately drops
# unmatched parts so garbage cannot invent a disqualifying flag, and one
# invented flag flips an adjudication. Measured margin — the real damaged token
# `bechazard_red` scores 0.846 against `biohazard_red`, while unrelated form
# vocabulary on the same pages stays far below.
FUZZY_FLAG_MIN = 0.80
# A damaged token must still be about the same length as the flag it claims to
# be. `bechazard_red` and `biohazard_red` are both 13 characters; `Biometric`
# is 11 shorter than `illegible_biometrics`.
FUZZY_FLAG_LEN_SLACK = 3
# Shortest token worth testing. Every flag name is 13+ characters, so short
# tokens can only match by accident.
FUZZY_FLAG_MIN_LEN = 8


def _fuzzy_flag_tokens(text: str, vocabulary: list[str]) -> tuple[list[str], float]:
    """Recover flag names that OCR damaged past an exact-match.

    The exact `\\b<flag>\\b` scan above is the right primary rule — it cannot
    produce a false flag. But it is all-or-nothing against a corpus whose
    damaged pages routinely mangle a character or two, and the cases it drops
    are the expensive ones: a missed disqualifying flag is a false approval at
    -4. On MIB-000557 the only readable evidence is `Observes flaga:
    bechazard_red`, where the label is too damaged to anchor a window and the
    value is too damaged to match exactly.

    Only runs when the exact scan found nothing, so a clean page can never be
    overridden by a fuzzy guess.
    """
    found: dict[str, float] = {}
    for token in re.findall(rf"[A-Za-z][A-Za-z_]{{{FUZZY_FLAG_MIN_LEN - 1},}}", text):
        for flag in vocabulary:
            # Length gate first. Whole-string similarity is the right test here
            # and substring similarity is emphatically not: `snap_enum` scores
            # the ordinary form words "Biometric" and "Sponsor" at 0.90 against
            # `illegible_biometrics` and `sponsor_mismatch` because they are
            # substrings of them, and every packet contains both. Measured, that
            # invented flags on 450 of 1,000 cases and cost 21 points.
            if abs(len(token) - len(flag)) > FUZZY_FLAG_LEN_SLACK:
                continue
            score = fuzz.ratio(token.casefold(), flag.casefold()) / 100.0
            if score >= FUZZY_FLAG_MIN:
                found[flag] = max(found.get(flag, 0.0), score)
    # Weakest match sets the confidence: one wrong flag flips an adjudication.
    return sorted(found), (min(found.values()) if found else 1.0)


def _first_confident(candidates: list[tuple[str, float]]) -> tuple[str, float]:
    best = ("", 0.0)
    for value, conf in candidates:
        if value and conf > best[1]:
            best = (value, conf)
    return best


def extract_fields(text: str, policy, words=None) -> dict[str, tuple[str, float]]:
    """Extract every scored field from one packet's visible text.

    `words` carries box geometry when available; label->value pairing uses it in
    preference to string proximity.
    """
    v = policy.spec["vocab"]
    words = words or []
    out: dict[str, tuple[str, float]] = {}

    def windows(field: str) -> list[str]:
        return _candidate_windows(text, words, LABELS[field])

    # --- distinctive closed enums: whole-text scan is safe and strongest ---
    for field, vocab_key in (
        ("species_code", "species_codes"),
        ("home_world", "home_worlds"),
        ("visa_class", "visa_classes"),
    ):
        value, conf = _scan_vocabulary(text, v[vocab_key])
        if not value:
            value, conf = _first_confident(
                [snap_enum(w, v[vocab_key]) for w in windows(field)]
            )
        out[field] = (value, conf)

    # --- risk flags: union of every disqualifying/review token present ---
    flag_vocab = list(v["disqualifying_flags"]) + list(v["review_flags"])
    present = [f for f in flag_vocab if re.search(rf"\b{re.escape(f)}\b", text, re.I)]
    fuzzy_conf = 1.0
    if not present:
        present, fuzzy_conf = _fuzzy_flag_tokens(text, flag_vocab)
    if present:
        value, conf = normalize_flags("|".join(present), flag_vocab)
        # A fuzzy recovery must not report the certainty of an exact read: this
        # confidence feeds `evidence_bucket`, and overstating it hands the EV
        # layer a sharper posterior than the evidence supports.
        out["risk_flags"] = (value, round(min(conf, fuzzy_conf), 4))
    else:
        risk_windows = [
            w.strip()
            for w in windows("risk_flags")
            if len(re.sub(r"[^A-Za-z]", "", w)) >= 6
        ]
        windowed = _first_confident(
            [(w, 0.8) for w in risk_windows]
        )
        out["risk_flags"] = normalize_flags(windowed[0], flag_vocab) if windowed[0] else ("none", 0.7)

    # --- ambiguous vocabularies: label anchoring required ---
    for field, vocab_key in (
        ("fee_status", "fee_statuses"),
        ("declared_purpose", "declared_purposes"),
    ):
        value, conf = _first_confident(
            [snap_enum(w, v[vocab_key]) for w in windows(field)]
        )
        if not value:
            value, conf = _scan_vocabulary(text, v[vocab_key])
            conf *= 0.7  # unanchored match on an ambiguous vocabulary
        out[field] = (value, round(conf, 4))

    # --- identifiers ---
    out["sponsor_id"] = _first_confident(
        [normalize_id(w, "SPN", 4) for w in windows("sponsor_id")] or [("", 0.0)]
    )
    if not out["sponsor_id"][0]:
        out["sponsor_id"] = normalize_id(text, "SPN", 4)

    # --- dates ---
    out["arrival_date"] = _first_confident(
        [normalize_date(w) for w in windows("arrival_date")] or [("", 0.0)]
    )
    out["receipt_date"] = _first_confident(
        [normalize_date(w) for w in windows("receipt_date")] or [("", 0.0)]
    )

    # --- adjudicator note: the manual's rank-1 trusted evidence ---
    out["adjudicator_finding"] = _extract_finding(text)

    # --- waiver code: the policy's "visible hardship waiver" test ---
    out["waiver_code"] = _extract_waiver(text)

    # --- policy evidence documents ---
    out["diplomatic_note"] = _extract_diplomatic_note(text)
    out["biohazard_clean"] = _extract_biohazard_clean(text)
    out["revoked_sponsor_stated"] = _extract_revoked_sponsor(text)

    # --- free text ---
    closed_name_values = [
        value
        for key in (
            "species_codes",
            "home_worlds",
            "visa_classes",
            "fee_statuses",
            "declared_purposes",
        )
        for value in v.get(key, [])
    ]
    out["applicant_name"] = _extract_name(
        text, words, closed_values=closed_name_values
    )
    return out


# "Manual Adjudicator Note ... Finding: DENIED. Reason: ..." Only matches an
# explicit Finding line, so the manual's "sample denial" watermark trap — which
# is a watermark, not a finding — cannot trigger it.
_FINDING_RE = re.compile(r"Finding\s*:?\s*(APPROVED|DENIED|NEEDS[_ ]REVIEW)", re.I)
_FINDING_VALUES = ("APPROVED", "DENIED", "NEEDS_REVIEW")
_FUZZY_FINDING_LABEL_MIN = 80.0
_FUZZY_FINDING_DAMAGED_LABEL_MIN = 65.0
_FUZZY_FINDING_MIN = 84.0
_NON_FINDING_LABEL_WORDS = {"binding", "funding", "pending"}
_NEGATED_APPROVAL_RE = re.compile(
    r"\b(?:UNAPPROVED|DISAPPROVED)\b|\bNOT[\s_-]+APPROVED\b",
    re.I,
)
_RISK_DAMAGE_MARKER_RE = re.compile(
    r"[\[\{]\s*(?:RISK|FISK)\s+PANEL\b"
    r"|(?:RISK|FISK)\s+PANEL\s+"
    r"(?:MISSING|MISSI\w*|ILLEGIBLE|OBSCURED)"
    r"|BIOMETRIC\w*\s+(?:MISSING|ILLEGIBLE|OBSCURED)",
    re.I,
)


def _extract_finding(text: str) -> tuple[str, float]:
    """Decision stated on a visible adjudicator note.

    Takes the LAST match: the manual notes that a denial stamp crossed out by a
    later signed approval is not disqualifying, so a later note supersedes an
    earlier one. (Measured: training packets never carry more than one.)
    """
    matches = _FINDING_RE.findall(text)
    if not matches:
        return "", 0.0
    value = matches[-1].upper().replace(" ", "_")
    # Multiple disagreeing notes are genuine ambiguity — say so.
    distinct = {m.upper().replace(" ", "_") for m in matches}
    return value, 1.0 if len(distinct) == 1 else 0.5


def extract_fuzzy_finding(text: str) -> tuple[str, float]:
    """Recover one damaged, label-anchored adjudicator finding.

    This helper is intentionally not called by :func:`extract_fields`, because
    fuzzy decision words are rank-1 evidence and must be scoped by the caller
    to a page already typed as an adjudicator note. Exact parsing always runs
    first. Multiple distinct fuzzy decisions are ambiguous and abstain.
    """
    candidates: list[tuple[float, str]] = []
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    for index, line in enumerate(lines):
        word_matches = list(re.finditer(r"[A-Za-z_]{3,}", line))
        words = [match.group() for match in word_matches]
        anchors: list[tuple[float, int, bool]] = []
        for start, word in enumerate(words):
            delimiter_end = (
                word_matches[start + 1].start()
                if start + 1 < len(word_matches)
                else len(line)
            )
            delimiter = line[word_matches[start].end() : delimiter_end]
            anchors.append(
                (
                    fuzz.ratio(word.casefold(), "finding"),
                    start + 1,
                    bool(re.search(r"[:.]", delimiter)),
                )
            )
            if start + 1 < len(words):
                delimiter_end = (
                    word_matches[start + 2].start()
                    if start + 2 < len(word_matches)
                    else len(line)
                )
                delimiter = line[word_matches[start + 1].end() : delimiter_end]
                anchors.append(
                    (
                        fuzz.ratio(
                            (word + words[start + 1]).casefold(), "finding"
                        ),
                        start + 2,
                        bool(re.search(r"[:.]", delimiter)),
                    )
                )
        valid_anchors = [
            (score, end, delimited)
            for score, end, delimited in anchors
            if (
                score >= _FUZZY_FINDING_LABEL_MIN
                or (
                    delimited
                    and score >= _FUZZY_FINDING_DAMAGED_LABEL_MIN
                )
            )
            and words[end - 1].casefold() not in _NON_FINDING_LABEL_WORDS
        ]
        if not valid_anchors:
            continue
        _label_score, label_end, _delimited = max(valid_anchors)

        # The decision must immediately follow its damaged Finding label.
        # Searching the whole line lets ordinary prose such as "Sponsor
        # funding approved by treasury" manufacture rank-1 evidence.
        value_words = words[label_end:]
        windows = [
            " ".join(value_words[:width])
            for width in (1, 2, 3)
            if len(value_words) >= width
        ]
        # Layout OCR may put a bare decision on the line after a label-only
        # row. Do not jump to the next line when this one already has prose.
        if not value_words and index + 1 < len(lines):
            windows.append(lines[index + 1])

        for window in windows:
            if _NEGATED_APPROVAL_RE.search(window):
                continue
            compact = re.sub(r"[^A-Z]", "", window.upper())
            if len(compact) < 5:
                continue
            for value in _FINDING_VALUES:
                score = fuzz.ratio(
                    compact, re.sub(r"[^A-Z]", "", value)
                )
                if score >= _FUZZY_FINDING_MIN:
                    candidates.append((score, value))

    values = {value for _score, value in candidates}
    if len(values) != 1:
        return "", 0.0
    value = next(iter(values))
    confidence = max(
        score for score, candidate in candidates if candidate == value
    ) / 100.0
    # Exact readings are confidence 1.0. A fuzzy recovery must never tie one
    # and win merely because APPROVED sorts before DENIED.
    return value, round(min(confidence, 0.95), 4)


_REASON_FINDING_TEMPLATES = (
    (
        "APPROVED",
        "clean or exception qualified packet",
        90.0,
        ("clean", "exception", "packet"),
    ),
    (
        "NEEDS_REVIEW",
        "packet contains damaged or contradictory visible evidence",
        70.0,
        ("packet", "damaged", "contradictory", "visible", "evidence"),
    ),
)
_REASON_FINDING_MARGIN = 15.0


def extract_reason_finding(text: str) -> tuple[str, float]:
    """Recover a finding from two explicit, class-pure note reasons.

    This is a last resort for an already-typed adjudicator note after exact and
    fuzzy Finding parsing both abstain. The two fixed phrases are direct
    disposition statements, not arbitrary policy inference. A unique match
    must clear its class-specific threshold and beat the alternative by a wide
    margin; denial reasons are deliberately excluded because their free-form
    policy prose is not a bounded template.
    """
    normalized = " ".join(re.findall(r"[a-z]+", (text or "").casefold()))
    if not normalized:
        return "", 0.0
    tokens = set(normalized.split())
    scored = sorted(
        (
            (
                max(
                    fuzz.partial_ratio(template, normalized),
                    fuzz.token_set_ratio(template, normalized),
                )
                if all(anchor in tokens for anchor in required)
                else 0.0
            ),
            value,
            minimum,
        )
        for value, template, minimum, required in _REASON_FINDING_TEMPLATES
    )
    best_score, best_value, best_minimum = scored[-1]
    second_score = scored[-2][0]
    if (
        best_score < best_minimum
        or best_score - second_score < _REASON_FINDING_MARGIN
    ):
        return "", 0.0
    return best_value, round(min(best_score / 100.0, 0.9), 4)


def has_risk_damage_marker(text: str) -> bool:
    """Whether the packet explicitly says its risk evidence is unavailable."""
    return bool(_RISK_DAMAGE_MARKER_RE.search(text or ""))


# "except for DIP-1 packets with a valid diplomatic note" (FIELD_MANUAL.md).
# No public training packet carries one, so this can only fire on private data;
# requiring the document title keeps prose mentions from counting.
_DIP_NOTE_RE = re.compile(r"\bDiplomatic\s+Note\b", re.I)


def _extract_diplomatic_note(text: str) -> tuple[str, float]:
    return ("present", 1.0) if _DIP_NOTE_RE.search(text) else ("", 0.0)


# "MED-3 ... requires clean biohazard check" (FIELD_MANUAL.md). Training data
# never states a clean check explicitly — only the biohazard_red flag appears —
# but a private packet that does say so must not be denied for lacking one.
_BIO_CLEAN_RE = re.compile(
    r"biohazard[^\n]{0,40}?\b(clean|clear(?:ed)?|pass(?:ed)?|negative)\b", re.I
)


def _extract_biohazard_clean(text: str) -> tuple[str, float]:
    return ("clean", 0.9) if _BIO_CLEAN_RE.search(text) else ("", 0.0)


# "Reason: Revoked sponsor: SPN-2718." — the manual says other revoked sponsors
# may appear, so a packet that *states* a revocation must be able to act on it
# without the id being on any list. The separator is loose because OCR turns the
# colon into a period as readily as it drops it.
#
# Measured caveat, recorded so this is not mistaken for a scoring win: all eight
# training packets carrying this sentence put it on a Manual Adjudicator Note
# beside an explicit `Finding:`, so the rank-1 note terminal already decides them
# correctly and this parser changes nothing on the public set. It exists for the
# private case where a revocation is stated without a finding beside it — and
# because `rules/policy.yaml` already promises revocations are read from
# documents, which was not true until now.
# The noun is deliberately a wildcard. Over the 18 training packets carrying this
# sentence, OCR renders it `sponsor`, `sponser`, and `sponges` — the word is
# damaged as often as not, while `revoked` survived every time. Anchoring on the
# intact verb plus a well-formed id, and then requiring in `build_case` that the
# id match this packet's own sponsor, is a tighter filter than spelling the noun
# correctly ever was.
_REVOKED_SPONSOR_RE = re.compile(
    r"revoked\s+\S{4,10}?\W{0,3}\s*(SPN[\s.\-]?[0-9OIlSB]{4})", re.I
)


def _extract_revoked_sponsor(text: str) -> tuple[str, float]:
    """The sponsor id a visible revocation statement names, if any.

    Returns the id only; whether it revokes *this* packet is decided in
    `build_case`, which requires it to match the packet's own resolved sponsor.
    That match is the safety property: a stray or injected id cannot revoke a
    sponsor it does not name, and this parser can never invent one.
    """
    m = _REVOKED_SPONSOR_RE.search(text)
    if not m:
        return "", 0.0
    value, conf = normalize_id(m.group(1), "SPN", 4)
    return (value, min(conf, 0.95)) if value else ("", 0.0)


_WAIVER_RE = re.compile(r"Waiver\s*Code\s*:?\s*([A-Z0-9\-/]{2,24})", re.I)


def _extract_waiver(text: str) -> tuple[str, float]:
    """Waiver code from a fee receipt. 'N/A' means no waiver was granted."""
    m = _WAIVER_RE.search(text)
    if not m:
        return "", 0.0
    code = m[1].strip().upper()
    if code in {"N/A", "NA", "NONE", "-"}:
        return "", 1.0
    return code, 0.95


# Spaces only, never \s: a newline ends the value, and \s+ would happily run
# past it and swallow the next field's label ("Ixodane Luzarn\nSpecies").
_NAME_RE = re.compile(r"([A-Z][a-z’'\-]+(?:[ ]+[A-Z][a-z’'\-]+){1,2})")


# A visible "Manual correction:" line supersedes the form field it names.
# FIELD_MANUAL.md ranks a signed manual note FIRST in trusted evidence, above
# the intake form fields at rank 2, so where the two disagree the note wins by
# the manual's own precedence — MIB-000105 states `Applicant Qorzarn Veenax` and
# then `Manual correction: applicant is Soldane Ludane.`, and the truth label is
# the corrected name.
#
# Measured: 136 of 1,000 training packets carry one, and they correct
# fee_status, sponsor_id, applicant_name, visa_class, species_code, home_world,
# arrival_date and declared_purpose.
_CORRECTION_RE = re.compile(
    r"manual\s+correction\s*:\s*(?P<what>[a-z ]{3,20}?)\s+is\s+(?P<value>[^.\n]{1,60})",
    re.I,
)
# Which spoken field name maps to which record field. Longest first so
# "visa class" is not shadowed by a bare "visa".
_CORRECTION_FIELDS = [
    ("declared purpose", "declared_purpose"),
    ("applicant name", "applicant_name"),
    ("arrival date", "arrival_date"),
    ("species code", "species_code"),
    ("fee status", "fee_status"),
    ("home world", "home_world"),
    ("visa class", "visa_class"),
    ("sponsor id", "sponsor_id"),
    ("applicant", "applicant_name"),
    ("species", "species_code"),
    ("sponsor", "sponsor_id"),
    ("purpose", "declared_purpose"),
    ("world", "home_world"),
]
# Rank-1 evidence, but still read off a possibly-damaged page, so it reports
# just below a clean labelled read rather than at certainty.
CORRECTION_CONF = 0.95


def extract_corrections(visible_text: str, policy) -> dict[str, tuple[str, float]]:
    """Field overrides stated by visible 'Manual correction:' notes.

    The caller must pass the packet's filtered visible text, never raw PDF text
    or quarantined carriers. Keeping that trust boundary explicit is what lets
    `Manual correction: sponsor is SPN-4705` override a blank form field without
    granting the same authority to hidden text or a redacted fake answer key.

    Values are pushed through the same normalizers as ordinary extraction — a
    corrected sponsor still has to satisfy `^SPN-[0-9]{4}$`, a corrected date
    still has to parse — so a garbled correction is dropped rather than trusted
    into an invalid row.
    """
    out: dict[str, tuple[str, float]] = {}
    v = policy.spec["vocab"]
    for m in _CORRECTION_RE.finditer(visible_text):
        what = " ".join(m.group("what").split()).casefold()
        raw = m.group("value").strip()
        field = next((f for phrase, f in _CORRECTION_FIELDS if phrase in what), None)
        if not field:
            continue

        if field == "applicant_name":
            hit = _NAME_RE.search(raw)
            value, conf = (hit[1].strip(), CORRECTION_CONF) if hit else ("", 0.0)
        elif field == "sponsor_id":
            value, conf = normalize_id(raw, "SPN", 4)
        elif field == "arrival_date":
            value, conf = normalize_date(raw)
        else:
            vocab_key = {
                "species_code": "species_codes", "home_world": "home_worlds",
                "visa_class": "visa_classes", "fee_status": "fee_statuses",
                "declared_purpose": "declared_purposes",
            }[field]
            value, conf = snap_enum(raw, v[vocab_key])

        if value:
            out[field] = (value, min(conf, CORRECTION_CONF))
    return out


# The sponsor attestation letter states the applicant in prose rather than as a
# labelled field: "Sponsor SPN-6818 attests that <name> is expected on Earth for
# field repair." No label anchor exists on that page, so a labelled-field
# extractor cannot see it at all — measured, this one sentence accounts for
# roughly two thirds of the remaining recoverable applicant_name misses.
#
# Safe to match because the name is pinned on BOTH sides by fixed template text:
# nothing but the applicant can sit between "attests that" and "is expected".
# FIELD_MANUAL.md ranks a visible sponsor attestation 4th in trusted evidence,
# so this is a legitimate source, just an unlabelled one.
_ATTEST_RE = re.compile(
    r"attests?\s+that\s+"
    r"([A-Z][a-z’'\-]+(?:[ ]+[A-Z][a-z’'\-]+){1,2})"
    r"\s+is\s+expected",
    re.I | re.S,
)
# Prose is a weaker anchor than a form label — the sentence can be OCR-damaged
# anywhere along its length, not just in the value — so it reports below the
# 0.9 a labelled read gets, and only runs once labelled windows have failed.
PROSE_NAME_CONF = 0.85


# Every word appearing in any field label. `applicant_name` is the only
# open-vocabulary field, so it is the only one with no vocabulary to check a
# candidate against — and `_NAME_RE` matches 2-3 Title Case tokens, which is
# exactly the shape of a neighbouring label. When the name value is blank or
# unreadable, the window slides onto the next label and "Species Code" is
# returned as an applicant.
#
# Rejecting on the whole label string is not enough: OCR damages labels as
# readily as values, and the damaged forms — `Species Home Workt`, `Home Coda`,
# `Species Observed Match` — are not equal to any label but are just as wrong.
# Matching on any constituent word catches both.
#
# Measured on the 1,000 training labels: no true applicant name contains any of
# these words in any position, so this rejects nothing the corpus relies on. The
# name vocabulary is invented two-part alien names (`Solix Qorquell`), which do
# not collide with English form terms. A rejected candidate is not fatal either
# — the scan continues to the next window and then to the attestation sentence,
# and a blank simply widens the posterior rather than asserting a wrong name.
_LABEL_WORDS = frozenset(
    word
    for labels in LABELS.values() for label in labels
    for word in label.split()
)

# The biometric slip has two additional headings which are not scored fields
# and therefore are not in LABELS. They can still be promoted by the generic
# Title Case matcher when the applicant line is missing. Keep these words in
# the same fail-closed label-word set as the scored form labels.
_LABEL_WORDS = _LABEL_WORDS | frozenset({"observed", "match", "spectres"})


def _name_starts_with_closed_value(candidate: str, closed_values) -> bool:
    """Whether a name candidate is a closed-vocabulary value or its prefix."""
    def fold(value: str) -> str:
        return re.sub(r"[\s_\-]+", " ", str(value).casefold()).strip()

    folded_candidate = fold(candidate)
    return any(
        folded_candidate == folded_value
        or folded_candidate.startswith(folded_value + " ")
        for value in (closed_values or ())
        if (folded_value := fold(value))
    )


def _is_label_text(candidate: str) -> bool:
    """True when a name candidate is really form furniture."""
    return any(word.casefold() in _LABEL_WORDS for word in candidate.split())


def _extract_name(text: str, words=None, closed_values=None) -> tuple[str, float]:
    """Applicant name — the only genuinely open-vocabulary field.

    Anchored on a name label and constrained to Title Case runs of 2-3 tokens,
    which is the shape every observed applicant name takes. Geometric windows
    are already line-bounded; string windows are cut at the first newline so a
    value can never absorb the following label.

    Candidates that are label text or a closed-vocabulary field value are
    skipped rather than returned, and the scan continues — see `_LABEL_WORDS`.

    Falls back to the sponsor-attestation sentence when no label anchors on the
    page at all.
    """
    for window in _candidate_windows(text, words or [], LABELS["applicant_name"]):
        line = window.split("\n", 1)[0]
        if m := _NAME_RE.search(line):
            candidate = m[1].strip()
            if (
                not _is_label_text(candidate)
                and not _name_starts_with_closed_value(candidate, closed_values)
            ):
                return candidate, 0.9
    if m := _ATTEST_RE.search(text):
        return " ".join(m[1].split()), PROSE_NAME_CONF
    return "", 0.0
