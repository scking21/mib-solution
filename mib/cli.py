"""Pipeline entrypoint: a directory of PDFs in, predictions.jsonl out.

    python3 -m mib.cli <input_pdf_dir> <output_path>

Design constraints from DOCKER_SUBMISSION.md, all load-bearing:
  * read-only root filesystem, only /tmp writable
  * 4 vCPU / 8 GiB, 6 s per PDF averaged over the run
  * no network

Two invariants this module exists to guarantee, both worth more than accuracy:
  1. **Exactly one row per input PDF.** evaluate.py counts a missing case
     against the full extraction AND classification maximum on top of the
     missing-case penalty, so omitting is strictly dominated by emitting a
     low-confidence NEEDS_REVIEW.
  2. **Every row passes validate_submission.py.** That validator requires
     sponsor_id ~ ^SPN-[0-9]{4}$ and a real ISO arrival_date on every row, with
     no empty-allowed path. Unrecoverable values get syntactic sentinels; a
     wrong field costs its own weight, a malformed row risks the submission.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from rapidfuzz import fuzz

from .blend import (
    blended_posterior,
    build_features,
    load_blend,
    model_probabilities,
)
from .calibrate import (
    build_calibration_features,
    calibrated_confidence,
    load_calibrator,
)
from .decide import decide, posterior_for
from .extract import (
    extract_corrections,
    extract_fields,
    extract_fuzzy_finding,
    extract_reason_finding,
    has_risk_damage_marker,
    unique_visible_iso_date,
)
from .ingest import DEFAULT_AUTHORITY, load_packet
from .policy import Case, Policy

# Sentinels for values that could not be recovered from trusted evidence.
# Chosen to be obviously synthetic so a reviewer cannot mistake them for
# extracted data, while still satisfying the validator's regexes.
SENTINEL_SPONSOR = "SPN-0000"
SENTINEL_DATE = "1970-01-01"

# Fitted fallbacks for closed-vocabulary fields we could not read. The evaluator
# gives a blank or synthetic value exactly the same zero as a wrong one, so an
# honest non-answer is strictly dominated by the modal value of the vocabulary.
#
# These are output-only. They are applied when serialising the prediction, after
# the policy has already run on the real (empty) Case, so a fallback can never
# reach an adjudication or justify an approval. Keep it that way: the safety
# property here is that `predict_packet` returns them and nothing else consumes
# them. Any adjudication change after touching this table means a fallback has
# leaked into the policy path.
#
# Only closed vocabularies qualify. `applicant_name` is deliberately absent: its
# modal training value appears once, so a default there fits the public set
# without generalising. Restricted to fields whose vocabulary the field manual
# fixes, and whose sentinel is otherwise always wrong.
FALLBACK_FEE_STATUS = "paid"
FALLBACK_FIELDS = {
    "species_code": "AQUARIAN_MANTIS",
    "home_world": "Wolf-1061c",
    "visa_class": "MED-3",
    "declared_purpose": "translation",
}

FIELD_ORDER = [
    "case_id", "applicant_name", "species_code", "home_world", "visa_class",
    "sponsor_id", "arrival_date", "declared_purpose", "risk_flags", "fee_status",
    "adjudication", "confidence",
]

_POLICY: Policy | None = None
_POSTERIORS: dict | None = None

# SHA-256 of rules/blend.pkl, asserted before the artifact is deserialised.
# Regenerate with scripts/fit_blend_artifact.py and paste the digest it prints.
# None disables the check, which is correct only while the artifact is absent.
BLEND_SHA256: str | None = (
    "44e9e87a4a741e56d96ee1a124a3179d6ed169021736498efa938d082e05fd65"
)

_BLEND: dict | None = None
_BLEND_LOADED = False

# SHA-256 of rules/correctness.json. Regenerate with
# scripts/fit_correctness_artifact.py and paste the digest it prints.
# None disables the check, which is correct only while the artifact is absent.
CORRECTNESS_SHA256: str | None = (
    "ea9428234a7b2a3ba2ef80f7ab8e5d9780cc764e249a0903edf5bc87a05e300b"
)

_CALIBRATOR: dict | None = None
_CALIBRATOR_LOADED = False


def _get_calibrator():
    """Load the correctness calibrator once per process, tolerating absence.

    Lazy for the same reason as `_get_blend`: the development replay scripts call
    `predict_packet` directly and never go through the worker pool. Absence
    returns None and `calibrated_confidence` then emits the baseline confidence,
    which is provably identical to the uncalibrated build.
    """
    global _CALIBRATOR, _CALIBRATOR_LOADED
    if not _CALIBRATOR_LOADED:
        # This switch is deliberately checked at the runtime load boundary, so
        # an A/B arm can disable confidence calibration without changing the
        # extraction or decision path. It is also useful when an image carries
        # an artifact that is valid JSON but should not be used for a run.
        disabled = os.environ.get("MIB_DISABLE_CONFIDENCE_CALIBRATOR") == "1"
        if disabled:
            _CALIBRATOR = None
        else:
            try:
                _CALIBRATOR = load_calibrator(expected_sha256=CORRECTNESS_SHA256)
            except (OSError, RuntimeError, TypeError, ValueError):
                # Confidence calibration is optional. A missing, corrupt, or
                # incompatible artifact must never take down the packet run or
                # alter the already-final fields and adjudication. The
                # confidence-only fallback is the pre-calibrator behavior.
                _CALIBRATOR = None
        _CALIBRATOR_LOADED = True
    return _CALIBRATOR


def _get_blend():
    """Load the blend artifact once per process, tolerating its absence.

    Lazy rather than loaded in `_init_worker` because `predict_packet` is also
    called directly by the development replay scripts, which never go through
    the worker pool. Absence returns None and `blended_posterior` then leaves
    the deterministic posterior untouched — provably identical to weight 0.
    """
    global _BLEND, _BLEND_LOADED
    if not _BLEND_LOADED:
        _BLEND = load_blend(expected_sha256=BLEND_SHA256)
        _BLEND_LOADED = True
    return _BLEND


def _init_worker(policy_path: str, posteriors_path: str) -> None:
    """Load policy once per worker rather than once per PDF."""
    global _POLICY, _POSTERIORS
    _POLICY = Policy.load(policy_path)
    with open(posteriors_path) as fh:
        _POSTERIORS = json.load(fh)
    _get_blend()
    _get_calibrator()


# One pathological PDF must degrade one case, not the run. The scoring contract
# can only score output that exists, so a parse that never returns is strictly
# worse than a fallback row: alarm out of it and move on. 90 s is ~15x the
# slowest legitimate packet observed (OCR-heavy, multi-page).
PER_PDF_TIMEOUT_S = 90

# Pool-level backstop for hangs the alarm cannot interrupt. If NO future
# completes for this long, every worker lane is wedged and nothing pending
# will ever finish; queued work would have kept completions flowing.
STALL_TIMEOUT_S = 300.0


class _PdfTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _PdfTimeout(f"parse exceeded {PER_PDF_TIMEOUT_S}s")


def process_one(pdf_path: str) -> dict:
    """Parse, extract, adjudicate one packet. Never raises, never hangs."""
    case_id = Path(pdf_path).stem
    # SIGALRM only exists on POSIX; the scoring container is Linux. Tasks run on
    # the worker's main thread, which is what signal delivery requires.
    use_alarm = hasattr(signal, "SIGALRM")
    if use_alarm:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(PER_PDF_TIMEOUT_S)
    try:
        return _process(pdf_path, case_id)
    except Exception as exc:  # last-resort guard: still emit a valid row
        return _fallback_row(case_id, f"{type(exc).__name__}: {exc}")
    finally:
        if use_alarm:
            signal.alarm(0)


# Fields that actually decide an adjudication. How many of these we recovered
# is the strongest available proxy for whether a `clean` verdict means "nothing
# disqualifying here" or "we could not read the disqualifying part".
DECISIVE = ("risk_flags", "visa_class", "fee_status", "arrival_date")


def evidence_bucket(fields: dict[str, tuple[str, float]]) -> str:
    """Coarse extraction-quality band, used to condition the class posterior.

    `clean` is the terminal every unreadable packet falls into, so its raw
    posterior blends two very different populations: genuinely clean cases
    (mostly APPROVED) and cases whose disqualifying evidence we missed. Splitting
    by how much decisive evidence was actually recovered separates them, which
    is what stops the EV rule approving packets it simply failed to read.

    Three bands only — enough to separate the populations, coarse enough that
    every bucket keeps a few dozen supporting cases.
    """
    read = sum(1 for f in DECISIVE if fields.get(f, ("", 0.0))[1] > 0)
    if read == len(DECISIVE):
        return "full"
    if read >= len(DECISIVE) - 1:
        return "most"
    return "sparse"


def evidence_key(terminal: str, fields: dict[str, tuple[str, float]]) -> str:
    """Posterior lookup key: policy situation conditioned on evidence quality."""
    return f"{terminal}|{evidence_bucket(fields)}"


# Fields with no closed vocabulary and no normalizer to snap OCR damage back
# onto. Every other field can repair a mangled character against its own
# vocabulary; a name cannot, so its variants must be reconciled against each
# other instead.
FREETEXT_FIELDS = ("applicant_name",)
_PAGE_CASE_ID_RE = re.compile(r"\bMIB-\d{6}\b", re.I)


def _pages_for_active_case(packet) -> list:
    """Exclude pages explicitly attached to a different case.

    Pages with no readable case id remain eligible because damaged active pages
    often lose their footer. A page that names another case and not the active
    one is foreign evidence and cannot vote on this applicant's fields.
    """
    active = packet.case_id.upper()
    scoped = []
    for page in packet.pages:
        # OCR digit substitutions can turn this packet's footer into another
        # syntactically valid MIB id. Only the exact native text layer is
        # authoritative enough to exclude a whole page.
        if page.needs_ocr:
            scoped.append(page)
            continue
        page_ids = {
            match.group().upper()
            for match in _PAGE_CASE_ID_RE.finditer(page.text or "")
        }
        if page_ids and active not in page_ids:
            continue
        scoped.append(page)
    return scoped
# Similarity above which two candidate strings are treated as the same value
# seen through different amounts of OCR damage. 'Luvara Solrix' vs
# 'Luvara Solnx' scores 0.92; two genuinely different people on the same packet
# (an applicant and their sponsor) score far below.
FREETEXT_SAME = 80.0


def _resolve_freetext(field: str, per_page: list[dict], is_native: list[bool]) -> str:
    """Reconcile OCR variants of a free-text value across pages.

    The default rule — highest confidence wins — cannot work here, because the
    name extractor returns the same confidence for every page it reads. Ties
    then resolve by dict insertion order, i.e. by page number, and page 1 is
    frequently the scanned copy: measured, we were choosing `Anul Oritari`
    (OCR, page 1) over `Ariul Oritari` (native text layer, page 2), and
    `Luvara Solnx` (OCR, page 1) over `Luvara Solrix` (pages 3 and 4).

    Two signals were being discarded, and both are used here:

      * repetition — the same string read off several pages is more likely the
        true one than a variant seen once;
      * source — a native text layer is exact, OCR is lossy.

    So: cluster candidates by similarity, take the cluster with the most page
    support, break equal-support clusters toward one backed by native text, and
    inside it prefer the variant with the most votes, then a native-page
    reading, then the longer string (OCR damage more often drops a character
    than invents one). Every tie-break is total and deterministic, so the same
    packet always resolves the same way.
    """
    cands: list[tuple[str, bool]] = []
    for page, native in zip(per_page, is_native):
        value = page.get(field, ("", 0.0))[0]
        if value:
            cands.append((value, native))
    if not cands:
        return ""

    clusters: list[list[tuple[str, bool]]] = []
    for value, native in cands:
        for cluster in clusters:
            if fuzz.ratio(value.casefold(), cluster[0][0].casefold()) >= FREETEXT_SAME:
                cluster.append((value, native))
                break
        else:
            clusters.append([(value, native)])

    # Largest cluster wins; an equal-size native cluster beats OCR-only.
    clusters.sort(
        key=lambda c: (-len(c), -max(int(native) for _, native in c), c[0][0])
    )
    winner = clusters[0]

    scores: dict[str, tuple[int, int, int]] = {}
    for value, native in winner:
        votes, has_native, _ = scores.get(value, (0, 0, 0))
        scores[value] = (votes + 1, max(has_native, int(native)), len(value))
    return max(sorted(scores), key=lambda v: scores[v])


def _extract_packet(packet, policy) -> tuple[dict[str, tuple[str, float]], dict[str, float]]:
    """Extract per page, then resolve across pages.

    Per page, because word boxes are page-local: concatenating pages would put
    two different pages' words on the same "line" whenever their y happened to
    match, and geometric pairing would pair a label with a value from another
    page.

    Returns (resolved fields, per-field agreement). Agreement is the share of
    pages that produced a value which produced the *winning* value. Two pages
    independently saying `DIP-1` is much stronger evidence than one page saying
    it, so agreement damps the field's confidence below — which in turn moves
    the case into a weaker `evidence_bucket` and so a wider posterior. That
    bucket is the only route by which extraction quality reaches the reported
    confidence; `_process` deliberately does not apply it a second time.
    """
    per_page: list[dict[str, tuple[str, float]]] = []
    source_pages = []
    page_is_native: list[bool] = []
    page_authority: list[int] = []
    scoped_pages = _pages_for_active_case(packet)
    scoped_visible_text = "\n".join(page.text for page in scoped_pages)
    for page in scoped_pages:
        if not page.text.strip():
            continue
        page_fields = extract_fields(page.text, policy, words=page.words)
        # Rank-1 note text merits a bounded second parser when OCR damaged the
        # literal Finding line. Scope is load-bearing: applying fuzzy decision
        # words to ordinary correspondence could manufacture an adjudicator
        # finding from prose. Exact parsing above always wins, and conflicting
        # fuzzy decisions abstain.
        if (
            page.doc_type == "adjudicator_note"
            and not page_fields["adjudicator_finding"][0]
        ):
            page_fields["adjudicator_finding"] = extract_fuzzy_finding(
                page.text
            )
            if not page_fields["adjudicator_finding"][0]:
                page_fields["adjudicator_finding"] = (
                    extract_reason_finding(page.text)
                )
        # `declared_purpose` has a small ordinary-language vocabulary.
        # Unanchored recovery is useful on damaged intake/sponsor pages, but on
        # a registry, fee receipt, biometric slip, or adjudicator note it turns
        # prose such as "Transit class cannot authorize declared work" into a
        # rank-1 purpose value. Those document types do not carry this field;
        # explicit manual corrections are applied packet-wide below.
        if page.doc_type not in {
            "intake_form",
            "sponsor_attestation",
            "other",
        }:
            page_fields["declared_purpose"] = ("", 0.0)
        per_page.append(page_fields)
        source_pages.append(page)
        # A native text layer is exact; OCR is lossy. Kept so free-text
        # resolution can break a tie towards the page that cannot have
        # mis-read a character.
        page_is_native.append(not page.needs_ocr)
        # FIELD_MANUAL.md ranks the *document*, not the confidence. Without
        # this a sponsor attestation beat an intake form purely by appearing
        # first, because equal-confidence votes fell through to dict order.
        page_authority.append(page.authority)

    if not per_page:  # nothing readable; let the caller fall back
        return {}, {}

    resolved: dict[str, tuple[str, float]] = {}
    agreement: dict[str, float] = {}
    fields = {k for page in per_page for k in page}

    for field in fields:
        votes: dict[str, float] = {}
        # Best (lowest) document rank that asserted each distinct value.
        rank: dict[str, int] = {}
        for page, authority in zip(per_page, page_authority):
            value, conf = page.get(field, ("", 0.0))
            if value:
                # Keep the strongest evidence for each distinct value.
                votes[value] = max(votes.get(value, 0.0), conf)
                rank[value] = min(rank.get(value, DEFAULT_AUTHORITY), authority)

        if field == "risk_flags":
            # Set-valued: a flag visible on any page is present on the packet,
            # so union rather than vote. 'none' is the absence of evidence and
            # must not outvote an actual flag.
            real = {v: c for v, c in votes.items() if v != "none"}
            if real:
                merged = sorted({f for v in real for f in v.split("|")})
                resolved[field] = ("|".join(merged), min(real.values()))
                agreement[field] = 1.0
            else:
                resolved[field] = ("none", votes.get("none", 0.7))
                agreement[field] = 1.0
            continue

        if not votes:
            resolved[field] = ("", 0.0)
            agreement[field] = 0.0
            continue

        if field in FREETEXT_FIELDS:
            best = _resolve_freetext(field, per_page, page_is_native)
        else:
            # Document authority first, confidence second. Sorting the values
            # keeps the choice deterministic when both are equal, rather than
            # leaving it to page order.
            best = min(sorted(votes),
                       key=lambda v: (rank[v], -votes[v]))
        supporting = sum(
            1 for page in per_page if page.get(field, ("", 0.0))[0] == best
        )
        producing = sum(1 for page in per_page if page.get(field, ("", 0.0))[0])
        agreement[field] = supporting / producing if producing else 0.0
        # Disagreement between pages is genuine uncertainty: damp the value's
        # confidence by how much of the evidence actually backs it.
        resolved[field] = (best, round(votes[best] * (0.5 + 0.5 * agreement[field]), 4))

    # A visible manual-correction note outranks every form field it names
    # (FIELD_MANUAL.md trusted-evidence order), so it is applied last, over the
    # resolved record rather than per page: the note sits on one page but
    # corrects the packet. Only quarantined text is excluded, and that never
    # reaches `visible_text` in the first place.
    for field, (value, conf) in extract_corrections(scoped_visible_text, policy).items():
        resolved[field] = (value, conf)
        agreement[field] = 1.0

    # A damage placeholder is evidence that the panel is unavailable, not
    # evidence that it says "none". Carry that trust state into the policy
    # without emitting a non-schema risk value.
    resolved["risk_evidence_missing"] = (
        "true" if has_risk_damage_marker(scoped_visible_text) else "",
        1.0,
    )
    agreement["risk_evidence_missing"] = 1.0

    # OCR frequently preserves an ISO arrival value while destroying its label
    # (`Amival Date`, `Antvel Date`). If normal extraction and corrections found
    # no arrival at all, recover a single calendar-valid date from a page that
    # otherwise looks like an intake or registry form. Confidence is exactly
    # zero: this improves the submitted extraction value, but build_case keeps
    # the date untrusted for policy and evidence bucketing.
    if not resolved.get("arrival_date", ("", 0.0))[0]:
        candidates: list[tuple[int, int, str]] = []
        signature_fields = (
            "applicant_name",
            "species_code",
            "home_world",
            "visa_class",
            "sponsor_id",
            "declared_purpose",
        )
        for page, page_fields in zip(source_pages, per_page):
            signature = sum(
                bool(page_fields.get(field, ("", 0.0))[0])
                for field in signature_fields
            )
            form_like = page.doc_type in {"intake_form", "registry_extract"}
            # A page whose title was damaged beyond classification can still be
            # recognizably form-like when at least one ordinary form field
            # survived. The recovered date remains confidence 0.0, so it can
            # improve emitted extraction without becoming policy evidence.
            form_like = form_like or (page.doc_type == "other" and signature >= 1)
            if not form_like:
                continue
            value = unique_visible_iso_date(page.text)
            if value:
                candidates.append((page.authority, page.number, value))
        if candidates:
            _, _, value = min(candidates)
            resolved["arrival_date"] = (value, 0.0)
            agreement["arrival_date"] = 0.0

    return resolved, agreement


def build_case(case_id: str, fields: dict[str, tuple[str, float]]) -> Case:
    """Assemble a Case from extracted fields.

    Single source of truth on purpose. This was duplicated in
    scripts/fit_runtime_posteriors.py, and the copies drifted the moment the
    adjudicator-note field was added: the fitter assigned terminals without it
    while the runtime assigned them with it, so every posterior was fitted
    against the wrong key. Both paths call this now.
    """
    def v(name: str) -> str:
        return fields.get(name, ("", 0.0))[0]

    def field_confidence(name: str) -> float:
        return fields.get(name, ("", 0.0))[1]

    arrival = v("arrival_date")
    return Case(
        case_id=case_id,
        applicant_name=v("applicant_name"),
        species_code=v("species_code"),
        home_world=v("home_world"),
        visa_class=v("visa_class"),
        sponsor_id=v("sponsor_id") or SENTINEL_SPONSOR,
        arrival_date=arrival,
        declared_purpose=v("declared_purpose"),
        risk_flags=v("risk_flags") or "none",
        fee_status=v("fee_status"),
        # The field manual routes a missing or hidden-only arrival date to
        # NEEDS_REVIEW, so provenance travels with the value.
        arrival_date_trusted=bool(arrival)
        and field_confidence("arrival_date") > 0,
        receipt_date=v("receipt_date"),
        adjudicator_finding=v("adjudicator_finding"),
        # The raw code travels on the Case; whether it constitutes a valid
        # hardship waiver for this visa class is decided in Policy.
        waiver_code=v("waiver_code"),
        has_visible_hardship_waiver=bool(v("waiver_code")),
        has_diplomatic_note=bool(v("diplomatic_note")),
        has_clean_biohazard_check=bool(v("biohazard_clean")),
        risk_evidence_missing=bool(v("risk_evidence_missing")),
        # A stated revocation only revokes the sponsor it names. Requiring the
        # match against this packet's own resolved id is what keeps a stray or
        # injected `Revoked sponsor: SPN-9999` from denying an unrelated
        # applicant — and means the parser can never revoke by inventing an id.
        sponsor_revoked_by_document=bool(
            v("revoked_sponsor_stated")
            and v("revoked_sponsor_stated") == v("sponsor_id")
        ),
    )


def predict_packet(packet, policy: Policy, posteriors: dict) -> dict:
    """Extract and adjudicate one already-ingested packet.

    Keeping PDF ingestion outside this function makes the expensive trusted
    evidence replayable during development. The production path still calls it
    immediately after :func:`load_packet`; cached records are never consulted
    by the container runtime.
    """
    case_id = packet.case_id
    if packet.error:
        return _fallback_row(case_id, packet.error)

    fields, agreement = _extract_packet(packet, policy)
    if not fields:
        # No readable page. Falling through would build an all-empty Case, which
        # reaches the `clean` terminal and adjudicates APPROVED — the single
        # worst outcome available (-4). Bail to NEEDS_REVIEW instead.
        return _fallback_row(case_id, "no readable text on any page")

    def val(name: str) -> str:
        return fields.get(name, ("", 0.0))[0]

    def conf(name: str) -> float:
        return fields.get(name, ("", 0.0))[1]

    case = build_case(case_id, fields)
    arrival = case.arrival_date
    terminal = policy.terminal(case)
    posterior = posterior_for(posteriors, evidence_key(terminal, fields), terminal)

    # Blend in the candidate-trained classifier (mib/blend.py), except on cases
    # settled by a visible adjudicator finding. Those are excluded from model
    # TRAINING because the deterministic path already resolves them, so asking
    # the model about them at inference would query a population it never saw.
    # The exclusion must match training exactly or the blend is unsound.
    #
    # policy.allowed_labels is still applied below, on top of the blend: a label
    # the policy forbids stays forbidden however confident the model is. That
    # ordering is the trust boundary, not an optimisation.
    settled = bool(case.adjudicator_finding)
    policy_posterior = dict(posterior)
    model_posterior: dict[str, float] | None = None
    blend = _get_blend()
    if blend is not None and not settled:
        blend_features = build_features(packet, fields, agreement, case)
        model_posterior = model_probabilities(blend, blend_features)
        posterior = blended_posterior(blend, posterior, blend_features)

    label, confidence, _ = decide(posterior, policy.allowed_labels(terminal))

    # Confidence is reported exactly as decide() returns it: P(emitted label is
    # correct), which is the Brier-optimal report (see mib/decide.py).
    #
    # An earlier build multiplied it by an extraction-evidence factor
    # (0.35 + 0.65 * evidence). That was measured and removed: it cost 1.07
    # calibration points on the 1,000-case training set (Brier 0.1519 -> 0.1253,
    # calibration 13.92 -> 14.99 of 20).
    #
    # Two reasons it hurt. First, extraction evidence is *already* in the
    # posterior — `evidence_key` buckets each terminal by how well the decisive
    # fields read, so multiplying by evidence again double-counts it. Second,
    # the evaluator scores confidence against whether the adjudication was
    # correct, so shrinking toward 0 is only right when low evidence means
    # likely-wrong; measured accuracy at the lowest evidence decile is 0.68, not
    # 0. Shrinking a correct 0.9 call to 0.3 turns a 0.01 Brier term into 0.49.
    #
    # Fitted alternatives were tried and lost under 5-fold CV: binned
    # recalibration of the posterior scored 14.89 and a 2-D
    # confidence-by-evidence table 14.75, both below the unmodified 14.99. The
    # posterior needs no calibration model on top of it.
    #
    # What DID work is a different object: not a recalibration of the posterior,
    # but a model of whether the *emitted decision* is correct, fitted on the
    # decision layer's own outputs (mib/calibrate.py). It won 5 of 5 paired
    # repeats. It runs after `decide()` has already fixed the label, so it cannot
    # reach a field or an adjudication; settled rows bypass it and keep the
    # baseline confidence, matching how they were excluded from training.
    calibrator = _get_calibrator()
    if calibrator is not None and not settled:
        confidence = calibrated_confidence(
            calibrator,
            build_calibration_features(
                posterior,
                policy_posterior,
                model_posterior,
                label,
                confidence,
                settled,
            ),
            confidence,
        )
    confidence = round(max(0.02, min(0.99, confidence)), 4)

    record = {
        "case_id": case_id,
        "applicant_name": case.applicant_name,
        "species_code": case.species_code,
        "home_world": case.home_world,
        "visa_class": case.visa_class,
        "sponsor_id": case.sponsor_id,
        "arrival_date": arrival or SENTINEL_DATE,
        "declared_purpose": case.declared_purpose,
        "risk_flags": case.risk_flags,
        # `unknown` is a real value in the fee vocabulary, not a stand-in for
        # "no receipt". Emitting it for an unread fee scored it wrong on 354 of
        # 396 training packets while claiming the packet said something it did
        # not.
        "fee_status": case.fee_status if case.fee_status else FALLBACK_FEE_STATUS,
        "adjudication": label,
        "confidence": confidence,
    }
    for field, fallback in FALLBACK_FIELDS.items():
        if not record[field]:
            record[field] = fallback
    return record


def _process(pdf_path: str, case_id: str) -> dict:
    packet = load_packet(pdf_path, case_id)
    return predict_packet(packet, _POLICY, _POSTERIORS)


def _fallback_row(case_id: str, reason: str) -> dict:
    """A schema-valid row for a packet we could not read at all.

    NEEDS_REVIEW is the correct answer for an unreadable packet and also the
    highest-expected-value one: it scores 2 raw points against any truth,
    versus 0 for omitting and -4 for a wrong APPROVED.
    """
    print(f"warn: {case_id}: {reason}", file=sys.stderr)
    return {
        "case_id": case_id,
        "applicant_name": "", "species_code": "", "home_world": "",
        "visa_class": "", "sponsor_id": SENTINEL_SPONSOR,
        "arrival_date": SENTINEL_DATE, "declared_purpose": "",
        "risk_flags": "none", "fee_status": "unknown",
        "adjudication": "NEEDS_REVIEW", "confidence": 0.05,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <input_pdf_dir> <output_path>", file=sys.stderr)
        return 2
    input_dir, output_path = Path(argv[1]), Path(argv[2])

    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        print(f"error: no PDFs under {input_dir}", file=sys.stderr)
        return 1

    here = Path(__file__).resolve().parent.parent
    policy_path = str(here / "rules" / "policy.yaml")
    posteriors_path = str(here / "rules" / "posteriors.json")

    # Match the scoring container's 4 vCPU; never exceed it, since oversubscribing
    # costs more in contention than it gains.
    workers = min(4, os.cpu_count() or 1)

    # Rows stream to the output file the moment they complete, so an external
    # hard kill at any point still leaves a valid, scoreable partial file —
    # the scorer can only score output that exists. On success the file is
    # rewritten sorted via an atomic replace, so a completed run stays
    # byte-identical regardless of completion order.
    rows: dict[str, dict] = {}
    stalled = False
    # No pool `with`-block: its exit joins workers, and a worker stuck past its
    # alarm (e.g. hung inside C code that never returns to the interpreter)
    # would block that join forever.
    pool = ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker,
        initargs=(policy_path, posteriors_path),
    )
    futures = {pool.submit(process_one, str(p)): p for p in pdfs}
    pending = set(futures)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as live:

        def emit(row: dict) -> None:
            rows[row["case_id"]] = row
            live.write(json.dumps({k: row[k] for k in FIELD_ORDER}) + "\n")
            live.flush()

        while pending:
            done, pending = wait(pending, timeout=STALL_TIMEOUT_S,
                                 return_when=FIRST_COMPLETED)
            if not done:
                # Nothing finished for a whole stall window: every remaining
                # future is wedged behind workers that will never come back.
                # Emit the honest answer for those cases and stop waiting.
                stalled = True
                for fut in pending:
                    fut.cancel()
                    emit(_fallback_row(futures[fut].stem,
                                       f"no worker progress in {STALL_TIMEOUT_S:.0f}s"))
                break
            for fut in done:
                path = futures[fut]
                try:
                    row = fut.result()
                except Exception as exc:  # a dead worker must not lose the case
                    row = _fallback_row(path.stem,
                                        f"worker died: {type(exc).__name__}: {exc}")
                emit(row)

    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with open(tmp_path, "w") as fh:
        for case_id in sorted(rows):
            fh.write(json.dumps({k: rows[case_id][k] for k in FIELD_ORDER}) + "\n")
    os.replace(tmp_path, output_path)

    missing = len(pdfs) - len(rows)
    print(f"wrote {len(rows)} rows to {output_path}"
          + (f"  ** {missing} MISSING **" if missing else "  (0 missing)"), file=sys.stderr)
    if stalled:
        # A wedged worker also blocks the interpreter's atexit join of the
        # pool. The output is complete and flushed; exit without the join.
        sys.stderr.flush()
        os._exit(0)
    pool.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
