"""Ordered rule cascade over resolved case fields.

The cascade assigns each case to exactly one *terminal* — a named policy
situation such as "disqualifying flag present" or "fee unknown". It deliberately
does NOT choose an adjudication label: terminals carry class posteriors fitted
from training data (mib.decide), and the label is chosen by expected value
against the evaluator's asymmetric score matrix.

Splitting it this way keeps the policy interpretable for the anti-gaming review
while still letting the decision layer exploit the -4 false-approval penalty.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "rules" / "policy.yaml"


def _norm(value) -> str:
    """Match evaluate.py:normalize — collapse whitespace, casefold."""
    return " ".join(str(value or "").strip().split()).casefold()


def parse_flags(value) -> set[str]:
    """Match evaluate.py:normalize_flags semantics for membership tests.

    'none', 'null', 'unknown' and empty all mean "no flags".
    """
    raw = _norm(value)
    if raw in {"", "none", "null", "unknown"}:
        return set()
    return {part.strip() for part in raw.split("|") if part.strip()}


@dataclass
class Case:
    """Resolved fields for one case, plus provenance the policy needs.

    `arrival_date_trusted` is False when the date could only be recovered from
    hidden text or not at all. The field manual routes that to NEEDS_REVIEW, so
    the cascade needs it separately from the value itself.
    """

    case_id: str = ""
    applicant_name: str = ""
    species_code: str = ""
    home_world: str = ""
    visa_class: str = ""
    sponsor_id: str = ""
    arrival_date: str = ""
    declared_purpose: str = ""
    risk_flags: str = "none"
    fee_status: str = ""
    # provenance / document evidence
    # Decision stated on a visible "Manual Adjudicator Note" page — the field
    # manual's highest-precedence evidence. Empty when no such note is visible.
    adjudicator_finding: str = ""
    arrival_date_trusted: bool = True
    receipt_date: str = ""
    # Raw visible waiver code (e.g. "HARDSHIP-2", "DIP-WAIVER"); validity is a
    # policy question — a DIP-typed waiver on a non-DIP visa is not a hardship
    # waiver — so the typed check lives in Policy, not here.
    waiver_code: str = ""
    has_visible_hardship_waiver: bool = False
    has_diplomatic_note: bool = False
    # Packet explicitly states a clean/negative biohazard check. Training data
    # never does; kept so a private packet that does cannot hit med3_no_check.
    has_clean_biohazard_check: bool = False
    # A visible damage placeholder says the risk panel is missing or obscured.
    # This is missing required evidence, not a clean "none" reading.
    risk_evidence_missing: bool = False
    sponsor_revoked_by_document: bool = False
    extras: dict = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: dict) -> "Case":
        known = {f for f in cls.__dataclass_fields__ if f != "extras"}
        kwargs = {k: row[k] for k in known if k in row}
        return cls(**kwargs)


class Policy:
    def __init__(self, spec: dict):
        self.spec = spec
        v = spec["vocab"]
        self.disqualifying_flags = set(v["disqualifying_flags"])
        self.review_flags = set(v["review_flags"])
        # Terminals where the manual states a requirement the packet does not
        # meet, so approval is off the table regardless of what the posterior
        # says. See the `never_approve_terminals` block in rules/policy.yaml.
        self.never_approve = set(spec.get("never_approve_terminals", []))
        self.revoked_sponsors = set(v["revoked_sponsors"])
        # Held separately from the manual's list so provenance stays visible in
        # code as well as in the memo; both sets revoke identically.
        self.inferred_revoked_sponsors = set(v.get("inferred_revoked_sponsors", []))
        self.embargoed_worlds = {_norm(w) for w in v["embargoed_worlds"]}
        self.fee_exempt_visa = {_norm(x) for x in v["fee_exempt_visa"]}
        self.transit_visa = {_norm(x) for x in v["transit_visa"]}
        self.biohazard_check_visa = {_norm(x) for x in v["biohazard_check_visa"]}
        t = spec["thresholds"]
        self.staleness_days = int(t["staleness_days"])
        self.staleness_fallback_cutoff = str(t["staleness_fallback_cutoff"])
        self.cascade = spec["cascade"]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_POLICY_PATH) -> "Policy":
        with open(path) as fh:
            return cls(yaml.safe_load(fh))

    def allowed_labels(self, terminal: str) -> tuple[str, ...]:
        """Labels the policy permits at this terminal, for `decide`."""
        if terminal in self.never_approve:
            return ("DENIED", "NEEDS_REVIEW")
        return ("APPROVED", "DENIED", "NEEDS_REVIEW")

    # --- predicates -----------------------------------------------------
    # Each returns True when the case belongs to that terminal. Names are
    # referenced by rules/policy.yaml so the ordering stays declarative.

    # A signed adjudicator note outranks every other source in the manual's
    # precedence list, so these predicates sit at the top of the cascade. They
    # only select a terminal; how much the terminal is trusted is fitted, not
    # assumed.
    def note_says_approved(self, c: Case) -> bool:
        return c.adjudicator_finding == "APPROVED"

    def note_says_denied(self, c: Case) -> bool:
        return c.adjudicator_finding == "DENIED"

    def note_says_review(self, c: Case) -> bool:
        return c.adjudicator_finding == "NEEDS_REVIEW"

    def has_disqualifying_flag(self, c: Case) -> bool:
        return bool(parse_flags(c.risk_flags) & self.disqualifying_flags)

    def is_transit_visa(self, c: Case) -> bool:
        return _norm(c.visa_class) in self.transit_visa

    def is_embargoed_dip(self, c: Case) -> bool:
        # DIP-1 from an embargoed world is genuinely mixed in truth
        # (11 APPROVED / 18 DENIED / 10 NEEDS_REVIEW), so it gets its own
        # fitted terminal instead of inheriting the blanket DIP exemption the
        # earlier build assumed ("never DENIED" only held for cases whose
        # embargo flag was readable — those are caught upstream anyway).
        # The manual's escape hatch — "except DIP-1 packets with a valid
        # diplomatic note" — is honoured; no public packet carries one.
        if _norm(c.visa_class) not in self.fee_exempt_visa:
            return False
        if c.has_diplomatic_note:
            return False
        return _norm(c.home_world) in self.embargoed_worlds

    def is_embargoed_world(self, c: Case) -> bool:
        # DIP-1 handled by is_embargoed_dip above; a note-holding DIP-1 is
        # exempt entirely.
        if _norm(c.visa_class) in self.fee_exempt_visa:
            return False
        return _norm(c.home_world) in self.embargoed_worlds

    def _waiver_is_valid(self, c: Case) -> bool:
        """A visible waiver code, typed to the visa class.

        DIP-WAIVER is the only code observed in training and it appears on
        every visa class; on a non-DIP visa it is somebody else's waiver, not
        the "visible hardship waiver" the manual requires. Cases constructed
        without a raw code (ground-truth fitting, tests) fall back to the
        boolean flag unchanged.
        """
        code = (c.waiver_code or "").strip().upper()
        if not code:
            return c.has_visible_hardship_waiver
        if code.startswith("DIP") and _norm(c.visa_class) not in self.fee_exempt_visa:
            return False
        return True

    def is_fee_unpaid(self, c: Case) -> bool:
        # "unpaid: deny unless a visible waiver applies"
        return _norm(c.fee_status) == "unpaid" and not self._waiver_is_valid(c)

    def is_revoked_sponsor(self, c: Case) -> bool:
        # DIP-1 applicants need no sponsor at all, so a revoked id is moot. The
        # inferred list is derived over non-DIP-1 packets only for the same
        # reason, so the exemption has to come first here too.
        if _norm(c.visa_class) in self.fee_exempt_visa:
            return False
        return (
            c.sponsor_id in self.revoked_sponsors
            or c.sponsor_id in self.inferred_revoked_sponsors
            or c.sponsor_revoked_by_document
        )

    def is_stale_dip(self, c: Case) -> bool:
        """A stale DIP-1 packet, split out from the general staleness terminal.

        The manual already exempts "DIP-1 packets with a valid diplomatic note",
        and `is_stale` honours that — but the note is almost never recoverable
        from a packet, so in practice every stale DIP-1 falls through to the
        general rule and gets the denial-heavy posterior fitted on the other
        visa classes. Over ground-truth fields the population separates
        completely: 32/32 non-DIP stale cases are DENIED, while the 15 DIP-1
        stale cases are 12 APPROVED / 3 NEEDS_REVIEW / **0 DENIED**.

        This is a separate fitted terminal, not a hardcoded "approve stale
        DIP-1": if a private packet carries denied stale DIP-1s, the posterior
        moves and the EV layer follows it.
        """
        if _norm(c.visa_class) not in self.fee_exempt_visa:
            return False
        return self.is_stale(c)

    def is_stale(self, c: Case) -> bool:
        # "stale if arrival date is more than 180 days before packet receipt,
        # except for DIP-1 packets with a valid diplomatic note"
        if _norm(c.visa_class) in self.fee_exempt_visa and c.has_diplomatic_note:
            return False
        if not c.arrival_date or not c.arrival_date_trusted:
            return False  # handled by is_arrival_date_untrusted
        try:
            arrival = _dt.date.fromisoformat(c.arrival_date)
        except ValueError:
            return False
        if c.receipt_date:
            try:
                receipt = _dt.date.fromisoformat(c.receipt_date)
            except ValueError:
                receipt = None
            if receipt is not None:
                return (receipt - arrival).days > self.staleness_days
        # No recoverable receipt date: fall back to the fitted cutoff.
        return c.arrival_date < self.staleness_fallback_cutoff

    def is_fee_unknown(self, c: Case) -> bool:
        return _norm(c.fee_status) == "unknown"

    def is_arrival_date_untrusted(self, c: Case) -> bool:
        # "If the arrival date is missing or appears only in hidden text,
        # mark the case NEEDS_REVIEW."
        return (not c.arrival_date) or (not c.arrival_date_trusted)

    def is_fee_waived_without_basis(self, c: Case) -> bool:
        # "waived: acceptable only for DIP-1 or a visible hardship waiver"
        if _norm(c.fee_status) != "waived":
            return False
        if _norm(c.visa_class) in self.fee_exempt_visa:
            return False
        return not self._waiver_is_valid(c)

    def has_review_flag(self, c: Case) -> bool:
        return bool(parse_flags(c.risk_flags) & self.review_flags)

    def is_risk_evidence_missing(self, c: Case) -> bool:
        return c.risk_evidence_missing

    def is_med3_no_clean_check(self, c: Case) -> bool:
        # "MED-3 ... requires clean biohazard check." No training packet ever
        # states the check result except as the biohazard_red flag (caught by
        # has_disqualifying_flag far upstream), so an otherwise-clean MED-3 is
        # a MED-3 whose required check is simply absent. Truth for that
        # population is majority-DENIED; the fitted posterior prices it.
        # Sits between review_flags and clean so it only claims cases that
        # would otherwise be approved as clean.
        if _norm(c.visa_class) not in self.biohazard_check_visa:
            return False
        return not c.has_clean_biohazard_check

    def always(self, c: Case) -> bool:
        return True

    # --- cascade --------------------------------------------------------

    def terminal(self, c: Case) -> str:
        """Return the name of the first firing terminal, with a reason trace."""
        return self.trace(c)[0]

    def trace(self, c: Case) -> tuple[str, list[str]]:
        """(terminal, list of predicates evaluated) — for explainability."""
        checked: list[str] = []
        for rule in self.cascade:
            name = rule["predicate"]
            checked.append(name)
            if getattr(self, name)(c):
                return rule["terminal"], checked
        return "clean", checked


TERMINALS = [
    "note_approved",
    "note_denied",
    "note_review",
    "disqualifying_flag",
    "transit_visa",
    "embargoed_dip",
    "embargoed_world",
    "fee_unpaid",
    "revoked_sponsor",
    "stale_dip",
    "stale_application",
    "fee_unknown",
    "arrival_date_missing",
    "fee_waived_nondip",
    "review_flags",
    "med3_no_check",
    "clean",
]
