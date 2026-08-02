"""Golden tests for the normalizers and the EV decision rule.

These are the regressions that cost points silently: a date format that starts
returning '' scores zero on a 4-point field across 5,000 cases without raising
anything, and a decision-rule sign error walks into the -4 bucket.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mib.decide import decide, expected_points
from mib.extract import _extract_name, unique_visible_iso_date
from mib.normalize import normalize_date, normalize_flags, normalize_id, snap_enum

SPECIES = ["ALPHA_DRACONIAN", "ANDROMEDAN", "AQUARIAN_MANTIS", "ARCTURIAN",
           "CENTAURI_SYNTH", "JOVIAN_GASFORM", "KAIJU_MICRO", "LUNA_SECURID",
           "ORION_GRAYS", "SIRIUS_AVIAN", "TRIANGULAN", "VENUSIAN_MYCELIAL"]
FLAGS = ["memory_tampering", "planetary_embargo", "active_warrant", "biohazard_red",
         "identity_conflict", "sponsor_mismatch", "illegible_biometrics", "rescinded_denial"]


class SnapEnumTests(unittest.TestCase):
    def test_exact_and_separator_variants_are_certain(self):
        for raw in ("ORION_GRAYS", "orion grays", "Orion-Grays", "  ORION   GRAYS  "):
            value, conf = snap_enum(raw, SPECIES)
            self.assertEqual(value, "ORION_GRAYS", raw)
            self.assertEqual(conf, 1.0, raw)

    def test_ocr_damage_still_resolves(self):
        for raw in ("0RION_GRAYS", "ORION_GRAY5", "ORl0N GRAYS"):
            value, _ = snap_enum(raw, SPECIES)
            self.assertEqual(value, "ORION_GRAYS", raw)

    def test_unmatchable_input_returns_empty_not_a_guess(self):
        # Must not silently snap to the nearest of 12 — an invented species
        # code scores zero and can also flip an adjudication.
        for raw in ("", "   ", "XYZZY QUUX PLOVER"):
            self.assertEqual(snap_enum(raw, SPECIES), ("", 0.0), raw)


class DateTests(unittest.TestCase):
    def test_iso_is_passed_through(self):
        self.assertEqual(normalize_date("2026-04-17"), ("2026-04-17", 1.0))

    def test_textual_months_both_orders(self):
        self.assertEqual(normalize_date("17 April 2026")[0], "2026-04-17")
        self.assertEqual(normalize_date("April 17, 2026")[0], "2026-04-17")
        self.assertEqual(normalize_date("Apr 17 2026")[0], "2026-04-17")

    def test_unambiguous_numeric_resolves_regardless_of_order(self):
        self.assertEqual(normalize_date("17/04/2026")[0], "2026-04-17")
        self.assertEqual(normalize_date("04/17/2026")[0], "2026-04-17")

    def test_ambiguous_numeric_is_flagged_by_low_confidence(self):
        value, conf = normalize_date("04/05/2026")
        self.assertEqual(value, "2026-04-05")
        self.assertLess(conf, 0.7, "ambiguous date must advertise its ambiguity")

    def test_two_digit_years_pivot_at_50(self):
        self.assertEqual(normalize_date("17/04/26")[0], "2026-04-17")
        self.assertEqual(normalize_date("17/04/99")[0], "1999-04-17")

    def test_garbage_never_raises_and_returns_empty(self):
        for raw in ("", "no date here", "2026-13-45", "99/99/9999"):
            self.assertEqual(normalize_date(raw), ("", 0.0), raw)

    def test_one_visible_iso_date_can_be_recovered_without_its_label(self):
        self.assertEqual(
            unique_visible_iso_date("Antvel Date 2026-03-15"),
            "2026-03-15",
        )

    def test_visible_iso_recovery_refuses_multiple_or_invalid_dates(self):
        self.assertEqual(
            unique_visible_iso_date("2026-03-15 versus 2026-04-15"),
            "",
        )
        self.assertEqual(unique_visible_iso_date("2026-99-99"), "")


class FlagTests(unittest.TestCase):
    def test_none_synonyms_collapse(self):
        for raw in ("", "none", "NONE", "null", "unknown"):
            self.assertEqual(normalize_flags(raw, FLAGS), ("none", 1.0), raw)

    def test_output_is_sorted_and_deduplicated(self):
        value, _ = normalize_flags("sponsor_mismatch|active_warrant|sponsor_mismatch", FLAGS)
        self.assertEqual(value, "active_warrant|sponsor_mismatch")

    def test_confidence_is_the_weakest_part(self):
        _, conf = normalize_flags("active_warrant|act1ve_warrent", FLAGS)
        self.assertLess(conf, 1.0)

    def test_unresolvable_parts_are_dropped_not_invented(self):
        value, _ = normalize_flags("active_warrant|zzzzzzzzz", FLAGS)
        self.assertEqual(value, "active_warrant")

    def test_short_label_window_cannot_invent_a_long_flag(self):
        from mib.extract import extract_fields
        from mib.policy import Policy

        value, _ = extract_fields(
            "Review-only risk flag i i", Policy.load()
        )["risk_flags"]

        self.assertEqual(value, "none")

    def test_explicit_risk_damage_markers_are_not_clean_evidence(self):
        from mib.extract import has_risk_damage_marker

        for text in (
            "Observed flags: [RISK PANEL MISSING]",
            "Observed flags: [RISK PANEL MISSING}",
            "Observed flags: [FISK PANEL = ING]",
            "Biometrics obscured",
        ):
            with self.subTest(text=text):
                self.assertTrue(has_risk_damage_marker(text))
        self.assertFalse(has_risk_damage_marker("Observed flags: none"))


class IdTests(unittest.TestCase):
    def test_clean_id(self):
        self.assertEqual(normalize_id("Sponsor: SPN-1042", "SPN", 4), ("SPN-1042", 1.0))

    def test_digit_lookalikes_are_repaired_with_reduced_confidence(self):
        value, conf = normalize_id("SPN 1O42", "SPN", 4)
        self.assertEqual(value, "SPN-1042")
        self.assertLess(conf, 1.0)

    def test_case_id_shape(self):
        self.assertEqual(normalize_id("case MIB-000390 refers", "MIB", 6)[0], "MIB-000390")

    def test_wrong_length_is_rejected(self):
        self.assertEqual(normalize_id("SPN-104", "SPN", 4), ("", 0.0))
        self.assertEqual(normalize_id("no sponsor", "SPN", 4), ("", 0.0))


class DecisionRuleTests(unittest.TestCase):
    """The scoring matrix is asymmetric; these pin the resulting boundaries."""

    def test_confident_cases_take_the_obvious_label(self):
        self.assertEqual(decide({"APPROVED": .95, "DENIED": .03, "NEEDS_REVIEW": .02})[0], "APPROVED")
        self.assertEqual(decide({"APPROVED": .03, "DENIED": .95, "NEEDS_REVIEW": .02})[0], "DENIED")

    def test_near_tie_between_approve_and_deny_flips_to_denied(self):
        # p=.45 q=.40 r=.15 -> EV: A 2.15, D 3.35, R 2.90.
        # Argmax picks APPROVED; the -4 penalty makes DENIED the better bet.
        # This flip, not the NEEDS_REVIEW hedge, is the rule's main effect.
        posterior = {"APPROVED": .45, "DENIED": .40, "NEEDS_REVIEW": .15}
        self.assertEqual(max(posterior, key=posterior.get), "APPROVED")
        self.assertEqual(decide(posterior)[0], "DENIED")

    def test_spread_out_posterior_hedges_to_review(self):
        # p=.40 q=.30 r=.30 -> EV: A 2.30, D 2.70, R 3.80.
        # Argmax picks APPROVED; the hedge is worth more than either bet.
        posterior = {"APPROVED": .40, "DENIED": .30, "NEEDS_REVIEW": .30}
        self.assertEqual(max(posterior, key=posterior.get), "APPROVED")
        self.assertEqual(decide(posterior)[0], "NEEDS_REVIEW")

    def test_denied_is_preferred_before_parity(self):
        # DENIED beats APPROVED once q > (2/3)p, not at q > p.
        _, _, evs = decide({"APPROVED": .55, "DENIED": .40, "NEEDS_REVIEW": .05})
        self.assertGreater(evs["DENIED"], evs["APPROVED"])

    def test_confidence_is_probability_of_being_correct(self):
        posterior = {"APPROVED": .95, "DENIED": .03, "NEEDS_REVIEW": .02}
        label, conf, _ = decide(posterior)
        self.assertAlmostEqual(conf, posterior[label])

    def test_expected_points_match_the_evaluator_matrix(self):
        certain_denied = {"APPROVED": 0.0, "DENIED": 1.0, "NEEDS_REVIEW": 0.0}
        self.assertEqual(expected_points(certain_denied, "APPROVED"), -4.0)
        self.assertEqual(expected_points(certain_denied, "DENIED"), 8.0)
        self.assertEqual(expected_points(certain_denied, "NEEDS_REVIEW"), 2.0)


class AdjudicatorNoteTests(unittest.TestCase):
    """The field manual's rank-1 evidence, and the wiring that carries it.

    These exist because the note field was added to the runtime's Case but not
    to the fitter's duplicate copy, so posteriors were fitted against terminals
    the runtime never produced. CV read 55.40 while the live run scored 49.34.
    """

    def setUp(self):
        from mib.policy import Policy
        self.policy = Policy.load()

    def test_finding_is_extracted_from_a_note(self):
        from mib.extract import _extract_finding
        text = "Manual Adjudicator Note\nFinding: DENIED. Reason: Disqualifying risk flag."
        self.assertEqual(_extract_finding(text), ("DENIED", 1.0))

    def test_a_later_note_supersedes_an_earlier_one(self):
        from mib.extract import _extract_finding
        # The manual: a denial crossed out by a later signed approval is not
        # automatically disqualifying. Last note wins, with reduced confidence
        # because the packet contradicts itself.
        value, conf = _extract_finding("Finding: DENIED. Reason: x\nFinding: APPROVED. Reason: y")
        self.assertEqual(value, "APPROVED")
        self.assertLess(conf, 1.0)

    def test_a_sample_denial_watermark_is_not_a_finding(self):
        from mib.extract import _extract_finding
        self.assertEqual(_extract_finding("SAMPLE DENIAL\nDENIED watermark"), ("", 0.0))

    def test_fuzzy_finding_repairs_label_anchored_ocr_damage(self):
        from mib.extract import extract_fuzzy_finding

        for text, expected in (
            ("Finding: APPROVFD", "APPROVED"),
            ("Finding: NEEOS_REVIEW", "NEEDS_REVIEW"),
            ("mending: DENIED", "DENIED"),
        ):
            with self.subTest(text=text):
                value, confidence = extract_fuzzy_finding(text)
                self.assertEqual(value, expected)
                self.assertGreaterEqual(confidence, 0.84)

    def test_fuzzy_finding_abstains_without_label_or_on_conflict(self):
        from mib.extract import extract_fuzzy_finding

        for text in (
            "SAMPLE DENIAL\nDENIED watermark",
            "Sponsor funding approved by treasury",
            "Finding: UNAPPROVED",
            "Finding: NOT APPROVED",
            "Finding: DISAPPROVED",
        ):
            with self.subTest(text=text):
                self.assertEqual(extract_fuzzy_finding(text), ("", 0.0))
        self.assertEqual(
            extract_fuzzy_finding(
                "Finding: APPROVFD\nFinding: NEEOS_REVIEW"
            ),
            ("", 0.0),
        )

    def test_reason_finding_recovers_only_bounded_disposition_templates(self):
        from mib.extract import extract_reason_finding

        cases = {
            "Reason: Clean or exception-qualified packet.": "APPROVED",
            "Clean cr exception-quelified packet.": "APPROVED",
            (
                "Reason: Packet contains damaged or contradictory "
                "visible evidence."
            ): "NEEDS_REVIEW",
            (
                "contradictory visible evidence. contains damaged or "
                "Reason: Packet"
            ): "NEEDS_REVIEW",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                value, confidence = extract_reason_finding(text)
                self.assertEqual(value, expected)
                self.assertGreaterEqual(confidence, 0.7)

    def test_reason_finding_abstains_on_policy_prose_and_weak_fragments(self):
        from mib.extract import extract_reason_finding

        for text in (
            "Reason: Denial supported by damaged registry evidence.",
            "Reason: packet contains evidence.",
            "Reason: exception requested for a damaged packet.",
            "No explicit disposition is present.",
        ):
            with self.subTest(text=text):
                self.assertEqual(extract_reason_finding(text), ("", 0.0))

    def test_build_case_propagates_note_and_waiver(self):
        from mib.cli import build_case
        case = build_case("MIB-000001", {
            "adjudicator_finding": ("DENIED", 1.0),
            "waiver_code": ("DIP-WAIVER", 0.95),
            "arrival_date": ("2026-04-17", 1.0),
        })
        self.assertEqual(case.adjudicator_finding, "DENIED")
        self.assertTrue(case.has_visible_hardship_waiver)

    def test_note_outranks_every_other_terminal(self):
        # Rank 1 in "Trusted Evidence" — a note must win even against a
        # disqualifying flag, which is otherwise the first cascade entry.
        from mib.cli import build_case
        case = build_case("MIB-000001", {
            "adjudicator_finding": ("APPROVED", 1.0),
            "risk_flags": ("active_warrant", 1.0),
            "arrival_date": ("2026-04-17", 1.0),
        })
        self.assertEqual(self.policy.terminal(case), "note_approved")

    def test_no_note_falls_through_to_the_evidence_cascade(self):
        from mib.cli import build_case
        case = build_case("MIB-000001", {
            "risk_flags": ("active_warrant", 1.0),
            "arrival_date": ("2026-04-17", 1.0),
        })
        self.assertEqual(self.policy.terminal(case), "disqualifying_flag")


class PosteriorBackoffTests(unittest.TestCase):
    def test_conditioned_key_wins_then_backs_off_to_terminal(self):
        from mib.decide import posterior_for
        table = {
            "clean|full": {"APPROVED": .9, "DENIED": .05, "NEEDS_REVIEW": .05},
            "clean": {"APPROVED": .5, "DENIED": .25, "NEEDS_REVIEW": .25},
            "__prior__": {"APPROVED": .3, "DENIED": .4, "NEEDS_REVIEW": .3},
        }
        self.assertEqual(posterior_for(table, "clean|full", "clean")["APPROVED"], .9)
        self.assertEqual(posterior_for(table, "clean|sparse", "clean")["APPROVED"], .5)
        self.assertEqual(posterior_for(table, "nope|full", "nope")["APPROVED"], .3)


class ApplicantNameTests(unittest.TestCase):
    """`applicant_name` must never return a neighbouring field's label.

    It is the only open-vocabulary field, so `_NAME_RE` accepts 2-3 Title Case
    tokens — the exact shape of a neighbouring label or closed-vocabulary
    value. When the name value is blank the window slides onto the next field
    and returns it as an applicant.

    Measured on the submitted validation predictions: 136 of 4,690 non-blank
    names started with a label word. No true training name contains one in any
    position, so rejection costs nothing measurable.
    """

    def test_intact_field_labels_are_rejected(self):
        from mib.extract import _extract_name
        for label in ("Species Code", "Home World", "Visa Class",
                      "Sponsor Id", "Arrival Date", "Fee Status"):
            name, conf = _extract_name(f"Applicant Name:\n{label}")
            self.assertEqual(name, "", f"{label!r} is a label, not an applicant")
            self.assertEqual(conf, 0.0)

    def test_ocr_damaged_labels_are_rejected(self):
        """The half an exact-match rule misses.

        These are verbatim from the 1,000-packet training run: OCR mangles the
        label, so the result equals no known label but is just as wrong.
        """
        for damaged in ("Species Home Workt", "Species Observed Match",
                        "Home Coda", "Visa Ciess", "Species He Code",
                        "World Wolf-"):
            name, _ = _extract_name(f"Applicant Name:\n{damaged}")
            self.assertEqual(name, "", f"{damaged!r} is damaged label text")

    def test_closed_vocab_values_and_prefixes_are_rejected(self):
        from mib.extract import _extract_name
        closed_values = ["Titan Freeport", "Luyten-b", "Europa Station"]
        for leaked in ("Titan Freeport", "Luyten-b Oriul Ixokesh"):
            name, conf = _extract_name(
                f"Applicant Name:\n{leaked}", closed_values=closed_values
            )
            self.assertEqual(name, "", leaked)
            self.assertEqual(conf, 0.0, leaked)

    def test_extract_fields_passes_policy_vocab_to_name_filter(self):
        from mib.extract import extract_fields
        from mib.policy import Policy
        fields = extract_fields(
            "Applicant Name: Titan Freeport\nHome World: Titan Freeport",
            Policy.load(),
        )
        self.assertEqual(fields["applicant_name"], ("", 0.0))

    def test_unscored_biometric_labels_are_rejected(self):
        from mib.extract import _extract_name
        for label in ("Observed Match", "Spectres Observed"):
            name, conf = _extract_name(f"Applicant Name:\n{label}")
            self.assertEqual(name, "", label)
            self.assertEqual(conf, 0.0, label)

    def test_real_names_still_extract(self):
        """The over-rejection guard: the alien name vocabulary must survive."""
        closed_values = ["Titan Freeport", "Luyten-b", "Europa Station"]
        for text, want in (("Applicant Name: Zed Zarnax", "Zed Zarnax"),
                           ("Name: Veerix Xanvara", "Veerix Xanvara"),
                           ("Applicant: Solix Qorquell", "Solix Qorquell"),
                           ("Applicant Name: Tekmora Ixovara", "Tekmora Ixovara")):
            name, conf = _extract_name(text, closed_values=closed_values)
            self.assertEqual(name, want)
            self.assertGreater(conf, 0.8)

    def test_a_label_does_not_shadow_a_real_name_later_on_the_page(self):
        """Rejection must continue the scan, not abandon it."""
        name, conf = _extract_name(
            "Species Code\nApplicant Name: Miranax Mirakesh")
        self.assertEqual(name, "Miranax Mirakesh")

    def test_attestation_fallback_still_reached_past_a_label(self):
        """A rejected labelled candidate must not block the prose fallback."""
        name, conf = _extract_name(
            "Applicant Name:\nSpecies Code\n"
            "Sponsor SPN-6818 attests that Arikesh Nextari is expected on Earth.")
        self.assertEqual(name, "Arikesh Nextari")


if __name__ == "__main__":
    unittest.main()
