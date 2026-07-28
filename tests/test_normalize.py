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
    """Regression tests for applicant_name extraction.

    The extractor matches Title Case runs of 2-3 tokens, which also matches
    form field labels like "Species Code" and "Home World". When the actual
    name value is missing or the window points at the wrong place, these
    labels were incorrectly extracted as applicant names.
    """

    def test_field_labels_are_rejected(self):
        from mib.extract import _extract_name, _candidate_windows, LABELS
        from mib.ingest import Word

        # Simulate a window containing only a field label after the applicant name anchor
        def line(y: float, text: str, x0: float = 10.0) -> list[Word]:
            words, x = [], x0
            for token in text.split():
                words.append(Word(text=token, x0=x, top=y, x1=x + len(token) * 5, bottom=y + 10))
                x += len(token) * 5 + 4
            return words

        # Create a page with applicant name label followed by Species Code label
        words = (line(10, "Applicant Name:") + line(24, "Species Code"))
        text = "Applicant Name: Species Code"

        # Extract should return empty, not "Species Code"
        name, conf = _extract_name(text, words)
        self.assertEqual(name, "", f"Should reject 'Species Code' as a name, got '{name}'")

    def test_real_names_still_extract(self):
        from mib.extract import _extract_name

        # Real applicant names should still work
        for text in ["Applicant Name: Zed Zarnax",
                     "Name: Veerix Xanvara",
                     "Applicant: Solix Qorquell"]:
            name, conf = _extract_name(text)
            self.assertNotEqual(name, "", f"Should extract name from '{text}'")
            self.assertGreater(conf, 0.8, f"Should have high confidence for '{name}'")


if __name__ == "__main__":
    unittest.main()
