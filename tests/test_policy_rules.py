"""Cascade-routing tests for the policy rules added after the first review.

Each of these encodes a case family that previously walked into the -4
false-approval bucket: an otherwise-clean MED-3 whose required biohazard check
is simply absent, a DIP-1 applicant from an embargoed world with no diplomatic
note, and a DIP-typed waiver presented on a non-DIP visa.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mib.policy import Case, Policy


def make_case(**overrides) -> Case:
    """A case that reaches the `clean` terminal unless overridden."""
    base = dict(
        case_id="T-0001", applicant_name="Xanvoss Nexix",
        species_code="TRIANGULAN", home_world="Europa Station",
        visa_class="XW-1", sponsor_id="SPN-1234", arrival_date="2026-05-01",
        declared_purpose="research", risk_flags="none", fee_status="paid",
    )
    base.update(overrides)
    return Case(**base)


class PolicyRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = Policy.load()

    def terminal(self, **overrides) -> str:
        return self.policy.terminal(make_case(**overrides))

    def test_baseline_clean_case_still_falls_through(self):
        self.assertEqual(self.terminal(), "clean")

    # --- MED-3 biohazard check -----------------------------------------

    def test_med3_without_check_is_its_own_terminal(self):
        self.assertEqual(self.terminal(visa_class="MED-3"), "med3_no_check")

    def test_med3_with_explicit_clean_check_is_clean(self):
        self.assertEqual(
            self.terminal(visa_class="MED-3", has_clean_biohazard_check=True),
            "clean",
        )

    def test_med3_with_red_flag_is_disqualified_upstream(self):
        self.assertEqual(
            self.terminal(visa_class="MED-3", risk_flags="biohazard_red"),
            "disqualifying_flag",
        )

    def test_med3_with_review_flag_stays_in_review_flags(self):
        # med3_no_check sits below review_flags on purpose: it must only claim
        # cases that would otherwise be approved as clean.
        self.assertEqual(
            self.terminal(visa_class="MED-3", risk_flags="identity_conflict"),
            "review_flags",
        )

    def test_missing_risk_panel_is_not_treated_as_clean(self):
        self.assertEqual(
            self.terminal(risk_evidence_missing=True),
            "risk_evidence_missing",
        )

    def test_visible_flag_outranks_missing_panel_marker(self):
        self.assertEqual(
            self.terminal(
                risk_flags="active_warrant",
                risk_evidence_missing=True,
            ),
            "disqualifying_flag",
        )

    # --- DIP-1 x embargoed world ---------------------------------------

    def test_embargoed_dip_is_its_own_terminal(self):
        self.assertEqual(
            self.terminal(visa_class="DIP-1", home_world="Eris Relay"),
            "embargoed_dip",
        )

    def test_diplomatic_note_exempts_embargoed_dip(self):
        self.assertEqual(
            self.terminal(visa_class="DIP-1", home_world="Eris Relay",
                          has_diplomatic_note=True),
            "clean",
        )

    def test_non_dip_embargo_unchanged(self):
        self.assertEqual(
            self.terminal(visa_class="XW-2", home_world="TRAPPIST-1e"),
            "embargoed_world",
        )

    # --- staleness x visa class -----------------------------------------

    def test_stale_dip_is_its_own_terminal(self):
        # Over ground-truth fields the stale population contains zero denied
        # DIP-1 cases and thirty-two denied non-DIP ones; one shared posterior
        # priced the DIP-1s as denials.
        self.assertEqual(
            self.terminal(visa_class="DIP-1", arrival_date="2025-07-26"),
            "stale_dip",
        )

    def test_stale_non_dip_unchanged(self):
        self.assertEqual(
            self.terminal(visa_class="XW-1", arrival_date="2025-07-26"),
            "stale_application",
        )

    def test_diplomatic_note_exempts_stale_dip_entirely(self):
        # The manual's own escape hatch still wins over the new terminal.
        self.assertEqual(
            self.terminal(visa_class="DIP-1", arrival_date="2025-07-26",
                          has_diplomatic_note=True),
            "clean",
        )

    def test_current_dip_is_not_stale(self):
        self.assertEqual(self.terminal(visa_class="DIP-1"), "clean")

    def test_stale_dip_does_not_outrank_a_disqualifying_flag(self):
        self.assertEqual(
            self.terminal(visa_class="DIP-1", arrival_date="2025-07-26",
                          risk_flags="active_warrant"),
            "disqualifying_flag",
        )

    # --- waiver typing --------------------------------------------------

    def test_dip_waiver_on_non_dip_visa_is_not_a_basis(self):
        self.assertEqual(
            self.terminal(visa_class="XW-2", fee_status="waived",
                          waiver_code="DIP-WAIVER",
                          has_visible_hardship_waiver=True),
            "fee_waived_nondip",
        )

    def test_dip_waiver_on_dip_visa_is_fine(self):
        self.assertEqual(
            self.terminal(visa_class="DIP-1", fee_status="waived",
                          waiver_code="DIP-WAIVER",
                          has_visible_hardship_waiver=True),
            "clean",
        )

    def test_non_dip_code_remains_a_valid_hardship_waiver(self):
        self.assertEqual(
            self.terminal(visa_class="XW-2", fee_status="waived",
                          waiver_code="HARDSHIP-2",
                          has_visible_hardship_waiver=True),
            "clean",
        )

    def test_dip_waiver_does_not_excuse_unpaid_fee_on_non_dip(self):
        self.assertEqual(
            self.terminal(visa_class="XW-2", fee_status="unpaid",
                          waiver_code="DIP-WAIVER",
                          has_visible_hardship_waiver=True),
            "fee_unpaid",
        )

    def test_boolean_flag_without_code_keeps_old_behaviour(self):
        # Ground-truth fitting builds Cases with no raw code; the boolean must
        # keep meaning what it meant.
        self.assertEqual(
            self.terminal(visa_class="XW-2", fee_status="waived",
                          has_visible_hardship_waiver=True),
            "clean",
        )


if __name__ == "__main__":
    unittest.main()
