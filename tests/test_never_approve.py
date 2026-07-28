"""The policy-level approval constraint, and its separation from the posterior.

`never_approve_terminals` exists so a judgement call ("the manual requires a
clean biohazard check and none is present, so this is not approvable") stays
visible as a rule instead of being smuggled into a fitted probability. These
tests pin both halves of that: the constraint binds, and the posterior underneath
it is left untouched.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mib.decide import decide
from mib.policy import Policy

# A posterior that unambiguously prefers APPROVED under the EV matrix:
# EV(A) = 8(.7) - 4(.2) + .1 = 4.9, EV(D) = 1.7, EV(R) = 2.6
APPROVE_HEAVY = {"APPROVED": 0.7, "DENIED": 0.2, "NEEDS_REVIEW": 0.1}


class ApprovalConstraintTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy.load()

    def test_unconstrained_decide_still_approves(self):
        label, conf, _ = decide(APPROVE_HEAVY)
        self.assertEqual(label, "APPROVED")
        self.assertAlmostEqual(conf, 0.7)

    def test_constraint_blocks_approval_and_reports_the_emitted_label(self):
        label, conf, _ = decide(APPROVE_HEAVY, ("DENIED", "NEEDS_REVIEW"))
        self.assertEqual(label, "NEEDS_REVIEW")
        # Confidence must track the label actually emitted, not the one the
        # posterior preferred — the evaluator scores Brier against correctness.
        self.assertAlmostEqual(conf, 0.1)

    def test_med3_no_check_is_constrained_and_clean_is_not(self):
        self.assertEqual(
            self.policy.allowed_labels("med3_no_check"),
            ("DENIED", "NEEDS_REVIEW"),
        )
        self.assertIn("APPROVED", self.policy.allowed_labels("clean"))

    def test_the_constraint_does_not_touch_the_fitted_posterior(self):
        # The whole point of keeping this out of posteriors.json: the fitted
        # numbers keep describing what the training data did.
        import json

        posteriors = json.loads(
            (Path(__file__).resolve().parents[1] / "rules" / "posteriors.json")
            .read_text()
        )
        med3 = posteriors.get("med3_no_check")
        self.assertIsNotNone(med3, "med3_no_check posterior should still be fitted")
        self.assertGreater(
            med3["APPROVED"], 0.4,
            "posterior was edited to force the hedge; it should stay honest and "
            "let never_approve_terminals do the work",
        )

    def test_a_constrained_terminal_can_still_deny(self):
        deny_heavy = {"APPROVED": 0.1, "DENIED": 0.8, "NEEDS_REVIEW": 0.1}
        label, _, _ = decide(deny_heavy, ("DENIED", "NEEDS_REVIEW"))
        self.assertEqual(label, "DENIED")


if __name__ == "__main__":
    unittest.main()
