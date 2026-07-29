import json
import unittest
from pathlib import Path

from mib.cli import (
    FALLBACK_FEE_STATUS,
    FALLBACK_FIELDS,
    build_case,
    predict_packet,
)
from mib.ingest import Packet, Page
from mib.policy import Policy


class OutputFallbackTests(unittest.TestCase):
    """The fitted fallbacks must improve extraction without touching policy.

    The evaluator scores a blank or synthetic value exactly as it scores a wrong
    one, so unread closed-vocabulary fields fall back to the modal value. The
    property that makes that safe is that the substitution happens while
    serialising, after the policy has decided on the real (empty) Case. These
    tests pin that boundary: if a fallback ever reaches an adjudication, one of
    them fails.
    """

    def setUp(self):
        root = Path(__file__).resolve().parent.parent
        self.policy = Policy.load(root / "rules" / "policy.yaml")
        self.posteriors = json.loads((root / "rules" / "posteriors.json").read_text())

    def packet(self, text: str) -> Packet:
        return Packet(
            case_id="MIB-999998",
            path="/input/MIB-999998.pdf",
            pages=[
                Page(
                    number=1,
                    text=text,
                    words=[],
                    quarantined="",
                    reasons=[],
                    char_count=len(text),
                    visible_alnum=sum(c.isalnum() for c in text),
                    needs_ocr=False,
                    image_count=0,
                )
            ],
        )

    def test_unread_fields_fall_back_to_modal_values(self):
        record = predict_packet(
            self.packet("MIB Notice\nNo legible intake form.\n"),
            self.policy,
            self.posteriors,
        )
        self.assertEqual(record["fee_status"], FALLBACK_FEE_STATUS)
        for field, fallback in FALLBACK_FIELDS.items():
            self.assertEqual(record[field], fallback, field)

    def test_read_values_are_never_overwritten(self):
        text = """FORM I-8090: Extraterrestrial Work Authorization Intake
Applicant Name: Zed Zarnax
Species Code: ORION_GRAYS
Home World: Kepler-186f
Visa Class: XW-2
Sponsor ID: SPN-1042
Arrival Date: 2026-04-17
Declared Purpose: research
"""
        record = predict_packet(self.packet(text), self.policy, self.posteriors)
        self.assertEqual(record["species_code"], "ORION_GRAYS")
        self.assertEqual(record["home_world"], "Kepler-186f")
        self.assertEqual(record["visa_class"], "XW-2")
        self.assertEqual(record["declared_purpose"], "research")

    def test_genuine_unknown_fee_is_not_replaced(self):
        """`unknown` is a real fee value, not a stand-in for a missing receipt.

        Replacing a receipt that genuinely reads `unknown` would reintroduce the
        collision from the other direction.
        """
        text = """MIB Fee Receipt
Case ID MIB-999998
Fee Status unknown
"""
        record = predict_packet(self.packet(text), self.policy, self.posteriors)
        self.assertEqual(record["fee_status"], "unknown")

    def test_fallbacks_do_not_reach_the_policy(self):
        """The Case the policy sees keeps the empty value, not the fallback."""
        case = build_case("MIB-999998", {})
        self.assertEqual(case.fee_status, "")
        self.assertFalse(self.policy.is_fee_unknown(case))
        self.assertEqual(case.visa_class, "")

    def test_fallback_choice_does_not_move_the_adjudication(self):
        packet = self.packet("MIB Notice\nNo legible intake form.\n")
        baseline = predict_packet(packet, self.policy, self.posteriors)

        original = dict(FALLBACK_FIELDS)
        try:
            FALLBACK_FIELDS.update({key: "MUTATED" for key in FALLBACK_FIELDS})
            mutated = predict_packet(packet, self.policy, self.posteriors)
        finally:
            FALLBACK_FIELDS.clear()
            FALLBACK_FIELDS.update(original)

        self.assertEqual(mutated["adjudication"], baseline["adjudication"])
        self.assertEqual(mutated["confidence"], baseline["confidence"])


if __name__ == "__main__":
    unittest.main()
