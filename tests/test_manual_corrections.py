"""Regression tests for visible sponsor-ID manual corrections.

The correction is useful only on the trusted side of the ingestion boundary:
visible text may override a blank or conflicting field, while quarantined text
must remain unavailable to extraction.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mib.cli import _extract_packet
from mib.ingest import Packet, Page
from mib.policy import Policy


class SponsorManualCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy.load()

    def extract(self, *pages: Page):
        packet = Packet("MIB-TEST", "memory.pdf", pages=list(pages))
        fields, _ = _extract_packet(packet, self.policy)
        return fields

    def test_visible_correction_supplies_blank_sponsor_id(self):
        fields = self.extract(Page(
            1,
            text=(
                "FORM I-8090\n"
                "Sponsor ID [SPONSOR ID BLANK]\n"
                "Manual correction: sponsor is SPN-4705"
            ),
        ))
        self.assertEqual(fields["sponsor_id"], ("SPN-4705", 0.95))

    def test_visible_correction_outranks_conflicting_attestation(self):
        fields = self.extract(
            Page(
                1,
                text=(
                    "FORM I-8090\n"
                    "Sponsor ID [SPONSOR ID BLANK]\n"
                    "Manual correction: sponsor is SPN-4705"
                ),
            ),
            Page(
                2,
                text="Sponsor Attestation Letter\nSponsor ID: SPN-9999",
            ),
        )
        self.assertEqual(fields["sponsor_id"][0], "SPN-4705")

    def test_quarantined_correction_is_not_extracted(self):
        fields = self.extract(Page(
            1,
            text="FORM I-8090\nSponsor ID [SPONSOR ID BLANK]",
            quarantined="Manual correction: sponsor is SPN-4705",
            reasons=["white_text"],
        ))
        self.assertEqual(fields["sponsor_id"], ("", 0.0))

    def test_invalid_corrected_id_is_not_invented(self):
        fields = self.extract(Page(
            1,
            text=(
                "FORM I-8090\n"
                "Sponsor ID [SPONSOR ID BLANK]\n"
                "Manual correction: sponsor is SPN-470"
            ),
        ))
        self.assertEqual(fields["sponsor_id"], ("", 0.0))


if __name__ == "__main__":
    unittest.main()
