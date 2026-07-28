"""Regression tests for FIELD_MANUAL.md document-authority ordering."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mib.cli import _extract_packet
from mib.ingest import DEFAULT_AUTHORITY, DOC_AUTHORITY, Packet, Page, classify_page
from mib.policy import Policy


class PageClassificationTests(unittest.TestCase):
    def test_known_titles_map_to_the_manuals_authority_order(self):
        samples = {
            "Manual Adjudicator Note\nFinding: DENIED": "adjudicator_note",
            "FORM I-8090\nSponsor ID: SPN-2222": "intake_form",
            "FORM B-13\nObserved flags: none": "biometric_slip",
            "Sponsor Attestation Letter\nTo whom it may concern": "sponsor_attestation",
            "Planetary Registry Extract\nRegistry Name: Zed": "registry_extract",
        }
        for text, expected in samples.items():
            with self.subTest(expected=expected):
                page = Page(number=1, text=text)
                self.assertEqual(classify_page(text), expected)
                self.assertEqual(page.authority, DOC_AUTHORITY[expected])

    def test_body_reference_does_not_retype_an_unknown_page(self):
        text = "\n".join([
            "Supplemental Correspondence",
            "MIB Eyes Only",
            "Case attachment",
            "Continuation",
            "See the sponsor attestation for details.",
        ])
        page = Page(number=1, text=text)
        self.assertEqual(classify_page(text), "other")
        self.assertEqual(page.authority, DEFAULT_AUTHORITY)


class PacketResolutionTests(unittest.TestCase):
    @staticmethod
    def resolve_sponsor(pages):
        packet = Packet(case_id="MIB-000001", path="fixture.pdf", pages=pages)

        def fields_for_page(text, _policy, words=None):
            del words
            if text.startswith("FORM I-8090"):
                return {"sponsor_id": ("SPN-2222", 0.70)}
            return {"sponsor_id": ("SPN-1111", 0.99)}

        with patch("mib.cli.extract_fields", side_effect=fields_for_page):
            resolved, _ = _extract_packet(packet, Policy.load())
        return resolved["sponsor_id"][0]

    def test_intake_form_beats_sponsor_letter_in_either_page_order(self):
        form = Page(number=1, text="FORM I-8090\nSponsor ID: SPN-2222")
        letter = Page(
            number=2,
            text="Sponsor Attestation Letter\nSponsor ID: SPN-1111",
        )
        self.assertEqual(self.resolve_sponsor([letter, form]), "SPN-2222")
        self.assertEqual(self.resolve_sponsor([form, letter]), "SPN-2222")


if __name__ == "__main__":
    unittest.main()
