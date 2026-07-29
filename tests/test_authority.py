"""Regression tests for FIELD_MANUAL.md document-authority ordering."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mib.cli import _extract_packet, _resolve_freetext, build_case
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

    def test_ocr_damaged_titles_still_type_the_page(self):
        # Verbatim first lines from pages the exact matcher left as `other`.
        # A 102-page sample of that bucket was 100% OCR'd, so title damage —
        # not absence of a title — was what cost these pages their authority.
        damaged = {
            "Manual Adiudicater Note | | | + ole": "adjudicator_note",
            "Sponsor Attestaton Letter | [ Sporsar ID": "sponsor_attestation",
            "| FORM |-8090: Extraterrestrial Work Authorization Intake":
                "intake_form",
            "Li | SRM Extraterrestrial Work Authc.._...9n Intake | | |-8090:":
                "intake_form",
            'I "MIB Fee Receipt Case ID. Fee Status: carved': "fee_receipt",
        }
        for text, expected in damaged.items():
            with self.subTest(text=text[:40]):
                self.assertEqual(classify_page(text), expected)

    def test_a_title_damaged_past_recognition_stays_other(self):
        # `PORM B-%` is FORM B-13, but nothing distinctive survives. Guessing
        # here would promote an unidentifiable page's authority, which is a
        # worse failure than leaving it at the default rank.
        self.assertEqual(classify_page("a | | PORM B-% Devers Ger ae |"), "other")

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
    def test_native_name_breaks_an_equal_support_tie(self):
        per_page = [
            {"applicant_name": ("Ocr Wrong", 0.8)},
            {"applicant_name": ("Native Correct", 0.8)},
        ]

        self.assertEqual(
            _resolve_freetext("applicant_name", per_page, [False, True]),
            "Native Correct",
        )

    def test_repetition_still_beats_a_single_native_name(self):
        per_page = [
            {"applicant_name": ("Repeated Candidate", 0.8)},
            {"applicant_name": ("Repeated Candidate", 0.8)},
            {"applicant_name": ("Native Different", 0.8)},
        ]

        self.assertEqual(
            _resolve_freetext("applicant_name", per_page, [False, False, True]),
            "Repeated Candidate",
        )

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

    def test_foreign_case_pages_cannot_vote_in_either_page_order(self):
        active = Page(
            number=1,
            text=(
                "FORM I-8090: Extraterrestrial Work Authorization Intake\n"
                "Case ID: MIB-000001\n"
                "Applicant: Active Subject\n"
                "Species Code: ARCTURIAN\n"
                "Sponsor ID: SPN-1111"
            ),
        )
        foreign = Page(
            number=2,
            text=(
                "FORM I-8090: Extraterrestrial Work Authorization Intake\n"
                "Case ID: MIB-999999\n"
                "Applicant: Foreign Subject\n"
                "Species Code: ORION_GRAYS\n"
                "Sponsor ID: SPN-9999"
            ),
        )

        for pages in ([active, foreign], [foreign, active]):
            with self.subTest(first=pages[0].number):
                packet = Packet(
                    case_id="MIB-000001",
                    path="fixture.pdf",
                    pages=pages,
                )
                fields, _ = _extract_packet(packet, Policy.load())
                self.assertEqual(fields["applicant_name"][0], "Active Subject")
                self.assertEqual(fields["species_code"][0], "ARCTURIAN")
                self.assertEqual(fields["sponsor_id"][0], "SPN-1111")

    def test_ocr_corrupted_case_id_does_not_discard_active_page(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    needs_ocr=True,
                    text=(
                        "FORM I-8090: Extraterrestrial Work Authorization Intake\n"
                        "Case ID: MIB-000091\n"
                        "Applicant: Active Subject\n"
                        "Species Code: ARCTURIAN"
                    ),
                ),
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())

        self.assertEqual(fields["applicant_name"][0], "Active Subject")
        self.assertEqual(fields["species_code"][0], "ARCTURIAN")

    def test_unique_date_on_damaged_intake_is_output_but_not_policy_trusted(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    text=(
                        "FORM I-8090: Extraterrestrial Work Authorization Intake\n"
                        "Applicant: Test Subject\n"
                        "Visa Class: XW-1\n"
                        "Antvel Date 2026-03-15"
                    ),
                )
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())
        case = build_case(packet.case_id, fields)

        self.assertEqual(fields["arrival_date"], ("2026-03-15", 0.0))
        self.assertFalse(case.arrival_date_trusted)
        self.assertEqual(Policy.load().terminal(case), "arrival_date_missing")

    def test_multiple_unanchored_dates_are_not_guessed(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    text=(
                        "FORM I-8090: Extraterrestrial Work Authorization Intake\n"
                        "Applicant: Test Subject\n"
                        "Antvel Date 2026-03-15 or 2026-04-15"
                    ),
                )
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())

        self.assertEqual(fields.get("arrival_date", ("", 0.0))[0], "")

    def test_unique_date_on_form_like_other_page_is_low_trust_output(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Unrecognizable damaged title\n"
                        "Applicant: Test Subject\n"
                        "Antvel Date 2026-03-15"
                    ),
                )
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())
        case = build_case(packet.case_id, fields)

        self.assertEqual(packet.pages[0].doc_type, "other")
        self.assertEqual(fields["arrival_date"], ("2026-03-15", 0.0))
        self.assertFalse(case.arrival_date_trusted)

    def test_unique_date_on_unstructured_other_page_is_not_guessed(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Unrecognizable damaged title\n"
                        "This correspondence was received on 2026-03-15."
                    ),
                )
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())

        self.assertEqual(fields.get("arrival_date", ("", 0.0))[0], "")

    def test_note_reason_does_not_override_a_labeled_declared_purpose(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    text=(
                        "Manual Adjudicator Note\n"
                        "Finding: DENIED\n"
                        "Reason: Transit class cannot authorize declared work."
                    ),
                ),
                Page(
                    number=2,
                    text=(
                        "FORM I-8090: Extraterrestrial Work Authorization Intake\n"
                        "Declared Purpose: research"
                    ),
                ),
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())

        self.assertEqual(fields["declared_purpose"][0], "research")

    def test_fuzzy_finding_is_scoped_to_adjudicator_pages(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    text="Sponsor Attestation\nFinding: APPROVFD",
                ),
                Page(
                    number=2,
                    text="Manual Adjudicator Note\nFinding: NEEOS_REVIEW",
                ),
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())

        self.assertEqual(fields["adjudicator_finding"][0], "NEEDS_REVIEW")

    def test_exact_finding_beats_conflicting_fuzzy_finding(self):
        packet = Packet(
            case_id="MIB-000001",
            path="fixture.pdf",
            pages=[
                Page(
                    number=1,
                    text="Manual Adjudicator Note\nFinding: APPROVFD",
                ),
                Page(
                    number=2,
                    text="Manual Adjudicator Note\nFinding: DENIED",
                ),
            ],
        )

        fields, _ = _extract_packet(packet, Policy.load())

        self.assertEqual(fields["adjudicator_finding"][0], "DENIED")


if __name__ == "__main__":
    unittest.main()
