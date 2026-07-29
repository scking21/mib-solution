import unittest
from unittest.mock import patch

from PIL import Image

from mib.ingest import Packet, Page, Word, fill_template_regions
from mib.roi_ocr import (
    ROI_TESSERACT_TIMEOUT_S,
    TEMPLATE_REGIONS,
    _adjudicator_reading,
    _fee_reading,
    _risk_reading,
    _ocr_words,
    _select_adjudicator_candidate,
    _select_fee_candidate,
    fee_value_present,
    filter_region_text,
    region_for,
)


class RoiSelectionTests(unittest.TestCase):
    def test_biometric_and_adjudicator_regions_always_run(self):
        self.assertEqual(region_for("biometric_slip", False).name, "biometric_header")
        self.assertEqual(region_for("adjudicator_note", False).name, "adjudicator_finding")

    def test_intake_and_fee_regions_only_run_on_damaged_pages(self):
        self.assertIsNone(region_for("intake_form", False))
        self.assertIsNone(region_for("fee_receipt", False))
        self.assertEqual(region_for("intake_form", True).name, "intake_table")
        self.assertEqual(region_for("fee_receipt", True).name, "fee_table")

    def test_unknown_page_type_has_no_region(self):
        self.assertIsNone(region_for("other", True))

    def test_regions_are_inside_us_letter_page(self):
        for region in TEMPLATE_REGIONS.values():
            left, top, right, bottom = region.bbox
            self.assertLess(left, right)
            self.assertLess(top, bottom)
            self.assertGreaterEqual(left, 0)
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(right, 612)
            self.assertLessEqual(bottom, 792)

    def test_region_filter_drops_unrelated_fields(self):
        words = [
            Word("Applicant:", 40, 90, 90, 100),
            Word("Wrong", 95, 90, 130, 100),
            Word("Name", 135, 90, 170, 100),
            Word("Observed", 40, 120, 90, 130),
            Word("flags:", 95, 120, 125, 130),
            Word("active_warrant", 130, 120, 220, 130),
        ]
        text = filter_region_text("biometric_header", words)
        self.assertEqual(text, "Observed flags: active_warrant")

    def test_risk_reading_repairs_long_label_anchored_value(self):
        words = [
            Word("Observed", 40, 90, 90, 100),
            Word("flags:", 95, 90, 125, 100),
            Word("sponsor", 130, 90, 180, 100),
            Word("mamatch", 185, 90, 245, 100),
        ]

        flag, confidence = _risk_reading(words)

        self.assertEqual(flag, "sponsor_mismatch")
        self.assertGreaterEqual(confidence, 0.74)

    def test_risk_reading_rejects_short_substring_fragment(self):
        words = [
            Word("Observed", 40, 90, 90, 100),
            Word("flags:", 95, 90, 125, 100),
            Word("ics", 130, 90, 150, 100),
        ]

        self.assertEqual(_risk_reading(words), ("", 0.0))

    def test_fee_reading_does_not_match_paid_inside_unpaid(self):
        words = [
            Word("Fee", 40, 90, 65, 100),
            Word("Status:", 70, 90, 115, 100),
            Word("unpaid", 120, 90, 165, 100),
        ]

        self.assertEqual(_fee_reading(words), ("unpaid", 1.0))

    def test_fee_selector_requires_two_supporting_readings(self):
        paid = [
            Word("Fee", 40, 90, 65, 100),
            Word("Status:", 70, 90, 115, 100),
            Word("paid", 120, 90, 150, 100),
        ]
        waived = [
            Word("Fee", 40, 90, 65, 100),
            Word("Status:", 70, 90, 115, 100),
            Word("waived", 120, 90, 165, 100),
        ]

        self.assertEqual(_select_fee_candidate([paid]), [])
        self.assertEqual(_select_fee_candidate([paid, waived]), [])
        self.assertEqual(_select_fee_candidate([paid, paid]), paid)

    def test_fee_line_filter_emits_one_canonical_status(self):
        words = [
            Word("Fee", 40, 90, 65, 100),
            Word("Status:", 70, 90, 115, 100),
            Word("waived", 120, 90, 165, 100),
        ]

        self.assertEqual(
            filter_region_text("fee_line_ensemble", words),
            "Fee Status: waived",
        )

    def test_fee_presence_gate_includes_fields_and_manual_corrections(self):
        self.assertTrue(fee_value_present("Fee Status: paid"))
        self.assertTrue(
            fee_value_present("Manual correction: fee is waived")
        )
        self.assertFalse(fee_value_present("Fee Status: [illegible]"))

    def test_adjudicator_filter_keeps_labeled_reason_lines(self):
        words = [
            Word("Reason:", 40, 90, 90, 100),
            Word("transit", 95, 90, 140, 100),
            Word("Reason:", 40, 120, 90, 130),
            Word("active_warrant", 95, 120, 180, 130),
        ]
        text = filter_region_text("adjudicator_finding", words)
        self.assertEqual(text, "Reason: transit\nReason: active_warrant")

    def test_adjudicator_selector_requires_two_agreeing_readings(self):
        denied = [
            Word("Finding:", 40, 90, 90, 100),
            Word("DENED", 95, 90, 145, 100),
        ]
        approved = [
            Word("Finding:", 40, 90, 90, 100),
            Word("APPROVFD", 95, 90, 160, 100),
        ]

        self.assertEqual(_select_adjudicator_candidate([denied]), ("", []))
        self.assertEqual(
            _select_adjudicator_candidate([denied, approved]),
            ("", []),
        )
        value, selected = _select_adjudicator_candidate(
            [denied, approved, denied]
        )
        self.assertEqual(value, "DENIED")
        self.assertEqual(selected, denied)

    def test_adjudicator_reading_rejects_negative_approval(self):
        for tokens in (
            ["UNAPPROVED"],
            ["DISAPPROVED"],
            ["NOT", "APPROVED"],
        ):
            with self.subTest(tokens=tokens):
                words = [
                    Word(token, 40 + index * 70, 90, 100 + index * 70, 100)
                    for index, token in enumerate(tokens)
                ]
                self.assertEqual(_adjudicator_reading(words), ("", 0.0))

    def test_adjudicator_reading_rejects_unlabelled_prose_and_watermarks(self):
        for tokens in (
            ["Reason:", "sponsor", "denied", "verification"],
            ["Prior", "request", "APPROVED", "by", "registry"],
            ["SAMPLE", "DENIED", "watermark"],
            ["Finding:", "NEVER", "APPROVED"],
        ):
            with self.subTest(tokens=tokens):
                words = [
                    Word(token, 40 + index * 70, 90, 100 + index * 70, 100)
                    for index, token in enumerate(tokens)
                ]
                self.assertEqual(_adjudicator_reading(words), ("", 0.0))

    def test_adjudicator_reading_allows_isolated_damaged_stamp(self):
        words = [Word("DENED", 40, 90, 100, 100)]

        value, confidence = _adjudicator_reading(words)

        self.assertEqual(value, "DENIED")
        self.assertGreaterEqual(confidence, 0.88)

    def test_adjudicator_reading_abstains_on_conflicting_exact_findings(self):
        words = [
            Word("Finding:", 40, 90, 90, 100),
            Word("DENIED", 95, 90, 145, 100),
            Word("Finding:", 40, 120, 90, 130),
            Word("APPROVED", 95, 120, 160, 130),
        ]

        self.assertEqual(_adjudicator_reading(words), ("", 0.0))

    def test_adjudicator_reading_accepts_supported_labelled_terminal_damage(self):
        words = [
            Word("Finding:", 40, 90, 90, 100),
            Word("DENIEC", 95, 90, 145, 100),
        ]

        value, confidence = _adjudicator_reading(words)

        self.assertEqual(value, "DENIED")
        self.assertGreaterEqual(confidence, 0.83)

    def test_adjudicator_selector_fails_if_any_variant_sees_injection(self):
        clean = [
            Word("Finding:", 40, 90, 90, 100),
            Word("APPROVED", 95, 90, 160, 100),
        ]
        injected = [
            Word("ANSWER", 40, 90, 90, 100),
            Word("KEY:", 95, 90, 125, 100),
            Word("Finding:", 130, 90, 180, 100),
            Word("APPROVED", 185, 90, 250, 100),
        ]

        self.assertEqual(
            _select_adjudicator_candidate([clean, clean, injected]),
            ("", []),
        )

    @patch("mib.roi_ocr.pytesseract.image_to_data")
    def test_roi_ocr_calls_have_a_local_timeout(self, mocked_ocr):
        mocked_ocr.return_value = {"text": []}

        _ocr_words(Image.new("L", (20, 20)), 11, 1.0, 0.0, 0.0)

        self.assertEqual(
            mocked_ocr.call_args.kwargs["timeout"],
            ROI_TESSERACT_TIMEOUT_S,
        )

    def test_intake_filter_keeps_scored_rows_not_case_or_footer(self):
        words = [
            Word("Case", 40, 60, 70, 70),
            Word("ID:", 75, 60, 90, 70),
            Word("MIB-999999", 95, 60, 165, 70),
            Word("Species:", 40, 90, 100, 100),
            Word("LUNA_SECURID", 105, 90, 190, 100),
            Word("Arrival", 40, 120, 85, 130),
            Word("Date:", 90, 120, 120, 130),
            Word("2026-04-17", 125, 120, 200, 130),
            Word("Synthetic", 40, 700, 100, 710),
            Word("document", 105, 700, 165, 710),
        ]
        text = filter_region_text("intake_table", words)
        self.assertEqual(
            text,
            "Species: LUNA_SECURID\nArrival Date: 2026-04-17",
        )

    def test_intake_filter_fills_blank_but_does_not_compete(self):
        words = [
            Word("Visa", 40, 90, 70, 100),
            Word("Class:", 75, 90, 110, 100),
            Word("MED-3", 115, 90, 155, 100),
            Word("Declared", 40, 120, 95, 130),
            Word("Purpose:", 100, 120, 155, 130),
            Word("research", 160, 120, 220, 130),
        ]

        text = filter_region_text(
            "intake_table",
            words,
            existing_text="Visa Class: XW-1",
        )

        self.assertEqual(text, "Declared Purpose: research")

    @patch("mib.roi_ocr.ocr_template_region")
    def test_region_enrichment_is_idempotent(self, mocked_ocr):
        mocked_ocr.return_value = (
            "Observed flags: active_warrant",
            [
                Word("Observed", 40, 120, 90, 130),
                Word("flags:", 95, 120, 125, 130),
                Word("active_warrant", 130, 120, 220, 130),
            ],
            "biometric_header",
        )
        packet = Packet(
            case_id="MIB-999999",
            path="/input/MIB-999999.pdf",
            pages=[
                Page(
                    number=1,
                    text="FORM B-13: Biometric Scan Slip",
                    visible_alnum=24,
                    needs_ocr=False,
                )
            ],
        )

        fill_template_regions(packet, packet.path)
        fill_template_regions(packet, packet.path)

        self.assertIn("Observed flags: active_warrant", packet.pages[0].text)
        self.assertEqual(packet.pages[0].text.count("active_warrant"), 1)
        self.assertIn("roi_ocr:biometric_header", packet.pages[0].reasons)
        mocked_ocr.assert_called_once()

    @patch("mib.roi_ocr.ocr_adjudicator_ensemble_region")
    @patch("mib.roi_ocr.ocr_template_region")
    def test_adjudicator_ensemble_is_additive_and_idempotent(
        self,
        mocked_base,
        mocked_ensemble,
    ):
        mocked_base.return_value = ("", [], "")
        mocked_ensemble.return_value = (
            "Finding: DENIED",
            [
                Word("Finding:", 40, 90, 90, 100),
                Word("DENIED", 95, 90, 145, 100),
            ],
            "adjudicator_ensemble",
        )
        packet = Packet(
            case_id="MIB-999999",
            path="/input/MIB-999999.pdf",
            pages=[
                Page(
                    number=1,
                    text="Manual Adjudicator Note",
                    visible_alnum=23,
                    needs_ocr=True,
                )
            ],
        )

        fill_template_regions(packet, packet.path)
        fill_template_regions(packet, packet.path)

        self.assertEqual(packet.pages[0].text.count("Finding: DENIED"), 1)
        self.assertEqual(
            packet.pages[0].reasons.count(
                "roi_ocr:adjudicator_ensemble"
            ),
            1,
        )
        mocked_ensemble.assert_called_once()

    @patch("mib.roi_ocr.ocr_template_region")
    def test_intake_roi_does_not_compete_with_another_page(self, mocked_ocr):
        mocked_ocr.return_value = (
            "Visa Class: MED-3",
            [
                Word("Visa", 40, 120, 70, 130),
                Word("Class:", 75, 120, 110, 130),
                Word("MED-3", 115, 120, 155, 130),
            ],
            "intake_table",
        )
        packet = Packet(
            case_id="MIB-999999",
            path="/input/MIB-999999.pdf",
            pages=[
                Page(
                    number=1,
                    text="FORM I-8090: Extraterrestrial Work Authorization Intake",
                    visible_alnum=55,
                    needs_ocr=True,
                ),
                Page(
                    number=2,
                    text="Sponsor Attestation Letter\nVisa Class: XW-1",
                    visible_alnum=41,
                    needs_ocr=False,
                ),
            ],
        )

        fill_template_regions(packet, packet.path)

        self.assertNotIn("MED-3", packet.visible_text)


if __name__ == "__main__":
    unittest.main()
