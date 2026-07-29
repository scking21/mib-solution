import unittest

from mib.error_atlas import describe_packet, score_feature, stable_fold
from mib.ingest import Packet, Page
from mib.policy import Policy


class ErrorAtlasTests(unittest.TestCase):
    def test_stable_fold_is_reproducible_and_bounded(self):
        first = stable_fold("MIB-000123")
        self.assertEqual(first, stable_fold("MIB-000123"))
        self.assertGreaterEqual(first, 0)
        self.assertLess(first, 5)

    def test_describe_packet_records_visible_damage_and_document_gaps(self):
        packet = Packet(
            case_id="MIB-999999",
            path="/input/MIB-999999.pdf",
            pages=[
                Page(
                    number=1,
                    text=(
                        "FORM I-8090: Extraterrestrial Work Authorization Intake\n"
                        "Applicant: Test Subject\n"
                        "Visa Class: XW-1\n"
                        "Arrival Date: 2026-04-17\n"
                        "[RISK PANEL MISSING]"
                    ),
                    needs_ocr=True,
                )
            ],
        )
        row = describe_packet(
            packet,
            {"adjudication": "APPROVED", "confidence": 0.6},
            "DENIED",
            Policy.load(),
        )

        self.assertIn("damage:risk_marker", row["features"])
        self.assertIn("damage:any_visible_marker", row["features"])
        self.assertIn("missing_doc:biometric_slip", row["features"])
        self.assertIn("damage:all_pages_need_ocr", row["features"])
        self.assertTrue(row["catastrophic_false_approval"])

    def test_cross_validated_gate_selects_denial_on_repeated_denials(self):
        rows = []
        per_fold = {fold: 0 for fold in range(5)}
        candidate = 0
        while min(per_fold.values()) < 5:
            case_id = f"MIB-X{candidate:06d}"
            fold = stable_fold(case_id)
            if per_fold[fold] < 5:
                rows.append(
                    {
                        "case_id": case_id,
                        "truth": "DENIED",
                        "prediction": "APPROVED",
                        "features": ["signal"],
                    }
                )
                per_fold[fold] += 1
            candidate += 1

        scored = score_feature(rows, "signal", min_train_support=20)

        self.assertEqual(scored["approved_support"], 25)
        self.assertEqual(scored["cv_action_counts"], {"DENIED": 25})
        self.assertEqual(scored["cv_delta_raw"], 300.0)

    def test_cross_validated_gate_keeps_approval_when_it_wins(self):
        rows = [
            {
                "case_id": f"MIB-A{i:06d}",
                "truth": "APPROVED",
                "prediction": "APPROVED",
                "features": ["signal"],
            }
            for i in range(40)
        ]

        scored = score_feature(rows, "signal", min_train_support=20)

        self.assertEqual(scored["cv_delta_raw"], 0.0)
        self.assertEqual(scored["cv_action_counts"], {"APPROVED": 40})


if __name__ == "__main__":
    unittest.main()
