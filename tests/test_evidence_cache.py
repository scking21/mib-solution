import json
import unittest
from pathlib import Path

from mib.cli import predict_packet
from mib.evidence_cache import packet_from_record, packet_to_record
from mib.ingest import Packet, Page, Word
from mib.policy import Policy


class EvidenceCacheTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent.parent
        self.policy = Policy.load(root / "rules" / "policy.yaml")
        self.posteriors = json.loads((root / "rules" / "posteriors.json").read_text())

    def packet(self):
        text = """FORM I-8090: Extraterrestrial Work Authorization Intake
Applicant Name: Zed Zarnax
Species Code: ORION_GRAYS
Home World: Kepler-186f
Visa Class: XW-2
Sponsor ID: SPN-1042
Arrival Date: 2026-04-17
Declared Purpose: research
"""
        return Packet(
            case_id="MIB-999999",
            path="/input/MIB-999999.pdf",
            pages=[
                Page(
                    number=1,
                    text=text,
                    words=[Word("FORM", 10.5, 12.25, 30.75, 20.0)],
                    quarantined="hidden decoy",
                    reasons=["white_text"],
                    char_count=400,
                    visible_alnum=180,
                    needs_ocr=False,
                    image_count=1,
                )
            ],
        )

    def test_round_trip_preserves_packet_evidence(self):
        original = self.packet()
        restored = packet_from_record(packet_to_record(original))

        self.assertEqual(restored.case_id, original.case_id)
        self.assertEqual(restored.path, original.path)
        self.assertEqual(restored.visible_text, original.visible_text)
        self.assertEqual(restored.quarantined_text, original.quarantined_text)
        self.assertEqual(restored.pages[0].reasons, ["white_text"])
        self.assertEqual(restored.pages[0].authority, original.pages[0].authority)
        self.assertEqual(restored.pages[0].words[0], original.pages[0].words[0])

    def test_round_trip_prediction_is_identical(self):
        original = self.packet()
        restored = packet_from_record(packet_to_record(original))
        before = predict_packet(original, self.policy, self.posteriors)
        after = predict_packet(restored, self.policy, self.posteriors)
        self.assertEqual(after, before)

    def test_unknown_schema_is_rejected(self):
        record = packet_to_record(self.packet())
        record["schema_version"] = 999
        with self.assertRaisesRegex(ValueError, "unsupported evidence-cache schema"):
            packet_from_record(record)


if __name__ == "__main__":
    unittest.main()
