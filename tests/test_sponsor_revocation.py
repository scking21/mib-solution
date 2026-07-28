"""Regression tests for revoked-sponsor handling, public and inferred.

The inferred list in `rules/policy.yaml` is the output of a stated rule rather
than a hand-picked set of ids, so the load-bearing test here is the last one:
it re-runs the derivation against the labels and fails if the committed list
and the rule ever disagree. Without it the yaml could silently drift into
memorisation, which is exactly the thing the challenge penalises.
"""

import csv
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mib.cli import _extract_packet, build_case
from mib.ingest import Packet, Page
from mib.policy import Case, Policy

LABELS = (
    Path(__file__).resolve().parents[2]
    / "mib-doc-challenge" / "data" / "train_labels.csv"
)


def case(**kwargs) -> Case:
    base = dict(
        case_id="MIB-TEST",
        applicant_name="Test Applicant",
        species_code="ARCTURIAN",
        home_world="Barnard-c",
        visa_class="XW-1",
        sponsor_id="SPN-1234",
        arrival_date="2026-05-01",
        declared_purpose="research",
        risk_flags="none",
        fee_status="paid",
    )
    base.update(kwargs)
    return Case(**base)


class RevokedSponsorTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy.load()

    def test_public_and_inferred_ids_both_revoke_a_non_dip_packet(self):
        for sponsor in ("SPN-0007", "SPN-0139", "SPN-4040",
                        "SPN-2718", "SPN-7331", "SPN-9090"):
            with self.subTest(sponsor=sponsor):
                self.assertTrue(
                    self.policy.is_revoked_sponsor(case(sponsor_id=sponsor))
                )

    def test_an_ordinary_sponsor_does_not_revoke(self):
        self.assertFalse(self.policy.is_revoked_sponsor(case(sponsor_id="SPN-1234")))

    def test_dip1_is_exempt_from_both_lists(self):
        # A diplomatic applicant needs no sponsor, so a revoked id is moot — and
        # the inferred list was derived over non-DIP-1 packets only, so applying
        # it to DIP-1 would be extrapolating past its own evidence.
        for sponsor in ("SPN-0007", "SPN-9090"):
            with self.subTest(sponsor=sponsor):
                self.assertFalse(
                    self.policy.is_revoked_sponsor(
                        case(sponsor_id=sponsor, visa_class="DIP-1")
                    )
                )

    def test_document_stated_revocation_revokes_an_unlisted_sponsor(self):
        self.assertTrue(
            self.policy.is_revoked_sponsor(
                case(sponsor_id="SPN-5555", sponsor_revoked_by_document=True)
            )
        )

    def test_public_and_inferred_lists_stay_disjoint(self):
        self.assertEqual(
            set(),
            self.policy.revoked_sponsors & self.policy.inferred_revoked_sponsors,
        )

class DocumentStatedRevocationTests(unittest.TestCase):
    """The visible-text path: `Reason: Revoked sponsor: SPN-2718.`"""

    def setUp(self):
        self.policy = Policy.load()

    def extract(self, *pages):
        packet = Packet("MIB-TEST", "memory.pdf", pages=list(pages))
        fields, _ = _extract_packet(packet, self.policy)
        return fields

    def test_stated_id_is_recovered_with_either_separator(self):
        for line in (
            "Finding: DENIED. Reason: Revoked sponsor: SPN-2718.",
            "Reason: Revoked sponsor. SPN-2718.",          # OCR turns ':' into '.'
            "reason: revoked sponsor SPN-2718",            # and drops it entirely
        ):
            with self.subTest(line=line):
                fields = self.extract(Page(1, text=f"Manual Adjudicator Note\n{line}"))
                self.assertEqual(fields["revoked_sponsor_stated"][0], "SPN-2718")

    def test_ocr_damage_to_the_noun_does_not_lose_the_revocation(self):
        # Real variants observed across the 18 training packets that state a
        # revocation: the noun is corrupted far more often than the verb.
        for line in (
            "Revoked sponser: SPN-2718.",
            "Reasar:: Revoked sponges; SPN-2718.",
            "Reason: Revoked sponsor. SPN-2718. SCAN TAB",
        ):
            with self.subTest(line=line):
                fields = self.extract(Page(1, text=f"Manual Adjudicator Note\n{line}"))
                self.assertEqual(fields["revoked_sponsor_stated"][0], "SPN-2718")

    def test_a_revocation_with_no_readable_id_revokes_nothing(self):
        fields = self.extract(Page(
            1, text="Manual Adjudicator Note\nSponsor ID: SPN-2718\nRessor: Revoked sponsor. SPN",
        ))
        self.assertEqual(fields["revoked_sponsor_stated"][0], "")
        self.assertFalse(build_case("MIB-TEST", fields).sponsor_revoked_by_document)

    def test_matching_id_revokes_and_a_mismatched_one_does_not(self):
        for stated, sponsor, expected in (
            ("SPN-2718", "SPN-2718", True),
            ("SPN-9999", "SPN-2718", False),
        ):
            with self.subTest(stated=stated, sponsor=sponsor):
                fields = self.extract(Page(
                    1,
                    text=(
                        "Manual Adjudicator Note\n"
                        f"Sponsor ID: {sponsor}\n"
                        f"Reason: Revoked sponsor: {stated}"
                    ),
                ))
                case = build_case("MIB-TEST", fields)
                self.assertEqual(case.sponsor_revoked_by_document, expected)

    def test_an_unlisted_sponsor_is_revoked_by_its_own_document(self):
        # The whole point: this id is on neither list, public or inferred.
        fields = self.extract(Page(
            1,
            text=(
                "Manual Adjudicator Note\n"
                "Sponsor ID: SPN-5555\n"
                "Reason: Revoked sponsor: SPN-5555"
            ),
        ))
        case = build_case("MIB-TEST", fields)
        case.visa_class = "XW-1"
        self.assertTrue(self.policy.is_revoked_sponsor(case))

    def test_a_quarantined_revocation_never_reaches_the_extractor(self):
        fields = self.extract(Page(
            1,
            text="Manual Adjudicator Note\nSponsor ID: SPN-5555",
            quarantined="Reason: Revoked sponsor: SPN-5555",
            reasons=["white_text"],
        ))
        self.assertEqual(fields["revoked_sponsor_stated"][0], "")
        self.assertFalse(build_case("MIB-TEST", fields).sponsor_revoked_by_document)


class DerivationRuleTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy.load()

    @unittest.skipUnless(LABELS.exists(), "training labels not available")
    def test_committed_inferred_list_matches_the_stated_derivation(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from derive_revoked_sponsors import MIN_SUPPORT, derive

        with open(LABELS, newline="") as handle:
            rows = list(csv.DictReader(handle))

        derived = set(derive(rows, MIN_SUPPORT))
        self.assertEqual(
            derived,
            self.policy.revoked_sponsors | self.policy.inferred_revoked_sponsors,
            "rules/policy.yaml has drifted from scripts/derive_revoked_sponsors.py",
        )

    @unittest.skipUnless(LABELS.exists(), "training labels not available")
    def test_the_threshold_sits_in_an_empty_band_of_the_support_distribution(self):
        # If a private-data refresh ever fills in the 3..10 support range, the
        # threshold stops being free and this rule needs re-justifying.
        from collections import Counter

        from derive_revoked_sponsors import tally

        with open(LABELS, newline="") as handle:
            rows = list(csv.DictReader(handle))
        support = Counter(sum(c.values()) for c in tally(rows).values())
        self.assertEqual(
            [], [n for n in support if 3 <= n <= 10],
            f"support distribution is no longer bimodal: {sorted(support.items())}",
        )


if __name__ == "__main__":
    unittest.main()
