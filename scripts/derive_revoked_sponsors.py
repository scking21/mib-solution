#!/usr/bin/env python3
"""Derive the inferred revoked-sponsor list, and prove it is a rule not a lookup.

FIELD_MANUAL.md names three revoked sponsors and then says "Other revoked
sponsors may appear in examples." This script recovers those others from
`train_labels.csv` by a stated rule rather than by hand-picking ids:

    a sponsor id is inferred-revoked when it appears on at least
    MIN_SUPPORT non-DIP-1 packets and *every one* of them is DENIED

Two properties make this policy inference rather than memorisation, and the
script prints the evidence for both:

  * **Separation.** The qualifying ids are not a slice of a continuum. Sponsor
    frequency falls off a cliff immediately below the threshold, so the rule is
    insensitive to where exactly the threshold sits.
  * **Out-of-fold recovery.** Deriving the list on four fifths of the corpus and
    scoring the held-out fifth shows the rule finds the same ids from a subset
    and predicts unseen packets correctly. A memorised lookup cannot do that.

DIP-1 packets are excluded throughout because `Policy.is_revoked_sponsor`
exempts them: a diplomatic applicant needs no sponsor, so a revoked id is moot.

Run:
    ./.venv/bin/python scripts/derive_revoked_sponsors.py \
        --labels ../mib-doc-challenge/data/train_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict

# Named in FIELD_MANUAL.md; listed here only so the report can separate what the
# manual already gives us from what the rule recovers on its own.
PUBLIC = ("SPN-0007", "SPN-0139", "SPN-4040")

# Chosen to sit inside the empty band of the support distribution, not tuned to
# an outcome. Support over non-DIP-1 packets is 644 ids at n=1, 21 at n=2, then
# *nothing at all* until n=11 (1), n=13 (3), n=14 (1), n=15 (1). Any k in [3, 11]
# therefore selects the identical six ids; k=6 is the midpoint of the gap, and is
# additionally the smallest k at which every inferred id is still recovered from
# every 4/5 subsample (at k>=8 a 20% holdout can push an n=11 id below threshold).
MIN_SUPPORT = 6
FOLDS = 5


def load(labels_path: str) -> list[dict]:
    with open(labels_path, newline="") as handle:
        return list(csv.DictReader(handle))


def tally(rows) -> dict[str, dict[str, int]]:
    """Adjudication counts per sponsor id over non-DIP-1 packets."""
    counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"APPROVED": 0, "DENIED": 0, "NEEDS_REVIEW": 0}
    )
    for row in rows:
        if row.get("visa_class") == "DIP-1":
            continue
        sponsor = (row.get("sponsor_id") or "").strip()
        adjudication = row.get("adjudication")
        if sponsor and adjudication in counts[sponsor]:
            counts[sponsor][adjudication] += 1
    return counts


def derive(rows, min_support: int = MIN_SUPPORT) -> list[str]:
    """The rule itself. Everything else in this file only measures it."""
    return sorted(
        sponsor
        for sponsor, count in tally(rows).items()
        if sum(count.values()) >= min_support
        and count["DENIED"] == sum(count.values())
    )


def fold_of(case_id: str, folds: int = FOLDS) -> int:
    """Stable hash-based fold assignment, so the split does not depend on order."""
    digest = hashlib.sha256(case_id.encode()).digest()
    return int.from_bytes(digest[:4], "big") % folds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
    args = parser.parse_args()

    rows = load(args.labels)
    counts = tally(rows)

    print(f"non-DIP-1 packets: {sum(sum(c.values()) for c in counts.values())}")
    print(f"distinct non-DIP-1 sponsor ids: {len(counts)}\n")

    print("sponsor ids by support (top 10) — note where the cliff falls:")
    ranked = sorted(counts.items(), key=lambda kv: -sum(kv[1].values()))
    for sponsor, count in ranked[:10]:
        total = sum(count.values())
        pure = "100% DENIED" if count["DENIED"] == total else (
            f"{count['DENIED']}D/{count['APPROVED']}A/{count['NEEDS_REVIEW']}R"
        )
        tag = "  [public]" if sponsor in PUBLIC else ""
        print(f"  {sponsor}  n={total:3d}  {pure}{tag}")

    print(f"\nthreshold sweep (rule: n >= k and 100% DENIED):")
    for k in range(4, 16):
        found = derive(rows, k)
        print(f"  k={k:2d} -> {len(found)} ids: {' '.join(found)}")

    derived = derive(rows, args.min_support)
    inferred = [s for s in derived if s not in PUBLIC]
    print(f"\nderived at k={args.min_support}: {derived}")
    print(f"of which not in the public manual: {inferred}")

    print(f"\nout-of-fold recovery ({FOLDS} folds, hashed by case id):")
    total_held, total_denied, recovered_every_fold = 0, 0, True
    for fold in range(FOLDS):
        train = [r for r in rows if fold_of(r["case_id"]) != fold]
        held = [r for r in rows if fold_of(r["case_id"]) == fold]
        fold_list = set(derive(train, args.min_support))
        if not set(inferred) <= fold_list:
            recovered_every_fold = False
        caught = [
            r for r in held
            if r.get("visa_class") != "DIP-1"
            and (r.get("sponsor_id") or "").strip() in fold_list
        ]
        denied = sum(1 for r in caught if r["adjudication"] == "DENIED")
        total_held += len(caught)
        total_denied += denied
        missing = sorted(set(inferred) - fold_list) or "-"
        print(
            f"  fold {fold}: list={len(fold_list)} ids, held-out packets caught="
            f"{len(caught):3d}, truly DENIED={denied:3d} "
            f"({denied / len(caught) * 100 if caught else 0:.1f}%), missing={missing}"
        )

    print(
        f"\nout-of-fold total: {total_denied}/{total_held} caught packets are DENIED "
        f"({total_denied / total_held * 100 if total_held else 0:.1f}%)"
    )
    print(
        "every inferred id recovered from every 4/5 subset: "
        f"{'YES' if recovered_every_fold else 'NO'}"
    )


if __name__ == "__main__":
    main()
