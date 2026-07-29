#!/usr/bin/env python3
"""Measure conditional output fills against the current constant fills.

Development-only model selection. Not imported by ``mib/``.

`mib/cli.py` fills an unread field with a single global constant
(``FALLBACK_FIELDS`` / ``FALLBACK_FEE_STATUS``). That is the best *unconditional*
guess, and it is where the bulk of the remaining extraction loss now sits: 100%
of "wrong-but-present" values on the closed-vocabulary fields are valid
vocabulary members, i.e. fills rather than OCR misreads. Vocabulary snapping
therefore has nothing to repair.

This sweep asks the next question: does conditioning the fill on the fields we
DID read beat the global mode? It is scored out of fold, because the leaderboard
scores private validation labels and an in-sample fill table would flatter
itself.

Trust boundary, unchanged from the existing fallbacks: a fill is applied while
serialising, after the adjudication is already decided. It cannot move a
terminal, cannot fire ``fee_unknown``, and cannot create a false approval. The
verification for any promotion is a byte-identical adjudication column.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mib.cli as cli
from mib.evidence_cache import packet_from_record
from mib.policy import DEFAULT_POLICY_PATH, Policy

FILLED_FIELDS = ["species_code", "home_world", "visa_class", "declared_purpose",
                 "fee_status"]
# Candidate conditioning variables, in preference order. Only fields that were
# genuinely READ carry information; a conditioning field that was itself filled
# is a constant and is treated as missing.
CONDITIONS = ["visa_class", "species_code", "home_world", "declared_purpose",
              "fee_status", "sponsor_present", "risk_present"]


def _norm(value) -> str:
    return " ".join(str(value or "").strip().split()).casefold()


def capture(cache: str, policy_path: str, posteriors_path: str) -> dict[str, dict]:
    """Replay, recording which fields were read and which were empty."""
    captured: dict[str, dict[str, str]] = {}
    original = cli._extract_packet

    def recording_extract(packet, policy):
        fields, agreement = original(packet, policy)
        captured[packet.case_id] = {
            name: (value or "") for name, (value, _c) in fields.items()
        }
        return fields, agreement

    cli._extract_packet = recording_extract
    try:
        policy = Policy.load(policy_path)
        with open(posteriors_path) as handle:
            posteriors = json.load(handle)
        rows = {}
        with open(cache) as handle:
            for line in handle:
                if not line.strip():
                    continue
                packet = packet_from_record(json.loads(line))
                rows[packet.case_id] = cli.predict_packet(packet, policy, posteriors)
    finally:
        cli._extract_packet = original
    return {cid: {"read": captured.get(cid, {}), "row": row}
            for cid, row in rows.items()}


def context_of(read: dict[str, str]) -> dict[str, str]:
    """Conditioning context built only from fields that were actually read."""
    ctx = {}
    for name in CONDITIONS:
        if name == "sponsor_present":
            ctx[name] = "y" if read.get("sponsor_id", "") else "n"
        elif name == "risk_present":
            ctx[name] = "y" if read.get("risk_flags", "") else "n"
        else:
            ctx[name] = _norm(read.get(name, "")) or "?"
    return ctx


def fit_table(rows: list[tuple[dict, str]], key: tuple[str, ...],
              minimum: int) -> dict[tuple, str]:
    """Modal truth value per conditioning cell, kept only above a support floor."""
    buckets: dict[tuple, Counter] = defaultdict(Counter)
    for ctx, truth in rows:
        buckets[tuple(ctx[k] for k in key)][truth] += 1
    table = {}
    for cell, counter in buckets.items():
        value, count = counter.most_common(1)[0]
        if count >= minimum:
            table[cell] = value
    return table


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument(
        "--posteriors",
        default=str(Path(__file__).resolve().parent.parent / "rules" / "posteriors.json"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-support", type=int, default=8)
    args = parser.parse_args()

    with open(args.truth, newline="") as handle:
        truth = {row["case_id"]: row for row in csv.DictReader(handle)}
    captured = capture(args.cache, args.policy, args.posteriors)

    weights = {"species_code": 6, "home_world": 5, "visa_class": 5,
               "declared_purpose": 3, "fee_status": 4}
    total_max = 43 * len(truth)

    print(f"{'field':<17}{'fills':>7}{'const':>8}{'cond':>8}{'key':>34}{'OOF pts':>10}")
    grand = 0.0
    for field in FILLED_FIELDS:
        population = [
            cid for cid, entry in captured.items()
            if not entry["read"].get(field, "")
        ]
        if not population:
            continue
        rows = [
            (context_of(captured[cid]["read"]), _norm(truth[cid][field]))
            for cid in population
        ]
        constant = _norm(
            cli.FALLBACK_FEE_STATUS if field == "fee_status"
            else cli.FALLBACK_FIELDS.get(field, "")
        )
        const_hits = sum(1 for _c, t in rows if t == constant)

        candidate_keys = [(c,) for c in CONDITIONS if c != field]
        candidate_keys += [("visa_class", "sponsor_present"),
                           ("visa_class", "species_code")]
        best = (None, const_hits)
        for key in candidate_keys:
            hits = 0
            for fold in range(args.folds):
                train = [r for i, r in enumerate(rows) if i % args.folds != fold]
                test = [r for i, r in enumerate(rows) if i % args.folds == fold]
                table = fit_table(train, key, args.min_support)
                for ctx, t in test:
                    guess = table.get(tuple(ctx[k] for k in key), constant)
                    hits += guess == t
            if hits > best[1]:
                best = (key, hits)

        gained = (best[1] - const_hits) * weights[field] / total_max * 50
        grand += gained
        print(f"{field:<17}{len(population):>7}{const_hits:>8}{best[1]:>8}"
              f"{str(best[0] or '-'):>34}{gained:>+10.3f}")
    print(f"{'TOTAL':<17}{'':>7}{'':>8}{'':>8}{'':>34}{grand:>+10.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
