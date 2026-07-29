#!/usr/bin/env python3
"""Replay cached trusted evidence through the current extractor and policy."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.cli import FIELD_ORDER, predict_packet
from mib.evidence_cache import packet_from_record
from mib.policy import DEFAULT_POLICY_PATH, Policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument(
        "--posteriors",
        default=str(Path(__file__).resolve().parent.parent / "rules" / "posteriors.json"),
    )
    args = parser.parse_args()

    policy = Policy.load(args.policy)
    with open(args.posteriors) as handle:
        posteriors = json.load(handle)

    rows: dict[str, dict] = {}
    with open(args.cache) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                packet = packet_from_record(json.loads(line))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise SystemExit(f"{args.cache}:{line_number}: {exc}") from exc
            if packet.case_id in rows:
                raise SystemExit(f"{args.cache}:{line_number}: duplicate {packet.case_id}")
            rows[packet.case_id] = predict_packet(packet, policy, posteriors)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w") as handle:
        for case_id in sorted(rows):
            row = rows[case_id]
            handle.write(json.dumps({key: row[key] for key in FIELD_ORDER}) + "\n")
    os.replace(temporary, output)
    print(f"replayed {len(rows)} packets to {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
