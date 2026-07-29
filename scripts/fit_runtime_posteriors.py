#!/usr/bin/env python3
"""Fit cascade posteriors on the pipeline's OWN extracted fields.

Why not ground-truth fields (scripts/fit_policy.py): those posteriors describe a
world where extraction is perfect. At runtime it is not, so every terminal is
contaminated by cases that would have landed elsewhere had extraction worked —
most damagingly `clean`, which collects every case whose disqualifying evidence
we failed to read. Fitting on ground truth therefore reports
P(APPROVED | clean) = 0.839 when the real runtime value is much lower, and the
EV rule confidently approves cases it should hedge on. That is precisely the
-4 bucket.

Fitting on extracted fields makes the posteriors describe the pipeline that
actually runs, so the EV layer can price its own extraction failures. Improving
extraction later simply re-fits to a sharper distribution.

This is not label leakage: the model is ~11 policy-terminal frequencies fitted
on training labels, which is what the training split is for. No case id is
memorised, and unseen terminals fall back to the global prior.

Usage:
  python3 scripts/fit_runtime_posteriors.py --pdf-dir ../mib-doc-challenge/data/train \
      --labels ../mib-doc-challenge/data/train_labels.csv
  python3 scripts/fit_runtime_posteriors.py --cache out/train-evidence.jsonl \
      --labels ../mib-doc-challenge/data/train_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.cli import _extract_packet, build_case, evidence_key
from mib.decide import CLASSES, POINTS, decide, fit_posteriors, posterior_for
from mib.evidence_cache import packet_from_record
from mib.ingest import load_packet
from mib.policy import Policy

_POLICY: Policy | None = None


def _init() -> None:
    global _POLICY
    _POLICY = Policy.load()


def terminal_for_packet(packet, policy: Policy) -> tuple[str, str, str]:
    """(case_id, evidence-conditioned key, bare terminal) for one packet."""
    case_id = packet.case_id
    try:
        if packet.error:
            return case_id, "unreadable", "unreadable"
        fields, _ = _extract_packet(packet, policy)
        if not fields:
            return case_id, "unreadable", "unreadable"

        # Same Case construction as the runtime, by construction — see build_case.
        terminal = policy.terminal(build_case(case_id, fields))
        return case_id, evidence_key(terminal, fields), terminal
    except Exception as exc:
        print(f"warn: {case_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return case_id, "unreadable", "unreadable"


def terminal_for(pdf_path: str) -> tuple[str, str, str]:
    """Worker entrypoint for an uncached PDF."""
    case_id = Path(pdf_path).stem
    packet = load_packet(pdf_path, case_id)
    return terminal_for_packet(packet, _POLICY)


def folds(n: int, k: int) -> list[list[int]]:
    return [[i for i in range(n) if i % k == f] for f in range(k)]


def main() -> int:
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf-dir")
    source.add_argument(
        "--cache",
        help="versioned JSONL from scripts/cache_evidence.py",
    )
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="rules/posteriors.json")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    # `_POLICY` is only initialised inside worker processes; the CV and report
    # loops below run in the parent, so they need their own instance.
    policy = Policy.load()

    truth = {r["case_id"]: r["adjudication"]
             for r in csv.DictReader(open(args.labels, newline=""))}
    if args.cache:
        print(f"replaying cached terminals from {args.cache}...", file=sys.stderr)
        results = []
        with open(args.cache) as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    packet = packet_from_record(json.loads(line))
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    raise SystemExit(f"{args.cache}:{line_number}: {exc}") from exc
                results.append(terminal_for_packet(packet, policy))
    else:
        pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))
        print(f"extracting terminals for {len(pdfs)} packets...", file=sys.stderr)
        with ProcessPoolExecutor(max_workers=4, initializer=_init) as pool:
            results = list(pool.map(terminal_for, [str(p) for p in pdfs], chunksize=16))

    # (evidence-conditioned key, bare terminal, truth) per case
    triples = [(k, term, truth[c]) for c, k, term in results if c in truth]
    print(f"matched {len(triples)} labelled cases\n", file=sys.stderr)

    # A conditioned bucket needs enough support to be worth trusting over its
    # parent terminal; below this the runtime backs off to the bare terminal.
    MIN_SUPPORT = 25

    def fit_both(rows: list[tuple[str, str, str]]) -> dict[str, dict[str, float]]:
        """Fit conditioned keys and bare terminals into one table."""
        key_counts = Counter(k for k, _, _ in rows)
        fitted = fit_posteriors(
            [(k, t) for k, _, t in rows if key_counts[k] >= MIN_SUPPORT]
        )
        fitted.update({
            term: dist
            for term, dist in fit_posteriors([(term, t) for _, term, t in rows]).items()
            if term != "__prior__"
        })
        return fitted

    # --- cross-validated view of what these posteriors are worth ---
    idx = list(range(len(triples)))
    raw = 0.0
    briers: list[float] = []
    cm: Counter = Counter()
    for held in folds(len(idx), args.k):
        hs = set(held)
        post = fit_both([triples[i] for i in idx if i not in hs])
        for i in held:
            key, terminal, t = triples[i]
            # Same policy constraint the runtime applies, or the CV would
            # report a score for a pipeline that does not exist.
            label, conf, _ = decide(
                posterior_for(post, key, terminal), policy.allowed_labels(terminal)
            )
            raw += POINTS[t][label]
            briers.append((conf - (1.0 if t == label else 0.0)) ** 2)
            cm[(t, label)] += 1
    pairs = triples  # naming below

    n = len(pairs)
    classification = 80 * raw / (8 * n)
    mean_brier = sum(briers) / len(briers)
    calibration = 20 * max(0.0, 1 - 2 * mean_brier)
    fa = cm[("DENIED", "APPROVED")]
    print(f"=== {args.k}-fold CV on RUNTIME-extracted fields ({n} cases) ===")
    print(f"  classification        {classification:6.2f} / 80")
    print(f"  calibration           {calibration:6.2f} / 20")
    print(f"  accuracy              {sum(cm[(c, c)] for c in CLASSES)/n:6.1%}")
    print(f"  false approvals       {fa:6}   (the -4 bucket)")

    print(f"\n  {'key':30} {'n':>5}  {'P(A)':>6} {'P(D)':>6} {'P(R)':>6}  -> decision")
    final = fit_both(pairs)
    counts = Counter(k for k, _, _ in pairs)
    for key, count in counts.most_common():
        if key not in final:
            continue  # below MIN_SUPPORT; backs off to its terminal at runtime
        p = final[key]
        label, conf, _ = decide(p, policy.allowed_labels(key.split("|")[0]))
        print(f"  {key:30} {count:5}  {p['APPROVED']:6.3f} {p['DENIED']:6.3f} "
              f"{p['NEEDS_REVIEW']:6.3f}  -> {label} @ {conf:.2f}")

    Path(args.out).write_text(json.dumps(final, indent=2, sort_keys=True))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
