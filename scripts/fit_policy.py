#!/usr/bin/env python3
"""Fit and evaluate the adjudication cascade on ground-truth fields.

This isolates rule-engine quality from extraction quality: it feeds the policy
perfect fields, so whatever it scores is the ceiling the pipeline can approach
but not exceed. Run it before and after any policy change.

5-fold CV, posteriors fitted on the training folds only. One shot at submission
means the variance of the estimate matters as much as its mean, so the report
is mean +/- spread and a change smaller than the spread is not evidence.

Usage:
  python3 scripts/fit_policy.py --labels ../mib-doc-challenge/data/train_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.decide import CLASSES, POINTS, decide, fit_posteriors, posterior_for
from mib.policy import Case, Policy

CLASSIFICATION_SECTION_POINTS = 80.0
CALIBRATION_SECTION_POINTS = 20.0
CLASSIFICATION_MAX_RAW = 8.0


def folds(n: int, k: int) -> list[list[int]]:
    """Deterministic round-robin folds — no RNG, so runs are reproducible."""
    return [[i for i in range(n) if i % k == f] for f in range(k)]


def score(pairs: list[tuple[str, str, float]]) -> dict:
    """pairs: (truth, pred, confidence) -> section scores, mirroring evaluate.py."""
    raw = sum(POINTS[t][p] for t, p, _ in pairs)
    classification = CLASSIFICATION_SECTION_POINTS * raw / (CLASSIFICATION_MAX_RAW * len(pairs))
    brier = sum((c - (1.0 if t == p else 0.0)) ** 2 for t, p, c in pairs) / len(pairs)
    calibration = CALIBRATION_SECTION_POINTS * max(0.0, 1.0 - 2.0 * brier)
    return {
        "accuracy": sum(1 for t, p, _ in pairs if t == p) / len(pairs),
        "classification": classification,
        "calibration": calibration,
        "mean_brier": brier,
        "false_approvals": sum(1 for t, p, _ in pairs if t == "DENIED" and p == "APPROVED"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    policy = Policy.load(args.policy) if args.policy else Policy.load()
    rows = list(csv.DictReader(open(args.labels, newline="")))
    terminals = [policy.terminal(Case.from_row(r)) for r in rows]
    truths = [r["adjudication"] for r in rows]

    # --- cross-validated score ---
    fold_reports, oof = [], [None] * len(rows)
    for held in folds(len(rows), args.k):
        held_set = set(held)
        train = [(terminals[i], truths[i]) for i in range(len(rows)) if i not in held_set]
        post = fit_posteriors(train)
        pairs = []
        for i in held:
            label, conf, _ = decide(posterior_for(post, terminals[i]))
            pairs.append((truths[i], label, conf))
            oof[i] = (truths[i], label, conf)
        fold_reports.append(score(pairs))

    print(f"=== {args.k}-fold CV over {len(rows)} cases (ground-truth fields) ===")
    for key, unit in [("accuracy", "%"), ("classification", "/80"), ("calibration", "/20")]:
        vals = [f[key] for f in fold_reports]
        mean = sum(vals) / len(vals)
        spread = max(vals) - min(vals)
        shown = f"{mean*100:.1f}% +/- {spread*100:.1f}" if unit == "%" else f"{mean:.1f}{unit} +/- {spread:.1f}"
        print(f"  {key:16} {shown}")
    fa = [f["false_approvals"] for f in fold_reports]
    print(f"  {'false_approvals':16} {sum(fa)} total across folds (the -4 bucket)")

    agg = score([o for o in oof if o])
    print(f"\n  out-of-fold total: classification {agg['classification']:.1f}/80"
          f" + calibration {agg['calibration']:.1f}/20"
          f" = {agg['classification'] + agg['calibration']:.1f}/100"
          f"   (extraction 50 not modelled here)")

    # --- terminal table, fitted on everything, for inspection ---
    post_all = fit_posteriors(list(zip(terminals, truths)))
    counts = Counter(terminals)
    print(f"\n=== cascade terminals ===")
    print(f"  {'terminal':22} {'n':>5}  {'P(A)':>6} {'P(D)':>6} {'P(R)':>6}  -> decision")
    for term, n in counts.most_common():
        p = post_all[term]
        label, conf, _ = decide(p)
        print(f"  {term:22} {n:5}  {p['APPROVED']:6.3f} {p['DENIED']:6.3f} "
              f"{p['NEEDS_REVIEW']:6.3f}  -> {label} @ {conf:.2f}")

    # --- confusion ---
    cm = Counter((t, p) for t, p, _ in (o for o in oof if o))
    print(f"\n=== out-of-fold confusion (truth \\ pred) ===")
    print(f"  {'':14}" + "".join(f"{c:>14}" for c in CLASSES))
    for t in CLASSES:
        print(f"  {t:14}" + "".join(f"{cm[(t, p)]:>14}" for p in CLASSES))

    Path("out").mkdir(exist_ok=True)
    Path("out/policy_report.json").write_text(json.dumps(
        {"folds": fold_reports, "out_of_fold": agg,
         "terminals": {k: post_all[k] for k in post_all}}, indent=2))
    print("\nwrote out/policy_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
