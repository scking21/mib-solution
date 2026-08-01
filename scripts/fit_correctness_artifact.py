#!/usr/bin/env python3
"""Fit the shipped correctness calibrator from the sweep's OOF dumps.

This implements the *predeclared* final-fit construction recorded in
`research.json`, verbatim and without choice:

    average the five leakage-safe OOF feature vectors per case, use mean OOF
    correctness as the soft target, fit one Ridge(alpha=10.0) on exactly 1,000
    case-level rows.

Why an average rather than a single fold's vectors. The sweep's features are
out-of-fold constructs: `policy_posterior` and `model_probability` come from
models that never saw the row. The runtime has no folds — it produces one
in-sample vector per case. Averaging the five OOF vectors is the declared bridge
between the two, and it is the single place where train/serve skew could hide,
which is why the construction was fixed in advance rather than chosen after
seeing scores.

Usage:
  # 1. dump the OOF vectors (~15 min)
  .venv/bin/python scripts/sweep_trusted_text_classifier.py \
      --cache ../handoff-artifacts/leader-techniques-20260729/train-evidence.jsonl \
      --labels ../mib-doc-challenge/data/train_labels.csv \
      --out /tmp/mib-sweep.json --folds 5 --repeats 5 --splitter stratified \
      --dump-calibration /tmp/mib-calibration.npz

  # 2. fit and write the artifact
  .venv/bin/python scripts/fit_correctness_artifact.py \
      --dump /tmp/mib-calibration.npz --out rules/correctness.json

Then paste the printed sha256 into `mib.cli.CORRECTNESS_SHA256`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.calibrate import FEATURE_ORDER

# Predeclared. Do not tune: the +0.633 selection recorded in results.tsv is only
# valid for this estimator.
RIDGE_ALPHA = 10.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    from sklearn.linear_model import Ridge

    data = np.load(args.dump, allow_pickle=False)
    features = data["features"]        # (repeats, cases, columns)
    correctness = data["correctness"]  # (repeats, cases)

    dumped_order = tuple(str(name) for name in data["feature_order"])
    if dumped_order != FEATURE_ORDER:
        raise SystemExit(
            "dump was produced against a different FEATURE_ORDER; refusing to "
            "fit coefficients that would be scored against the wrong columns"
        )
    if features.shape[2] != len(FEATURE_ORDER):
        raise SystemExit(
            f"dump has {features.shape[2]} columns, "
            f"FEATURE_ORDER declares {len(FEATURE_ORDER)}"
        )
    if features.shape[:2] != correctness.shape:
        raise SystemExit("features and correctness disagree on shape")

    repeats, cases, _ = features.shape
    mean_features = features.mean(axis=0)
    mean_correctness = correctness.mean(axis=0)
    if not np.isfinite(mean_features).all():
        raise SystemExit("averaged features contain non-finite values")

    model = Ridge(alpha=RIDGE_ALPHA)
    model.fit(mean_features, mean_correctness)

    artifact = {
        "schema": "mib.correctness.v1",
        "estimator": f"Ridge(alpha={RIDGE_ALPHA})",
        "feature_order": list(FEATURE_ORDER),
        "coef": [float(value) for value in model.coef_],
        "intercept": float(model.intercept_),
        "provenance": {
            "construction": "predeclared: mean of OOF feature vectors, "
                            "mean OOF correctness as soft target",
            "repeats": int(repeats),
            "training_rows": int(cases),
            "dump_sha256": hashlib.sha256(args.dump.read_bytes()).hexdigest(),
        },
    }

    # Sorted keys and a trailing newline so the digest is reproducible.
    payload = json.dumps(artifact, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload)

    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    fitted = mean_features @ np.asarray(artifact["coef"]) + artifact["intercept"]
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print(f"rows={cases} repeats={repeats} features={len(FEATURE_ORDER)}")
    print(
        f"in-sample fit: mean={fitted.mean():.4f} "
        f"min={fitted.min():.4f} max={fitted.max():.4f} "
        f"target_mean={mean_correctness.mean():.4f}"
    )
    print(f"\nCORRECTNESS_SHA256 = \"{digest}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
