#!/usr/bin/env python3
"""Lever 4: blend a candidate-trained classifier with the cascade posterior.

Development-only experiment. Measures, out of fold, whether a gradient-boosted
model over evidence/coverage/damage features can improve on the deterministic
posterior when the two are BLENDED (not when the model replaces the policy — an
earlier attempt did that and lost, 77.89 vs 78.55).

Three things make this evaluation honest:

  * The posteriors are refitted inside every fold. Fitting them once on all
    1,000 rows and then scoring "out of fold" would leak the labels through the
    baseline and flatter both arms.
  * Selection is on the challenge's own payoff matrix (mib.decide.POINTS), not
    on accuracy or log loss. The -4 false-approval term is the whole reason the
    hedge exists; a model tuned on accuracy will happily trade it away.
  * Cases settled by a visible adjudicator finding are dropped from model
    TRAINING, because they never reach model inference at runtime. They are
    still scored, via the deterministic path, so the reported total is
    comparable to the baseline.

No case id, filename, or quarantined text is ever a feature.

Usage:
  scripts/sweep_blended_classifier.py --cache CACHE --labels CSV --out JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mib.blend import build_features
from mib.cli import _extract_packet, build_case, evidence_key
from mib.decide import CLASSES, POINTS, decide, fit_posteriors, posterior_for
from mib.evidence_cache import packet_from_record
from mib.policy import Policy

# The feature vocabulary and vector construction now live in mib/blend.py, which
# is inside the container. This script is not — .dockerignore excludes scripts/ —
# so keeping a second copy here is what would cause train/serve skew.

# Estimator settings are shared with scripts/fit_blend_artifact.py. The blend
# weight was selected against THIS estimator; fitting the shipped artifact with
# different hyperparameters silently invalidates that selection.
ESTIMATOR_KWARGS = dict(
    max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
    min_samples_leaf=20, l2_regularization=1.0,
)
CALIBRATION_KWARGS = dict(method="isotonic", cv=3)


def featurize(packet, policy: Policy) -> tuple[dict, str, str]:
    """Return (feature dict, evidence key, bare terminal) for one packet.

    Delegates the vector itself to `mib.blend.build_features` — the SAME
    function the container calls at inference. Keeping a second copy here is how
    train/serve skew gets in: a feature renamed or reordered on one side only
    produces a model that still loads, still predicts, and is quietly wrong.
    """
    if packet.error:
        return {"error": 1.0}, "unreadable", "unreadable"
    fields, agreement = _extract_packet(packet, policy)
    case = build_case(packet.case_id, fields)
    terminal = policy.terminal(case)
    key = evidence_key(terminal, fields)
    return build_features(packet, fields, agreement, case), key, terminal



def score_rows(labels: list[str], preds: list[str]) -> float:
    """Classification score on the evaluator's 80-point scale."""
    raw = sum(POINTS[t][p] for t, p in zip(labels, preds))
    return 80.0 * raw / (8.0 * len(labels))


def false_approvals(labels: list[str], preds: list[str]) -> int:
    return sum(1 for t, p in zip(labels, preds) if t == "DENIED" and p == "APPROVED")


MIN_SUPPORT = 25


def fit_both(rows: list[tuple[str, str, str]]) -> dict[str, dict[str, float]]:
    """Fit conditioned keys and bare terminals into one table.

    Mirrors scripts/fit_runtime_posteriors.py:fit_both, including the support
    floor. Fitting every key regardless of support would give the in-fold
    baseline sharper posteriors than the runtime actually gets, understating it.
    """
    from collections import Counter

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold

    policy = Policy.load()
    truth = {
        row["case_id"]: row["adjudication"]
        for row in csv.DictReader(open(args.labels, newline=""))
    }

    case_ids, feats, keys, terminals = [], [], [], []
    with open(args.cache) as handle:
        for line in handle:
            if not line.strip():
                continue
            packet = packet_from_record(json.loads(line))
            if packet.case_id not in truth:
                continue
            feature, key, terminal = featurize(packet, policy)
            case_ids.append(packet.case_id)
            feats.append(feature)
            keys.append(key)
            terminals.append(terminal)

    names = sorted({k for f in feats for k in f})
    X = np.array([[f.get(n, 0.0) for n in names] for f in feats], dtype=float)
    y = np.array([truth[c] for c in case_ids])
    keys = np.array(keys)
    terminals = np.array(terminals)
    # Settled by a visible finding -> never reaches model inference at runtime.
    settled = np.array([f.get("has_finding", 0.0) > 0 for f in feats])
    print(
        f"{len(y)} cases, {X.shape[1]} features, "
        f"{settled.sum()} finding-settled (excluded from model training)",
        file=sys.stderr,
    )

    weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    per_repeat: dict[float, list[float]] = {w: [] for w in weights}
    fa_by_weight: dict[float, list[int]] = {w: [] for w in weights}

    for repeat in range(args.repeats):
        oof_posterior = np.zeros((len(y), 3))
        oof_model = np.zeros((len(y), 3))
        splitter = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=1000 + repeat
        )
        for train_idx, test_idx in splitter.split(X, y):
            # Posteriors refit inside the fold, so the baseline is not leaky.
            posteriors = fit_both(
                [(keys[i], terminals[i], y[i]) for i in train_idx]
            )
            for position, i in enumerate(test_idx):
                posterior = posterior_for(posteriors, keys[i], terminals[i])
                oof_posterior[i] = [posterior.get(c, 0.0) for c in CLASSES]

            fit_mask = ~settled[train_idx]
            model = CalibratedClassifierCV(
                HistGradientBoostingClassifier(
                    random_state=repeat, **ESTIMATOR_KWARGS
                ),
                **CALIBRATION_KWARGS,
            )
            model.fit(X[train_idx][fit_mask], y[train_idx][fit_mask])
            proba = model.predict_proba(X[test_idx])
            order = [list(model.classes_).index(c) for c in CLASSES]
            oof_model[test_idx] = proba[:, order]

        for weight in weights:
            blended = (1 - weight) * oof_posterior + weight * oof_model
            preds = []
            for i in range(len(y)):
                posterior = {c: blended[i][j] for j, c in enumerate(CLASSES)}
                # The policy's label restriction is a trust boundary, not a
                # tuned number: it is what stops a confident model from
                # approving a terminal the rules forbid. It stays on top of the
                # blend exactly as it sits on top of the posterior at runtime.
                label, _conf, _ev = decide(
                    posterior, policy.allowed_labels(terminals[i])
                )
                preds.append(label)
            per_repeat[weight].append(score_rows(list(y), preds))
            fa_by_weight[weight].append(false_approvals(list(y), preds))

    results = []
    for weight in weights:
        scores = per_repeat[weight]
        results.append({
            "weight": weight,
            "mean": float(np.mean(scores)),
            "se": float(np.std(scores, ddof=1) / np.sqrt(len(scores)))
            if len(scores) > 1 else 0.0,
            "mean_false_approvals": float(np.mean(fa_by_weight[weight])),
            # Per-fold values retained so the false-approval reduction can be
            # tested PAIRED against w=0 on identical splits. Comparing means
            # alone confounds the effect with fold-to-fold variance, which on
            # 1,000 rows is the larger of the two.
            "fa_folds": [int(v) for v in fa_by_weight[weight]],
            "score_folds": [float(v) for v in per_repeat[weight]],
        })

    best = max(results, key=lambda r: r["mean"])
    # One-standard-error rule: prefer the smallest blend weight whose mean is
    # within one SE of the best, so we lean on the policy prior when the model's
    # advantage is not clearly resolved.
    threshold = best["mean"] - best["se"]
    chosen = min(
        (r for r in results if r["mean"] >= threshold),
        key=lambda r: r["weight"],
    )

    print(f"\n{'weight':>7} {'OOF class':>11} {'SE':>7} {'mean FA':>9}")
    for r in results:
        mark = " <- chosen" if r["weight"] == chosen["weight"] else ""
        print(f"{r['weight']:7.1f} {r['mean']:11.3f} {r['se']:7.3f} "
              f"{r['mean_false_approvals']:9.1f}{mark}")
    baseline = next(r for r in results if r["weight"] == 0.0)
    print(f"\nbaseline (w=0, posterior only): {baseline['mean']:.3f}")
    print(f"chosen w={chosen['weight']}: {chosen['mean']:.3f} "
          f"({chosen['mean'] - baseline['mean']:+.3f} classification points)")

    Path(args.out).write_text(json.dumps({
        "features": names,
        "n_cases": int(len(y)),
        "n_finding_settled": int(settled.sum()),
        "folds": args.folds,
        "repeats": args.repeats,
        "results": results,
        "baseline_oof": baseline,
        "chosen": chosen,
    }, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
