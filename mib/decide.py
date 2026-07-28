"""Expected-value decision layer.

scripts/evaluate.py scores adjudications with an asymmetric matrix:

    truth == pred                        ->  8
    pred == NEEDS_REVIEW (truth A or D)  ->  2
    truth == NEEDS_REVIEW, pred A or D   ->  1
    truth APPROVED, pred DENIED          ->  0
    truth DENIED,   pred APPROVED        -> -4     <- catastrophic

Argmax over class probabilities is therefore the wrong decision rule.
NEEDS_REVIEW is a paid hedge worth 25% credit, and APPROVED carries a 12-point
downside swing relative to being correct. Writing p, q, r for
P(APPROVED), P(DENIED), P(NEEDS_REVIEW):

    EV(APPROVED)     = 8p - 4q + 1r
    EV(DENIED)       =      8q + 1r
    EV(NEEDS_REVIEW) = 2p + 2q + 8r

which reduces to: emit APPROVED only when p > q + (7/6)r, emit DENIED only when
q > p/3 + (7/6)r, otherwise hedge to NEEDS_REVIEW. DENIED beats APPROVED
whenever q > (2/3)p — the boundary is deliberately not at p == q.

Confidence is reported as P(the emitted label is correct), which is exactly the
posterior mass on the chosen class. That is the Brier-optimal report and needs
no separate calibration model.
"""

from __future__ import annotations

from collections import defaultdict

CLASSES = ("APPROVED", "DENIED", "NEEDS_REVIEW")

# Raw classification points, indexed [truth][pred]. Mirrors
# scripts/evaluate.py:classification_points exactly — keep in sync.
POINTS = {
    "APPROVED": {"APPROVED": 8.0, "DENIED": 0.0, "NEEDS_REVIEW": 2.0},
    "DENIED": {"APPROVED": -4.0, "DENIED": 8.0, "NEEDS_REVIEW": 2.0},
    "NEEDS_REVIEW": {"APPROVED": 1.0, "DENIED": 1.0, "NEEDS_REVIEW": 8.0},
}


def expected_points(posterior: dict[str, float], pred: str) -> float:
    return sum(posterior.get(t, 0.0) * POINTS[t][pred] for t in CLASSES)


def decide(
    posterior: dict[str, float], allowed: tuple[str, ...] | None = None
) -> tuple[str, float, dict[str, float]]:
    """Choose the label maximising expected classification points.

    Returns (label, confidence, per-label expected points). Confidence is
    P(label is correct) = posterior[label], NOT the expected-value margin —
    the evaluator's Brier term compares confidence against correctness.

    `allowed` restricts which labels the policy permits for this terminal. It is
    a *policy* constraint, deliberately kept out of the posterior: the fitted
    probabilities keep describing what the training data actually did, and the
    memo can state plainly that a rule, not a tuned number, forbade the label.
    Folding the constraint into the posterior instead would hide a judgement
    call inside what looks like a measurement.
    """
    evs = {pred: expected_points(posterior, pred) for pred in CLASSES}
    candidates = tuple(allowed) if allowed else CLASSES
    # Deterministic tie-break: prefer the more conservative label so a tie can
    # never resolve into the -4 bucket.
    order = {"NEEDS_REVIEW": 0, "DENIED": 1, "APPROVED": 2}
    label = min(candidates, key=lambda p: (-evs[p], order[p]))
    return label, float(posterior.get(label, 0.0)), evs


def fit_posteriors(
    rows: list[tuple[str, str]], alpha: float = 1.0
) -> dict[str, dict[str, float]]:
    """Fit class posteriors per cascade terminal from (terminal, truth) pairs.

    Laplace-smoothed with `alpha` so a terminal seen only a few times cannot
    produce a 0.0/1.0 posterior that the EV rule would treat as certainty.

    This is frequency estimation over ~11 policy terminals, not per-case
    memorisation: every terminal is a named policy situation with dozens to
    hundreds of supporting cases, and an unseen terminal falls back to the
    global prior.
    """
    counts: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(CLASSES, 0))
    for terminal, truth in rows:
        if truth in CLASSES:
            counts[terminal][truth] += 1

    posteriors: dict[str, dict[str, float]] = {}
    for terminal, c in counts.items():
        total = sum(c.values()) + alpha * len(CLASSES)
        posteriors[terminal] = {k: (c[k] + alpha) / total for k in CLASSES}

    # Global prior for terminals never seen during fitting.
    grand: dict[str, int] = dict.fromkeys(CLASSES, 0)
    for c in counts.values():
        for k in CLASSES:
            grand[k] += c[k]
    gtotal = sum(grand.values()) + alpha * len(CLASSES)
    posteriors["__prior__"] = {k: (grand[k] + alpha) / gtotal for k in CLASSES}
    return posteriors


def posterior_for(
    posteriors: dict[str, dict[str, float]], key: str, *fallbacks: str
) -> dict[str, float]:
    """Look up a posterior, backing off through progressively coarser keys.

    Conditioning on evidence quality (`clean|sparse`) is sharper than the bare
    terminal (`clean`), but a rare combination may have too little support to
    fit. Backing off keeps such cases on a real distribution rather than the
    global prior.
    """
    for candidate in (key, *fallbacks):
        found = posteriors.get(candidate)
        if found:
            return found
    return posteriors["__prior__"]
