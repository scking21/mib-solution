# Leader-technique experiment

Date: 2026-07-29

This development-only experiment tested portable techniques disclosed by public
MIB Doc Challenge submissions. It does not use case IDs, filenames, hidden
answer text, answer-key values, or private labels.

## Locked evaluation

- 1,000 cached training packets
- cache SHA-256:
  `70628ff78933af9e2e1c8ad2b370a1cf904d4e12aeae77af734914980f111b`
- labels SHA-256:
  `9c6210df4a600c9520435cf7d79d61d7113795dbf94b0e7ab3e39d237388bc8a`
- five stratified folds repeated with seeds 1000 through 1004
- fold-local posterior fitting
- current calibrated HGB classifier blended at weight 0.4
- finding-settled cases remain entirely deterministic, matching runtime
- catastrophic false approvals are a promotion guardrail
- 24 deterministic noise columns provide a negative control

Extraction does not change in this experiment.

| Candidate | Classification | Calibration | Combined | Mean false approvals | Delta vs blend |
|---|---:|---:|---:|---:|---:|
| Deterministic posterior | 65.044 | 15.992 | 81.036 | 11.6 | +0.338 |
| Current blend | 65.154 | 15.544 | 80.698 | 9.0 | baseline |
| Policy geometry | 65.076 | 16.091 | 81.167 | 15.4 | +0.469 |
| Evidence provenance | 65.236 | 15.558 | 80.794 | 8.8 | +0.096 |
| Noise control | 64.902 | 15.402 | 80.304 | 9.0 | -0.394 |
| Strict layout on blend | 65.154 | 15.544 | 80.698 | 9.0 | 0.000 |

## Decisions

### Reject policy geometry

Fold-local posterior probabilities, action expected values, the expected-value
gap, allowed-label masks, terminal family, and evidence bucket improve
calibration by 0.547 points. They also lose 0.078 classification points and
increase mean catastrophic false approvals by 6.4. The candidate fails the
safety guardrail.

### Keep provenance as research only

Per-field observation count, independent document count, best authority,
native/OCR counts, and conflicts improve classification by 0.082 and combined
classification-plus-calibration by 0.096, while reducing mean false approvals
by 0.2. The combined delta is positive in only three of five repeats. This is
too small and unstable to promote.

### Reject strict layout consensus for this runtime

A literal port selected no packets because a `\s`-based name regex crossed line
boundaries in this pipeline's OCR representation. A predeclared syntax-only
correction selected six packets, all publicly labeled `APPROVED`. The current
posterior already approved all six in every repeat, so the rule changes no
decision, confidence, false approval, or score.

### Negative control passed

Adding deterministic noise loses 0.394 combined points. The harness can
distinguish useful structure from added dimensionality, although the provenance
gain remains below promotion scale.

## Interpretation of public high scores

The clearest published generalization comparison reports 133.93 on the same
1,000 packets used to fit the shipped model and 128.53 under repeated
out-of-fold evaluation. Public scores at or above 133 therefore do not by
themselves establish an unseen or private score at that level.

Portable ingredients include visibility-aware extraction, bounded OCR,
source-authority provenance, cross-page resolution, deterministic handling of
decisive policy evidence, a small calibrated classifier, blending with the
deterministic path, and expected-value action selection.

Public-label-selected layout promotions can lift the public training score
further, but require an untouched labeled split or private evaluation to
establish transfer. Hidden answer tables and public-label trap cells are outside
this solution's trust boundary.

## Reproduce

Main sweep:

```bash
.venv/bin/python scripts/sweep_leader_candidates.py \
  --cache ../handoff-artifacts/leader-techniques-20260729/train-evidence.jsonl \
  --labels ../mib-doc-challenge/data/train_labels.csv \
  --out /tmp/leader-technique-results.json
```

Syntax-only layout probe:

```bash
.venv/bin/python scripts/probe_layout_consensus.py \
  --cache ../handoff-artifacts/leader-techniques-20260729/train-evidence.jsonl \
  --labels ../mib-doc-challenge/data/train_labels.csv \
  --out /tmp/layout-portability-results.json
```

The durable manifests, complete JSON results, and evidence cache remain under:

```text
/Volumes/1/MIB Doc Challenge/handoff-artifacts/leader-techniques-20260729/
```
