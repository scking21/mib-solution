# DeepSeek full evaluation

This document records the model-search work performed before deciding whether a
runtime change was safe to submit. The official public-training reference is
the native pipeline evaluated on all 1,000 PDFs:

| Section | Score |
|---|---:|
| Field extraction | 43.56 / 50 |
| Classification | 69.10 / 80 |
| Calibration | 16.34 / 20 |
| Total | **129.0034 / 150** |
| Catastrophic false approvals | 8 |

## Comparability boundary

The experiments below use the trusted evidence cache and evaluate only a
structural classification-plus-calibration proxy. Their scores are not
comparable to 129.0034 because they do not rerun the complete PDF extraction
and OCR path. The runtime-equivalent sweep uses the existing 64-feature
`mib.blend.build_features` vector, but its structural scores are still not
official submission scores.

## Results

The locked structural baseline scored 77.6718 with 8 false approvals.

| Candidate | Locked proxy score | False approvals |
|---|---:|---:|
| MLP, 32 hidden units, structural categorical features | 79.1516 | 2 |
| Nested logistic/RF/ExtraTrees search | 78.3654 | 4 |
| Posterior baseline | 77.6718 | 8 |
| FeatureHasher, 512 features | 76.4668 | 4 |
| MLP, 64x32 hidden units | 75.0111 | 4 |
| Binary bag-of-words, word 1-2 grams | 68.3347 | 9 |
| TF-IDF, word 1-2 grams | 66.6008 | 2 |
| HashingVectorizer text model | 58.5157 | 0 |

The runtime-equivalent MLP sweep used five outer folds repeated three times:

| MLP blend weight | Mean proxy score | Mean false approvals |
|---:|---:|---:|
| 0.0, posterior only | 81.1091 | 11.33 |
| 0.1 | 81.1934 | 10.33 |
| 0.2 | 81.1763 | 10.00 |
| 0.3 | 80.8826 | 9.67 |
| 0.4 | 79.9914 | 10.00 |
| 1.0, direct MLP | 59.3290 | 26.67 |

The small 0.1 blend difference is proxy noise until confirmed by the official
full-pipeline evaluator. Direct MLP replacement is clearly unsafe in this
feature space.

## Decision

No candidate is integrated into the runtime model. The richer structural MLP
and forest results are useful research leads, but they were not trained on the
same runtime representation as the shipped artifact. The runtime-equivalent
MLP did not establish an official score improvement, and the complete native
baseline remains the only directly comparable result.

DeepSeek was used as an advisory reviewer. Its metric and ranking claims were
checked against the recorded measurements; unsupported comparisons were
corrected before this conclusion was written.

## Validation performed

- `pytest tests/ -q`: 160 passed, 55 subtests passed.
- Native pipeline: 1,000 prediction rows, zero missing cases.
- Official evaluator: 129.0034 / 150, zero invalid or duplicate records.
- Runtime-equivalent MLP: 5-fold outer validation repeated three times.

This is experiment documentation only. It intentionally makes no runtime,
dependency, artifact, or model-serialization change.
