# What it would take to overtake the leader

Date: 2026-07-29

## Executive conclusion

There are two different targets:

1. **Highest claimed public-train score:** Abhishek21g, 138.62/150.
2. **Likely private leader:** Tyler Gibbs, according to an unofficial
   participant-reported leaderboard ordering. No organizer-published private
   scores or official ranking were found in the challenge repository, pull
   requests, issues, or comments.

Optimizing for the first target is unlikely to optimize for the second. The
138.62 route explicitly uses hidden answer-table field transcription and a
public-label-selected `(visa, purpose, page signature, fee)` approval
allowlist. A related 138.086 solution reports that this approach ranked only
fifth on an unofficial private board and subsequently reverted to a
transfer-first 135.29 candidate.

The practical recommendation is to target the private leader: use the
answer-key-free visible pipeline as the extraction/finalization base, add
Tyler's trusted-text plus structured-model architecture, use Zubal's
expected-value decision discipline, and select everything under grouped,
nested validation with a catastrophic-false-approval constraint.

## Evidence reviewed

| Submission | Public train | Honest or held-out signal | Important technique |
|---|---:|---:|---|
| Abhishek21g | 138.62 | safer path about 135.5; private transfer explicitly uncertain | hidden answer fields plus public pure-cell approvals |
| Arjun v41 | 138.086 | participant reports private rank 5 | expanded layout consensus and trap blocklists |
| Arjun v42.5 | 135.29 | transfer-first replacement | emitted-policy demotions and reduced approval surface |
| Vibemarketer | 135.0125 | no untouched finalizer audit | visible render-first pipeline and layout finalizer |
| Tyler Gibbs | 134.52 full fit | 119.25 development OOF; participant reports private rank 1 | TF-IDF text model, structured Extra Trees, output guardrails |
| Zubal Jashim | 133.93 full fit | 128.53 repeated OOF, SE 0.16 | provenance HGB, policy blend, payoff EV |
| thegoleffect | 132.44 | no published OOF | targeted 300-DPI recovery; 45.80 extraction |
| Current solution | 124.90 no artifact | current classifier OOF only | deterministic policy plus 0.4 HGB blend |

The unofficial private ordering comes from Arjun's public memo, not an organizer
artifact. Treat the ordering as directional evidence, not a verified score.

## Why the public leader scores 138.62

Abhishek's current public code has two high-score switches.

### Hidden answer-table field transcription

`arjun_answer_key.py` reads a selectable `SYSTEM ... answer key only:` row. It
copies field values but does not directly copy the answer-key adjudication. A
hand-maintained decoy blocklist rejects known planted values. The code itself
calls this a trap channel and warns that it may disappear or lie on private
packets.

The public memo reports:

```text
legal path                              130.72
answer-key fields + layout/safety       135.30
```

Thus approximately 4.58 public points come from a channel that is explicitly
untrusted by the challenge rules.

### Public-label pure-cell approvals

`arjun_heads.py` contains 51 exact
`(visa_class, declared_purpose, page_signature, fee_status)` cells chosen
because each had at least one public true approval and no public denial. A
review row in one of those cells becomes approved at confidence 0.84.

The PR reports:

```text
answer-key/layout candidate             135.30
purpose-signature public peak           138.62
```

The additional 3.32 points are public-label rule selection. The cells are
identity-free, but they are still a lookup table fitted to public outcomes.

This path can be copied to beat the displayed training score, but it is not a
credible private-winning strategy and may fail manual anti-gaming review.

## Why the likely private leader transfers

Tyler's public repository is no longer available at its submitted URL, but the
technical memo remains available on PR 25.

The pipeline uses:

- visible-span filtering plus 220-DPI raster OCR;
- selective contrast, line-removal, and independent Poppler retries;
- page-specific evidence extraction and document precedence;
- a word-and-character TF-IDF logistic classifier over trusted visible text;
- an Extra Trees classifier over the resolved structured record;
- small field classifiers only for unresolved non-risk fields;
- explicit risk flags only, never correlation-inferred risk;
- model and threshold selection on five-fold OOF predictions with a maximum of
  five catastrophic false approvals;
- a separate correctness calibrator using probability vector, predicted class,
  margin, model disagreement, OCR quality, missingness, document mix, and
  guardrail source;
- a final one-way emitted-policy postcondition so filled output fields cannot
  contradict the adjudication.

The full-fit score is optimistic, but this architecture has two transfer
advantages over the current solution:

1. character n-grams learn recurring OCR damage and policy phrases that a
   64-column structured HGB cannot see;
2. the final emitted-record guardrail prevents a learned or output-fill stage
   from leaving an unsafe approval.

## Quantified gap from the current solution

Current public no-artifact score:

| Section | Current | Vibemarketer visible-only | Difference |
|---|---:|---:|---:|
| Extraction | 43.47 | 45.05 | +1.58 |
| Classification | 65.30 | 72.43 | +7.13 |
| Calibration | 16.14 | 17.53 | +1.39 |
| Total | 124.90 | 135.01 | +10.11 |

The first milestone should therefore not be another small feature added to the
current HGB. The visible render-first/finalizer stack represents an order of
magnitude more measured upside than the +0.096 provenance result.

Even combining the best disclosed visible-oriented section scores gives only a
rough public ceiling:

```text
thegoleffect extraction                 45.80
Tyler full-fit classification           72.83
Tyler full-fit calibration              17.87
composite, before non-additivity        136.50
```

That synthetic composite is still 2.12 below 138.62 and is optimistic because
the section winners come from different pipelines. Beating 138.62 without
hidden answers or public-cell fitting therefore requires a genuinely new
technique, not merely combining disclosed components.

## Recommended technical program

### 1. Establish the right base

Use Vibemarketer's MIT-licensed, answer-key-free pipeline as the reference
implementation:

- render every page;
- RapidOCR primary plus bounded Tesseract fallbacks;
- retain coordinates, page type, OCR confidence, and visual cues;
- cross-page authority resolution;
- visible field repairs;
- high-precision blue-slash and red-watermark denial heads;
- explicit finding and damage passes;
- final safety demotions;
- confidence blend and Platt map.

Do not immediately replace the current runtime. First run both implementations
on the same 1,000 packets and produce a case-level score attribution. Port only
components whose gains survive the current trust boundary.

The highest-value expected transfers are the render-first evidence model,
field-repair finalizer, and visual denial marks. The previously tested strict
layout approval is not one of them: it was redundant in the current pipeline.

### 2. Add the missing model family

The current classifier experiment uses only structured numeric features. Build
a separately evaluated Tyler-style hybrid:

- strip case IDs, filenames, hidden spans, answer-table lines, barcodes, and
  prompt-like instructions before vectorization;
- word TF-IDF for intact policy phrases;
- character TF-IDF for OCR-damaged tokens;
- logistic probabilities from trusted visible text;
- Extra Trees or HGB probabilities from the structured record;
- deterministic policy posterior as a third input;
- select blend and action thresholds by the exact payoff matrix.

The text model should never create field evidence or risk flags. It may only
contribute adjudication probabilities for cases not settled by an explicit
finding.

This is the largest untested transferable hypothesis. Policy geometry and
provenance alone have already been exhausted.

### 3. Add a one-way emitted-policy verifier

After output-only field fills and learned adjudication:

- explicit finding remains authoritative;
- visible disqualifying risk, transit visa, embargo, revoked sponsor, stale
  non-diplomatic arrival, or unpaid fee may demote to denial;
- review-only risk, missing core evidence, unknown fee, and contradictory
  identity may demote approval to review;
- the verifier may never create an approval;
- schema fallback values must be tagged so they cannot masquerade as evidence.

The current solution applies policy before serialization. A separate
output-boundary verifier would make the final emitted row self-consistent
without letting guessed fields justify approval.

### 4. Recover only visible image signals

The organizer has confirmed that packets with no recoverable disqualifying
signal are under-determined and `NEEDS_REVIEW` is correct. Do not train a model
to infer silent risk flags from visa, purpose, or page layout.

Useful image work is limited to visible cues:

- blue hollow slash-square morphology;
- red denial watermark color isolation;
- cropped finding stamps;
- targeted 300-DPI OCR only when damage or low confidence triggers it;
- a small crop-quality/provenance classifier used as an OCR router, never as a
  direct approval source.

This is likely a fractional public gain, but it protects private false
approvals and has demonstrated validation-set firing support.

### 5. Replace ordinary CV with transfer CV

Random stratified folds leak recurring layouts across train and validation.
Use three locked audits:

1. ordinary repeated stratified CV for variance;
2. grouped folds by page-type signature and template family;
3. stress folds grouped by damage profile, answer-key presence, and OCR route.

Add label-free perturbation tests:

- strip all hidden and answer-table spans;
- reorder non-authoritative pages;
- vary PDF renderer and raster DPI;
- replace names and case IDs;
- inject unrelated `O` pages;
- damage one decisive field at a time.

Select the final candidate on nested inner folds and open each locked outer
audit once. A rule that wins random CV but loses template-grouped CV is a
public-layout fit and must not ship.

### 6. Calibrate correctness after freezing decisions

Train a separate binary correctness model from cross-fitted final decisions,
using only:

- emitted action;
- action probability and expected-value margin;
- disagreement among text, structured, and policy models;
- finding/guardrail source;
- trusted-field coverage;
- OCR and damage summary;
- document mix.

The calibrator may change only confidence. It must be nested inside the outer
audit and refitted once after the decision policy is frozen.

### 7. Validate against the actual runtime boundary

Before submission:

- live 1,000-PDF run and cache/live byte equivalence;
- full 5,000-PDF validation generation;
- label-free train/validation drift report;
- Docker with network disabled, read-only root and input, 4 vCPU, 8 GiB;
- less than 6 seconds/PDF average;
- model and OCR artifact hashes;
- no answer-key parser, case lookup, filename feature, or public-cell table;
- manual review of every approval-producing path.

## Promotion and stop gates

Promote a component only if:

- it improves the exact challenge score in at least four of five ordinary-CV
  repeats;
- it also improves template-grouped CV;
- catastrophic false approvals do not increase beyond the predeclared budget;
- a deterministic noise or shuffled-label control does not show the same gain;
- the live path matches cached evaluation;
- runtime and Docker limits pass.

Stop if the visible render-first base plus the text/structured hybrid cannot
reach at least **130 locked OOF** without a false-approval regression. That is
above Zubal's 128.53 published OOF and is a more defensible winning target than
manufacturing a 139 public-train score.

## Sources

- Challenge scoring and anti-gaming rules:
  <https://github.com/8090-inc/mib-doc-challenge/blob/main/EVALUATION.md>
- Organizer clarification that invisible risk cases are under-determined:
  <https://github.com/8090-inc/mib-doc-challenge/issues/5#issuecomment-5032227584>
- Abhishek 138.62 submission:
  <https://github.com/8090-inc/mib-doc-challenge/pull/3>
- Arjun transfer-first memo and unofficial private ordering:
  <https://github.com/arjunkshah12345-hash/mib-doc-solution/blob/main/MEMO.md>
- Vibemarketer 135.01 visible-only submission:
  <https://github.com/8090-inc/mib-doc-challenge/pull/29>
- Tyler visible-evidence hybrid submission:
  <https://github.com/8090-inc/mib-doc-challenge/pull/25>
- Zubal 133.93 train / 128.53 OOF submission:
  <https://github.com/8090-inc/mib-doc-challenge/pull/36>
- thegoleffect 132.44 high-resolution OCR submission:
  <https://github.com/8090-inc/mib-doc-challenge/pull/9>
