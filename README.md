# MIB Doc Challenge — offline adjudication pipeline

Reads a directory of multi-page PDF case packets and emits one adjudication per
packet: nine extracted fields, an APPROVED / DENIED / NEEDS_REVIEW decision, and a
calibrated confidence.

Runs fully offline on CPU. No LLM, VLM, or network call at inference time.

**119.33 / 150** on the 1,000-case public training set, scored with the
challenge's own `scripts/evaluate.py`:

| Section | Score |
|---|---|
| Field extraction | 41.70 / 50 |
| Classification | 62.36 / 80 |
| Confidence calibration | 15.27 / 20 |
| **Total** | **119.33 / 150** |
| Catastrophic false approvals | 14 |

0.82 s/PDF over the 5,000-case validation set against a 6 s budget. 0.86 GiB
image against a 4 GiB cap. Two independent runs are byte-identical.

## Run it

```bash
docker build --platform linux/amd64 -t mib-submission .

docker run --rm --network none \
  --cpus 4 --memory 8g --pids-limit 512 \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,size=2g \
  -v /path/to/pdfs:/data/pdfs:ro \
  -v /path/to/out:/data/out:rw \
  mib-submission /data/pdfs /data/out/predictions.jsonl
```

`--platform linux/amd64` is load-bearing: this builds on arm64 but the graders run
x86_64, and an arm64-only image scores zero.

Locally, without Docker:

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m mib.cli <input_pdf_dir> <output_path>
```

Needs Tesseract and Poppler on `PATH` for the OCR fallback.

## How it works

Five stages. The design driver is that this corpus actively fights extraction:
22.4% of packets carry an injected fake answer key whose *field values are 93.2%
correct* but whose *adjudication is 0% correct*. Trusting hidden text is therefore
rewarded on the extraction score and punished at −4 on classification. The bait
and the punishment sit on different scoring axes.

| Module | Responsibility |
|---|---|
| `mib/ingest.py` | Parse PDFs and enforce the trust boundary. Every glyph is classified visible or quarantined at parse time — white-on-white, sub-2pt, outside the page crop — and downstream code only ever sees visible text. Visible answer keys are redacted too, since the field manual lists them as untrusted regardless of how they are rendered. |
| `mib/ocr.py` | OCR fallback, gated behind a text-sufficiency check (71.7% of pages parse without it). Three unioned passes: baseline `--psm 3`, an eroded render that reconnects stroke-damaged glyphs, and a sparse `--psm 11` pass for speckled forms that psm 3 discards as picture blocks. Unioned rather than substituted because each is strictly better on some pages. |
| `mib/extract.py` | Per-field extraction. Distinctive closed enums are scanned page-wide; ambiguous vocabularies need label anchoring ("paid" is a substring of "unpaid"). Fuzzy matching repairs OCR damage in both values and labels. Handles manual-correction notes and sponsor-attestation prose explicitly. |
| `mib/normalize.py` | Value normalizers — dates, `SPN-NNNN` ids with digit-lookalike repair, enum snapping, flag sets. |
| `mib/policy.py` | The adjudication cascade: ~11 named terminals, one predicate each, ordered declaratively in `rules/policy.yaml` so the policy can be audited line by line against the field manual. |
| `mib/decide.py` | Expected-value decision layer. Argmax is the wrong rule under an asymmetric matrix where a false approval costs −4 and a hedge pays 2. |
| `mib/cli.py` | Orchestration: parallel workers, per-PDF timeout, streaming output, cross-page field resolution. |

### Why expected value, not argmax

Writing p, q, r for P(APPROVED), P(DENIED), P(NEEDS_REVIEW):

```
EV(APPROVED)     = 8p − 4q + r
EV(DENIED)       =      8q + r
EV(NEEDS_REVIEW) = 2p + 2q + 8r
```

NEEDS_REVIEW is a paid hedge worth 25% credit, and APPROVED carries a 12-point
downside swing relative to being correct. Class posteriors are fitted per
terminal and conditioned on how much decisive evidence was actually recovered —
that conditioning is what stops the rule approving packets it merely failed to
read. Reported confidence is the posterior mass on the chosen class, which is the
Brier-optimal report against the evaluator's Brier term.

## Reproduce

```bash
make policy    # cross-validate the cascade on ground-truth fields
make score     # build the image, run it over the training set, score it
make validate  # check predictions.jsonl against the submission format
./.venv/bin/python -m unittest discover -s tests
```

`scripts/fit_runtime_posteriors.py` refits the class posteriors on the pipeline's
*own* extracted fields rather than ground truth, so the decision layer prices its
own extraction failures. `docs/RECON.md` records the measured corpus facts every
design decision was based on.

## Repository layout

```
mib/            pipeline package (ships in the image)
rules/          policy.yaml cascade + fitted posteriors.json (ships)
run.sh          container entrypoint (ships)
Dockerfile      linux/amd64 build
scripts/        development tooling — fitting, profiling (does NOT ship)
tests/          unit and regression tests (does NOT ship)
docs/RECON.md   measured corpus facts behind the design
```

The image copies only `mib/`, `rules/`, and `run.sh`.

## Notes

Development used local and hosted models as **analysis instruments only** — to
read rendered pages and find what deterministic OCR was missing. Everything they
surfaced was turned into deterministic code. No model of any kind runs in the
shipped pipeline.

No validation answers are hardcoded, no lookup tables are keyed to case ids, and
no absolute paths appear in the runtime path. Case ids in source comments record
which packet motivated a measurement; no behaviour depends on them.
