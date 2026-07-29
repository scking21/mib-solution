#!/usr/bin/env python3
"""Development-only visible-evidence oracle over misclassified packets.

Three sealed stages (see GET_TO_136_HANDOFF.md):

  freeze-population   joined atlas -> 220-case blinded worklist + sealed key
  freeze-annotations  two reviewer files -> consensus file, no labels
  join-score          frozen consensus + sealed key + baseline -> oracle file

This script must never be imported from mib/ or shipped in the container.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from pathlib import Path

CASE_ID_RE = re.compile(r"^MIB-[0-9]{6}$")
CASE_ID_ANY_RE = re.compile(r"MIB-[0-9]{6}")

ADJUDICATIONS = ("APPROVED", "DENIED", "NEEDS_REVIEW")
RECOVERY_CLASSES = (
    "explicit_trusted_decision",
    "visible_policy_evidence",
    "ambiguous_visible_evidence",
    "evidence_absent",
)
RECOVERABLE = frozenset(RECOVERY_CLASSES[:2])
FACT_TYPES = (
    "decision", "visa_class", "sponsor", "fee_status", "risk_flag",
    "arrival_date", "receipt_date", "waiver", "applicant_identity",
    "evidence_damage", "other",
)
DAMAGE_VALUES = (
    "rotated_90", "rotated_270", "low_contrast", "cropped", "torn", "other",
)
QUALITY_VALUES = ("exact", "clear", "degraded", "unreadable", "absent")
FAMILY_VALUES = (
    "adjudicator_finding", "adjudicator_stamp", "reason_text",
    "date_staleness", "fee", "sponsor", "risk", "applicant_scope",
    "other", "none",
)
BANNED_BUNDLE_KEYS = frozenset({
    "truth", "prediction", "predictions", "confidence",
    "classification_points", "catastrophic_false_approval", "label", "answer",
})
BANNED_HYPOTHESIS_TERMS = (
    "ground truth", "label", "answer key", "baseline", "prediction",
)
ATTESTATION = (
    "I reviewed only the supplied blind bundle and did not access labels, "
    "predictions, scores, answer keys, the other review, or prior case "
    "results."
)
EXPECTED_CONFUSION = {
    ("APPROVED", "DENIED"): 5,
    ("APPROVED", "NEEDS_REVIEW"): 113,
    ("DENIED", "APPROVED"): 9,
    ("DENIED", "NEEDS_REVIEW"): 52,
    ("NEEDS_REVIEW", "APPROVED"): 33,
    ("NEEDS_REVIEW", "DENIED"): 8,
}
EXPECTED_POPULATION = 220

ANNOTATION_FIELDS = frozenset({
    "case_id", "reviewer_id", "reviewer_task_id", "population_sha256",
    "recovery_class", "proposed_adjudication", "visible_decision_tokens",
    "visible_policy_facts", "source_page_numbers", "source_regions_or_lines",
    "authority_rank", "injection_or_sample_markers", "damage_or_orientation",
    "evidence_quality", "candidate_recovery_family", "rule_hypothesis",
    "annotator_notes", "attestation",
})
FACT_FIELDS = frozenset({
    "fact_type", "value", "page_number", "region_or_line", "authority_rank",
})


def fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump_row(row: dict) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"))


def write_jsonl(path: Path, rows: list[dict]) -> str:
    """Write canonical oracle JSONL and return its SHA-256."""
    ids = [row["case_id"] for row in rows]
    if len(ids) != len(set(ids)):
        fail(f"duplicate case_id writing {path}")
    body = "".join(
        dump_row(row) + "\n"
        for row in sorted(rows, key=lambda item: item["case_id"])
    )
    data = body.encode("utf-8")
    if path.exists():
        fail(f"refusing to overwrite existing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = row.get("case_id")
            if not isinstance(case_id, str) or not CASE_ID_RE.match(case_id):
                fail(f"{path}:{line_number}: bad case_id {case_id!r}")
            if case_id in seen:
                fail(f"{path}:{line_number}: duplicate {case_id}")
            seen.add(case_id)
            rows.append(row)
    return rows


def scrub(value, path: str = "$"):
    """Recursively drop banned keys; error if a banned key holds a container."""
    if isinstance(value, dict):
        clean = {}
        for key, item in value.items():
            if key in BANNED_BUNDLE_KEYS:
                continue
            clean[key] = scrub(item, f"{path}.{key}")
        return clean
    if isinstance(value, list):
        return [scrub(item, f"{path}[]") for item in value]
    return value


def assert_scrubbed(value, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in BANNED_BUNDLE_KEYS:
                fail(f"banned key {key!r} survived scrub at {path}")
            assert_scrubbed(item, f"{path}.{key}")
    elif isinstance(value, list):
        for item in value:
            assert_scrubbed(item, f"{path}[]")


def write_manifest(path: Path, payload: dict) -> None:
    if path.exists():
        fail(f"refusing to overwrite existing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


# ---------------------------------------------------------------- population


def cmd_freeze_population(args) -> int:
    atlas = load_jsonl(Path(args.atlas))
    cache = {row["case_id"]: row for row in load_jsonl(Path(args.cache))}
    pdf_dir = Path(args.pdf_dir)

    errors = [row for row in atlas if row["truth"] != row["prediction"]]
    if len(errors) != EXPECTED_POPULATION:
        fail(f"expected {EXPECTED_POPULATION} errors, found {len(errors)}")
    confusion: dict[tuple[str, str], int] = {}
    for row in errors:
        pair = (row["truth"], row["prediction"])
        confusion[pair] = confusion.get(pair, 0) + 1
    if confusion != EXPECTED_CONFUSION:
        fail(f"confusion drift: {sorted(confusion.items())}")

    population: list[dict] = []
    answer_key: list[dict] = []
    for row in errors:
        case_id = row["case_id"]
        if case_id not in cache:
            fail(f"{case_id} missing from evidence cache")
        pdf = pdf_dir / f"{case_id}.pdf"
        if not pdf.is_file():
            fail(f"missing packet PDF {pdf}")
        # Blinded worklist: identity only.  Pipeline-derived state (terminal,
        # evidence_key, features) is withheld so reviewers cannot infer the
        # baseline behaviour, on top of the mandated strip list.
        population.append({
            "case_id": case_id,
            "pdf_file": f"pdfs/{case_id}.pdf",
            "evidence_file": f"cases/{case_id}.json",
        })
        answer_key.append({
            "case_id": case_id,
            "truth": row["truth"],
            "prediction": row["prediction"],
            "confidence": row["confidence"],
            "classification_points": row["classification_points"],
            "catastrophic_false_approval": row.get(
                "catastrophic_false_approval",
                row["truth"] == "DENIED" and row["prediction"] == "APPROVED",
            ),
        })

    out_population = Path(args.out_population)
    out_key = Path(args.out_answer_key)
    dir_a = Path(args.out_reviewer_a_dir)
    dir_b = Path(args.out_reviewer_b_dir)
    for target in (dir_a, dir_b):
        if target.exists():
            fail(f"refusing to reuse existing reviewer dir {target}")
        if out_key.resolve().is_relative_to(target.resolve()):
            fail("sealed key must live outside reviewer bundles")

    population_sha = write_jsonl(out_population, population)
    key_sha = write_jsonl(out_key, answer_key)

    # Build bundle A, then mirror byte-for-byte into bundle B.
    (dir_a / "cases").mkdir(parents=True)
    (dir_a / "pdfs").mkdir()
    for row in population:
        case_id = row["case_id"]
        record = scrub(cache[case_id])
        assert_scrubbed(record)
        text = json.dumps(record, sort_keys=True, separators=(",", ":"))
        (dir_a / "cases" / f"{case_id}.json").write_text(text + "\n")
        shutil.copyfile(pdf_dir / f"{case_id}.pdf", dir_a / "pdfs" / f"{case_id}.pdf")
    shutil.copytree(dir_a, dir_b)

    bundle_hashes = {}
    for name, directory in (("reviewer_a", dir_a), ("reviewer_b", dir_b)):
        files = sorted(p for p in directory.rglob("*") if p.is_file())
        listing = "".join(
            f"{sha256_file(p)}  {p.relative_to(directory)}\n" for p in files
        )
        bundle_hashes[name] = {
            "files": len(files),
            "manifest_sha256": hashlib.sha256(listing.encode()).hexdigest(),
        }
        for p in files:
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    if (
        bundle_hashes["reviewer_a"]["manifest_sha256"]
        != bundle_hashes["reviewer_b"]["manifest_sha256"]
    ):
        fail("reviewer bundles are not byte-identical")

    write_manifest(Path(args.out_manifest), {
        "stage": "freeze-population",
        "population_cases": len(population),
        "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
        "population_sha256": population_sha,
        "answer_key_sha256": key_sha,
        "bundles": bundle_hashes,
        "atlas_sha256": sha256_file(Path(args.atlas)),
        "cache_sha256": sha256_file(Path(args.cache)),
    })
    print(f"population frozen: {len(population)} cases, sha256 {population_sha}")
    return 0


# --------------------------------------------------------------- annotations


def validate_annotation(row: dict, reviewer_id: str, population_sha: str,
                        population_ids: set[str], origin: str) -> None:
    unknown = set(row) - ANNOTATION_FIELDS
    if unknown:
        fail(f"{origin}: unknown fields {sorted(unknown)}")
    missing = ANNOTATION_FIELDS - set(row)
    if missing:
        fail(f"{origin}: missing fields {sorted(missing)}")
    if row["case_id"] not in population_ids:
        fail(f"{origin}: case not in frozen population")
    if row["reviewer_id"] != reviewer_id:
        fail(f"{origin}: reviewer_id {row['reviewer_id']!r} != {reviewer_id}")
    if not isinstance(row["reviewer_task_id"], str) or not row["reviewer_task_id"]:
        fail(f"{origin}: empty reviewer_task_id")
    if row["population_sha256"] != population_sha:
        fail(f"{origin}: population hash mismatch")
    cls = row["recovery_class"]
    if cls not in RECOVERY_CLASSES:
        fail(f"{origin}: bad recovery_class {cls!r}")
    proposal = row["proposed_adjudication"]
    if cls in RECOVERABLE:
        if proposal not in ADJUDICATIONS:
            fail(f"{origin}: {cls} requires a proposed adjudication")
    elif proposal is not None:
        fail(f"{origin}: {cls} must carry null proposal")
    if not isinstance(row["visible_decision_tokens"], list) or any(
        not isinstance(t, str) for t in row["visible_decision_tokens"]
    ):
        fail(f"{origin}: visible_decision_tokens must be a string array")
    facts = row["visible_policy_facts"]
    if not isinstance(facts, list):
        fail(f"{origin}: visible_policy_facts must be an array")
    for fact in facts:
        if not isinstance(fact, dict) or set(fact) != FACT_FIELDS:
            fail(f"{origin}: malformed policy fact {fact!r}")
        if fact["fact_type"] not in FACT_TYPES:
            fail(f"{origin}: bad fact_type {fact['fact_type']!r}")
        if not isinstance(fact["value"], str):
            fail(f"{origin}: fact value must be a string")
        if not isinstance(fact["page_number"], int) or fact["page_number"] < 1:
            fail(f"{origin}: fact page_number must be a positive integer")
        if not isinstance(fact["region_or_line"], str) or not fact["region_or_line"]:
            fail(f"{origin}: fact region_or_line must be non-empty")
        if fact["authority_rank"] not in (1, 2, 3, 4, 5, 6):
            fail(f"{origin}: fact authority_rank must be 1..6")
    pages = row["source_page_numbers"]
    if (
        not isinstance(pages, list)
        or any(not isinstance(p, int) or p < 1 for p in pages)
        or pages != sorted(set(pages))
    ):
        fail(f"{origin}: source_page_numbers must be sorted unique positives")
    if not isinstance(row["source_regions_or_lines"], list) or any(
        not isinstance(s, str) or not s for s in row["source_regions_or_lines"]
    ):
        fail(f"{origin}: source_regions_or_lines must be non-empty strings")
    if row["authority_rank"] not in (None, 1, 2, 3, 4, 5, 6):
        fail(f"{origin}: authority_rank must be 1..6 or null")
    if not isinstance(row["injection_or_sample_markers"], list) or any(
        not isinstance(s, str) for s in row["injection_or_sample_markers"]
    ):
        fail(f"{origin}: injection_or_sample_markers must be a string array")
    if not isinstance(row["damage_or_orientation"], list) or any(
        d not in DAMAGE_VALUES for d in row["damage_or_orientation"]
    ):
        fail(f"{origin}: bad damage_or_orientation")
    if row["evidence_quality"] not in QUALITY_VALUES:
        fail(f"{origin}: bad evidence_quality {row['evidence_quality']!r}")
    if row["candidate_recovery_family"] not in FAMILY_VALUES:
        fail(f"{origin}: bad candidate_recovery_family")
    hypothesis = row["rule_hypothesis"]
    if not isinstance(hypothesis, str):
        fail(f"{origin}: rule_hypothesis must be a string")
    if cls in RECOVERABLE:
        if not hypothesis.strip():
            fail(f"{origin}: {cls} requires a rule_hypothesis")
        if CASE_ID_ANY_RE.search(hypothesis):
            fail(f"{origin}: rule_hypothesis must not contain a case ID")
        lowered = hypothesis.lower()
        for term in BANNED_HYPOTHESIS_TERMS:
            if term in lowered:
                fail(f"{origin}: rule_hypothesis references {term!r}")
        if not pages:
            fail(f"{origin}: {cls} requires source page provenance")
        for fact in facts:
            if fact["page_number"] not in pages:
                fail(f"{origin}: fact page {fact['page_number']} not in "
                     "source_page_numbers")
    elif hypothesis.strip():
        fail(f"{origin}: {cls} must carry an empty rule_hypothesis")
    if not isinstance(row["annotator_notes"], str):
        fail(f"{origin}: annotator_notes must be a string")
    if row["attestation"] != ATTESTATION:
        fail(f"{origin}: attestation text mismatch")


def normal_tokens(values: list[str]) -> tuple[str, ...]:
    return tuple(sorted({v.strip().upper() for v in values if v.strip()}))


def fact_keys(facts: list[dict]) -> set[tuple[str, str]]:
    return {(f["fact_type"], f["value"].strip().lower()) for f in facts}


def cmd_freeze_annotations(args) -> int:
    population = load_jsonl(Path(args.population))
    population_sha = sha256_file(Path(args.population))
    population_ids = {row["case_id"] for row in population}

    reviews: dict[str, dict[str, dict]] = {}
    for reviewer_id, path_arg in (("A", args.reviewer_a), ("B", args.reviewer_b)):
        path = Path(path_arg)
        rows = load_jsonl(path)
        for index, row in enumerate(rows, start=1):
            validate_annotation(
                row, reviewer_id, population_sha, population_ids,
                f"{path}:{index}",
            )
        found = {row["case_id"] for row in rows}
        missing = population_ids - found
        if missing:
            fail(f"{path}: missing population IDs, e.g. {sorted(missing)[:5]}")
        reviews[reviewer_id] = {row["case_id"]: row for row in rows}

    consensus: list[dict] = []
    disagreements = 0
    for row in population:
        case_id = row["case_id"]
        a = reviews["A"][case_id]
        b = reviews["B"][case_id]
        unanimous = (
            a["recovery_class"] == b["recovery_class"]
            and a["proposed_adjudication"] == b["proposed_adjudication"]
        )
        if unanimous and a["recovery_class"] in RECOVERABLE:
            shared_pages = sorted(
                set(a["source_page_numbers"]) & set(b["source_page_numbers"])
            )
            shared_facts = fact_keys(a["visible_policy_facts"]) & fact_keys(
                b["visible_policy_facts"]
            )
            token_match = (
                normal_tokens(a["visible_decision_tokens"])
                == normal_tokens(b["visible_decision_tokens"])
            )
            if not shared_pages or not (shared_facts or token_match):
                unanimous = False
        if unanimous:
            record = {
                "case_id": case_id,
                "recovery_class": a["recovery_class"],
                "proposed_adjudication": a["proposed_adjudication"],
                "source_page_numbers": sorted(
                    set(a["source_page_numbers"]) & set(b["source_page_numbers"])
                ),
                "visible_decision_tokens": sorted(
                    set(normal_tokens(a["visible_decision_tokens"]))
                    & set(normal_tokens(b["visible_decision_tokens"]))
                ),
                "agreed_fact_keys": sorted(
                    f"{t}:{v}" for t, v in fact_keys(a["visible_policy_facts"])
                    & fact_keys(b["visible_policy_facts"])
                ),
                "authority_rank": a["authority_rank"]
                if a["authority_rank"] == b["authority_rank"] else None,
                "injection_or_sample_markers": sorted(
                    set(a["injection_or_sample_markers"])
                    | set(b["injection_or_sample_markers"])
                ),
                "candidate_recovery_family": a["candidate_recovery_family"]
                if a["candidate_recovery_family"] == b["candidate_recovery_family"]
                else "other",
                "rule_hypothesis_a": a["rule_hypothesis"],
                "rule_hypothesis_b": b["rule_hypothesis"],
                "unanimous": True,
            }
        else:
            disagreements += 1
            record = {
                "case_id": case_id,
                "recovery_class": "ambiguous_visible_evidence",
                "proposed_adjudication": None,
                "source_page_numbers": [],
                "visible_decision_tokens": [],
                "agreed_fact_keys": [],
                "authority_rank": None,
                "injection_or_sample_markers": sorted(
                    set(a["injection_or_sample_markers"])
                    | set(b["injection_or_sample_markers"])
                ),
                "candidate_recovery_family": "none",
                "rule_hypothesis_a": "",
                "rule_hypothesis_b": "",
                "unanimous": False,
            }
        consensus.append(record)

    consensus_sha = write_jsonl(Path(args.out_consensus), consensus)
    write_manifest(Path(args.out_manifest), {
        "stage": "freeze-annotations",
        "population_sha256": population_sha,
        "reviewer_a_sha256": sha256_file(Path(args.reviewer_a)),
        "reviewer_b_sha256": sha256_file(Path(args.reviewer_b)),
        "consensus_sha256": consensus_sha,
        "cases": len(consensus),
        "disagreements": disagreements,
        "unanimous_recoverable": sum(
            1 for row in consensus
            if row["unanimous"] and row["recovery_class"] in RECOVERABLE
        ),
    })
    print(
        f"consensus frozen: {len(consensus)} cases, "
        f"{disagreements} disagreements, sha256 {consensus_sha}"
    )
    return 0


# ---------------------------------------------------------------- join-score


def cmd_join_score(args) -> int:
    consensus_path = Path(args.consensus)
    manifest_path = consensus_path.with_suffix(consensus_path.suffix + ".manifest.json")
    if not manifest_path.is_file():
        # freeze-annotations names its manifest explicitly; require the caller
        # to point us at a consensus whose manifest sits alongside it.
        fail(
            "join-score refuses to run: consensus manifest "
            f"{manifest_path} not found (it must carry both reviewer hashes)"
        )
    manifest = json.loads(manifest_path.read_text())
    for key in ("reviewer_a_sha256", "reviewer_b_sha256",
                "population_sha256", "consensus_sha256"):
        value = manifest.get(key, "")
        if not re.fullmatch(r"[0-9a-f]{64}", value or ""):
            fail(f"join-score refuses to run: manifest missing {key}")
    if sha256_file(consensus_path) != manifest["consensus_sha256"]:
        fail("consensus file does not match its frozen manifest hash")
    if sha256_file(Path(args.population)) != manifest["population_sha256"]:
        fail("population file does not match the frozen manifest hash")

    population_ids = {row["case_id"] for row in load_jsonl(Path(args.population))}
    consensus = {row["case_id"]: row for row in load_jsonl(consensus_path)}
    if set(consensus) != population_ids:
        fail("consensus does not cover the frozen population exactly")
    # Sealed key is read only now, at the final stage.
    key = {row["case_id"]: row for row in load_jsonl(Path(args.answer_key))}
    if set(key) != population_ids:
        fail("answer key does not cover the frozen population exactly")
    baseline = load_jsonl(Path(args.baseline))

    recovered: list[dict] = []
    rejected: list[dict] = []
    predictions: list[dict] = []
    for row in baseline:
        out = dict(row)
        case_id = row["case_id"]
        record = consensus.get(case_id)
        if record and record["recovery_class"] in RECOVERABLE:
            truth = key[case_id]["truth"]
            proposal = record["proposed_adjudication"]
            clean = not record["injection_or_sample_markers"]
            entailed = record["authority_rank"] is not None and bool(
                record["source_page_numbers"]
            )
            if proposal == truth and clean and entailed:
                out["adjudication"] = proposal
                # Baseline confidence is intentionally left untouched so the
                # oracle cannot tune calibration with the answer key.
                recovered.append({
                    "case_id": case_id,
                    "family": record["candidate_recovery_family"],
                    "recovery_class": record["recovery_class"],
                    "from": key[case_id]["prediction"],
                    "to": proposal,
                })
            else:
                rejected.append({
                    "case_id": case_id,
                    "reason": (
                        "proposal!=truth" if proposal != truth
                        else "injection_markers" if not clean
                        else "no_provenance_or_rank"
                    ),
                    "recovery_class": record["recovery_class"],
                })
        predictions.append(out)

    predictions_sha = write_jsonl(Path(args.out_predictions), predictions)

    by_family: dict[str, int] = {}
    for item in recovered:
        by_family[item["family"]] = by_family.get(item["family"], 0) + 1
    summary = {
        "stage": "join-score",
        "population_sha256": manifest["population_sha256"],
        "consensus_sha256": manifest["consensus_sha256"],
        "reviewer_a_sha256": manifest["reviewer_a_sha256"],
        "reviewer_b_sha256": manifest["reviewer_b_sha256"],
        "answer_key_sha256": sha256_file(Path(args.answer_key)),
        "baseline_sha256": sha256_file(Path(args.baseline)),
        "predictions_sha256": predictions_sha,
        "population_cases": len(population_ids),
        "unanimous_recoverable": sum(
            1 for row in consensus.values()
            if row["recovery_class"] in RECOVERABLE
        ),
        "recovered": len(recovered),
        "recovered_by_family": dict(sorted(by_family.items())),
        "recovered_cases": sorted(recovered, key=lambda r: r["case_id"]),
        "rejected": sorted(rejected, key=lambda r: r["case_id"]),
    }
    write_manifest(Path(args.out_summary), summary)
    print(
        f"oracle written: {len(recovered)} recoveries, "
        f"{len(rejected)} rejected proposals, sha256 {predictions_sha}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("freeze-population")
    p.add_argument("--atlas", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--pdf-dir", required=True)
    p.add_argument("--out-population", required=True)
    p.add_argument("--out-answer-key", required=True)
    p.add_argument("--out-reviewer-a-dir", required=True)
    p.add_argument("--out-reviewer-b-dir", required=True)
    p.add_argument("--out-manifest", required=True)
    p.set_defaults(func=cmd_freeze_population)

    p = sub.add_parser("freeze-annotations")
    p.add_argument("--population", required=True)
    p.add_argument("--reviewer-a", required=True)
    p.add_argument("--reviewer-b", required=True)
    p.add_argument("--out-consensus", required=True)
    p.add_argument("--out-manifest", required=True)
    p.set_defaults(func=cmd_freeze_annotations)

    p = sub.add_parser("join-score")
    p.add_argument("--population", required=True)
    p.add_argument("--answer-key", required=True)
    p.add_argument("--consensus", required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("--out-predictions", required=True)
    p.add_argument("--out-summary", required=True)
    p.set_defaults(func=cmd_join_score)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
