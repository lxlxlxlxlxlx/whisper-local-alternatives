"""Reproduce candidate-quality counts from saved experiments; no model inference."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

from local_whisper.metrics import errors, normalize

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ("improve", "same", "worsen")


def outcome(delta):
    return "improve" if delta < 0 else "worsen" if delta > 0 else "same"


def summarize(items):
    counts = {name: sum(x["outcome"] == name for x in items) for name in OUTCOMES}
    n = len(items)
    return {
        "candidates": n,
        "counts": counts,
        "fractions": {k: v / n if n else None for k, v in counts.items()},
        "sum_independent_edit_error_deltas": sum(x["error_delta"] for x in items),
    }


def unique_span(haystack, needle, label):
    if not needle:
        raise ValueError(f"Empty normalized span: {label}")
    starts = [
        i for i in range(len(haystack) - len(needle) + 1)
        if haystack[i:i + len(needle)] == needle
    ]
    if len(starts) != 1:
        raise ValueError(f"Expected one occurrence for {label}, got {starts}")
    return starts[0], starts[0] + len(needle)


def strict_summary(items):
    n = len(items)
    categories = collections.Counter(x["strict_status"] for x in items)
    matrix = {}
    for state in ("match", "mismatch"):
        group = [x for x in items if x["original_region_status"] == state]
        matrix[state] = {
            "candidates": len(group),
            "candidate_status": dict(collections.Counter(x["strict_status"] for x in group)),
            "wer_effect": summarize(group),
        }
    return {
        "candidates": n,
        "counts": {k: categories[k] for k in ("exact", "partial_improvement", "mismatch")},
        "not_exact": n - categories["exact"],
        "strict_phrase_error_fraction": (n - categories["exact"]) / n if n else None,
        "original_region_breakdown": matrix,
        "primary_plus_alternative_exact_coverage": {
            "covered": sum(x["original_region_status"] == "match" or x["strict_status"] == "exact" for x in items),
            "uncovered": sum(x["original_region_status"] != "match" and x["strict_status"] != "exact" for x in items),
            "denominator": n,
            "scope": "Only regions that produced a displayed candidate; not corpus-wide error recall.",
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="results/branch_alternatives_v2.jsonl")
    p.add_argument("--audit", default="results/gap_candidate_reference_audit.json")
    p.add_argument("--output", default="results/candidate_quality.json")
    args = p.parse_args()
    path = ROOT / args.input
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    annotations = json.loads((ROOT / args.audit).read_text())
    method = annotations["method"]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate clip IDs")

    flat = []
    for row in rows:
        for name, value in row["methods"].items():
            for i, alt in enumerate(value["alternatives"]):
                delta = alt["single_edit_errors"] - row["baseline"]["errors"]
                flat.append({
                    "id": row["id"], "split": row["split"], "corpus": row["corpus"],
                    "group": row["group"], "method": name, "candidate_index": i,
                    "start": alt["start"], "end": alt["end"],
                    "original": alt["original"].strip(), "candidate": alt["text"].strip(),
                    "baseline_errors": row["baseline"]["errors"],
                    "single_edit_errors": alt["single_edit_errors"],
                    "error_delta": delta, "outcome": outcome(delta),
                })

    audited = []
    covered = set()
    for entry in annotations["entries"]:
        row = by_id[entry["id"]]
        choices = [
            item for item in flat
            if item["id"] == entry["id"] and item["method"] == method
            and item["original"] == entry["original"]
            and item["candidate"] == entry["candidate"]
        ]
        if len(choices) != 1:
            raise ValueError(f"Audit entry must match one candidate: {entry}")
        item = choices[0]
        key = (item["id"], item["candidate_index"])
        if key in covered:
            raise ValueError(f"Duplicate audit entry: {key}")
        covered.add(key)
        ref = normalize(row["reference"]).split()
        ctx = normalize(entry["reference_context"]).split()
        target = normalize(entry["reference_target"]).split()
        context_start, _ = unique_span(ref, ctx, entry["reference_context"])
        local_start, local_end = unique_span(ctx, target, entry["reference_target"])
        start, end = context_start + local_start, context_start + local_end
        if ref[start:end] != target:
            raise AssertionError("Reference span did not reconstruct")
        before = errors(entry["reference_target"], item["original"])["errors"]
        after = errors(entry["reference_target"], item["candidate"])["errors"]
        status = "exact" if after == 0 else "partial_improvement" if after < before else "mismatch"
        audited.append({
            **item,
            "reference_target": entry["reference_target"],
            "reference_target_normalized": " ".join(target),
            "reference_context": entry["reference_context"],
            "reference_word_start": start, "reference_word_end": end,
            "original_normalized": normalize(item["original"]),
            "candidate_normalized": normalize(item["candidate"]),
            "original_region_errors": before, "candidate_region_errors": after,
            "original_region_status": "match" if before == 0 else "mismatch",
            "strict_status": status, "surface_sensitive": entry["surface_sensitive"],
            "note": entry["note"], "reference": row["reference"],
            "primary": row["baseline"]["text"],
        })
    expected = {(x["id"], x["candidate_index"]) for x in flat if x["method"] == method}
    if covered != expected:
        raise ValueError(f"Audit coverage mismatch: {expected ^ covered}")

    subsets = {"all": rows}
    subsets.update({s: [r for r in rows if r["split"] == s]
                    for s in sorted({r["split"] for r in rows})})
    subsets.update({s: [r for r in rows if r["corpus"] == s]
                    for s in sorted({r["corpus"] for r in rows})})
    effects = {}
    strict = {}
    for subset, selected in subsets.items():
        ids = {r["id"] for r in selected}
        effects[subset] = {
            "clips": len(selected),
            "reference_words": sum(r["baseline"]["reference_words"] for r in selected),
            "methods": {
                name: summarize([x for x in flat if x["id"] in ids and x["method"] == name])
                for name in rows[0]["methods"]
            },
        }
        strict[subset] = strict_summary([x for x in audited if x["id"] in ids])
    strict["excluding_surface_sensitive"] = strict_summary(
        [x for x in audited if not x["surface_sensitive"]]
    )

    result = {
        "input": args.input, "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "audit_input": args.audit,
        "definitions": {
            "unit": "One displayed alternative occurrence, potentially multiple tokens or words.",
            "wer_effect": "Apply exactly one alternative; compare stored whole-clip edit count with greedy baseline. Other alternatives are not applied.",
            "strict_phrase_error": "Fraction of displayed phrases not fully matching the annotated normalized local reference span. Includes partial corrections; not token error rate or word error rate.",
            "strict_partial": "Local edit distance decreases but remains nonzero.",
            "original_region": "Includes annotated adjacent deletions when the alternative attempts to restore them; not a label of the original word in isolation.",
        },
        "limitations": [
            annotations["review"],
            annotations["rule"],
            "Small, previously inspected exploratory sample. Candidates share speakers and clips; not independent trials.",
            "EnglishTextNormalizer is the existing study normalizer. OK/Okay and All right/Alright remain distinct here.",
            "WER effects use stored single_edit_errors. This analysis does not rerun decoding or change primary output.",
            "The sum of independent error deltas is not the WER of applying all alternatives together.",
        ],
        "wer_effects": effects, "strict_audit_method": method, "strict_audit_summary": strict,
        "audit": audited,
    }
    output = ROOT / args.output
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for suffix, items in [("_effects.csv", flat), ("_audit.csv", audited)]:
        with output.with_name(output.stem + suffix).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print(json.dumps({
        "all_methods": effects["all"]["methods"],
        "eval_default": effects["eval"]["methods"][method],
        "strict_all": strict["all"],
        "strict_eval": strict["eval"],
        "without_surface_sensitive": strict["excluding_surface_sensitive"],
        "outputs": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()