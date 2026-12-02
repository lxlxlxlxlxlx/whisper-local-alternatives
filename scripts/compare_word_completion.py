"""Compare saved branch runs and audit candidate token provenance."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


def candidate_key(alt):
    return alt["start"], alt["end"], tuple(alt["tokens"])


def effects(rows):
    counts = collections.Counter()
    for row in rows.values():
        for alt in row["methods"]["gap_020"]["alternatives"]:
            delta = alt["single_edit_errors"] - row["baseline"]["errors"]
            counts["improve" if delta < 0 else "worsen" if delta > 0 else "same"] += 1
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", default="results/branch_alternatives_v2.jsonl")
    p.add_argument("--after", default="results/branch_word_completion.jsonl")
    p.add_argument("--output", default="results/branch_word_completion_comparison.json")
    args = p.parse_args()
    before, after = load(ROOT / args.before), load(ROOT / args.after)
    if before.keys() != after.keys():
        raise AssertionError("Clip sets differ")
    changed, checked, verified_tail = [], 0, 0
    for clip_id, row in after.items():
        result = row["methods"]["gap_020"]
        old = before[clip_id]["methods"]["gap_020"]
        if not row["primary_verified_every_repeat"] or result["tokens"] != old["tokens"]:
            raise AssertionError(f"Primary changed: {clip_id}")
        if row["reference"] != before[clip_id]["reference"]:
            raise AssertionError(f"Reference changed: {clip_id}")
        if result["candidate_policy"] != "side_generated_complete_words_v1":
            raise AssertionError(f"Missing completion policy: {clip_id}")
        events = {event["token_offset"]: event for event in result["events"]}
        for alt in result["alternatives"]:
            fork = alt["fork_token_offset"]
            event = events[fork]
            rejoin = event["rejoin"]
            s_end, p_end = rejoin["side_end"], rejoin["primary_end"]
            expected = result["tokens"][alt["start"]:fork] + event["side_path"][:s_end]
            if alt["tokens"] != expected:
                raise AssertionError(f"Non-side token in candidate: {clip_id}")
            if alt["end"] != fork + p_end or alt["completion"] != "side_generated":
                raise AssertionError(f"Candidate span not completed: {clip_id}")
            if alt["shared_suffix_tokens"] != 0:
                raise AssertionError(f"Borrowed suffix: {clip_id}")
            if not (event["primary_path"][p_end] == event["side_path"][s_end] == rejoin["boundary_token"]):
                raise AssertionError(f"Boundary not observed: {clip_id}")
            i, j = rejoin["primary_offset"], rejoin["side_offset"]
            if event["primary_path"][i:p_end + 1] != event["side_path"][j:s_end + 1]:
                raise AssertionError(f"Shared tail not verified: {clip_id}")
            checked += 1
            verified_tail += alt["verified_suffix_tokens"] > 0
        old_keys = {candidate_key(alt) for alt in old["alternatives"]}
        new_keys = {candidate_key(alt) for alt in result["alternatives"]}
        if old_keys != new_keys:
            changed.append({
                "id": clip_id,
                "removed": [alt for alt in old["alternatives"] if candidate_key(alt) not in new_keys],
                "added": [alt for alt in result["alternatives"] if candidate_key(alt) not in old_keys],
            })
    summary = {
        "before": args.before, "after": args.after,
        "clips": len(after), "primary_identical_to_before_and_official": True,
        "displayed_candidates_provenance_checked": checked,
        "candidates_with_independently_verified_tail": verified_tail,
        "unverified_borrowed_suffixes": 0,
        "candidate_spans_and_tokens_identical": not changed,
        "before_effects": effects(before), "after_effects": effects(after),
        "changed_clips": changed,
    }
    (ROOT / args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()