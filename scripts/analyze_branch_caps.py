"""Exact width-cap replay from saved independent side paths; no model calls."""
import argparse
import json
from pathlib import Path

from local_whisper.multi_branch import gap_value
from scripts.analyze_all_gap import score_regions

ROOT = Path(__file__).resolve().parents[1]


def event_selected(event, gap, cap):
    return event["gap"] < gap_value(gap) and (cap is None or event["candidate_rank"] <= cap + 1)


def alternative_selected(alt, events, gap, cap):
    return any(event_selected(events[i], gap, cap) for i in alt["source_events"])


def summarize(rows, regions, gap, cap):
    events, active_indices, covered = [], {}, 0
    effects = {"improve":0,"same":0,"worsen":0}
    best_single_errors = 0
    clips_with_improvement = 0
    for row in rows:
        res = row["result"]
        events.extend(e for e in res["events"] if event_selected(e, gap, cap))
        active_indices[row["id"]] = {i for i, a in enumerate(res["alternatives"])
            if alternative_selected(a, res["events"], gap, cap)}
        alts = [a for i, a in enumerate(res["alternatives"]) if i in active_indices[row["id"]]]
        if "baseline" in row:
            baseline = row["baseline"]["errors"]
            best = min([baseline]+[a["single_edit_errors"] for a in alts])
            best_single_errors += best
            clips_with_improvement += best < baseline
            for a in alts:
                delta = a["single_edit_errors"] - baseline
                effects["improve" if delta < 0 else "worsen" if delta > 0 else "same"] += 1
        covered += sum(any(a["start"] < w["end"] and w["start"] < a["end"] for a in alts)
                       for w in res["words"])
    active = [(r, [c for c in r["candidates"]
                    if any(i in active_indices[r["id"]] for i in c["alternative_indices"])])
              for r in regions if r["id"] in active_indices]
    active = [(r, cs) for r, cs in active if cs]
    fixed = {"primary_correct":0,"alternative_rescue":0,"neither_correct":0,"ambiguous":0}
    rescue_upper = 0
    for region, choices in active:
        if "primary_correct" in region:
            targets = [region["reference_target"]] if "reference_target" in region else None
            states = {"primary_correct" if region["primary_correct"] else
                      "alternative_rescue" if any(c["correct"] for c in choices) else "neither_correct"}
        elif region.get("possible_targets"):
            targets = {t["text"] for t in region["possible_targets"]}
            states = {"primary_correct" if region["original_normalized"] == t else
                      "alternative_rescue" if any(c["normalized"] == t for c in choices)
                      else "neither_correct" for t in targets}
        else:
            states = {"primary_correct","alternative_rescue","neither_correct"}
        fixed[next(iter(states)) if len(states)==1 else "ambiguous"] += 1
        rescue_upper += "alternative_rescue" in states
    return {"gap": gap, "side_cap": cap, "branches": len(events),
            "extra_decoder_rows": sum(e["extra_decoder_rows"] for e in events),
            "regions": len(active), "alternatives": sum(len(cs) for _, cs in active),
            "covered_words": covered, "primary_words": sum(len(r["result"]["words"]) for r in rows),
            "ground_truth": score_regions(active),
            "ground_truth_unambiguous_only": score_regions([(r,cs) for r,cs in active if "primary_correct" in r]),
            "alignment_robust_counts": fixed,
            "rescue_bounds": [fixed["alternative_rescue"],rescue_upper],
            "single_edit_effects":effects,"best_one_edit_per_clip_oracle_errors":best_single_errors,
            "clips_with_any_improvement":clips_with_improvement,
            "rescued_regions": [r["region_id"] for r, cs in active
                                if r.get("primary_correct") is False and any(c.get("correct") for c in cs)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="results/all_gap.jsonl")
    p.add_argument("--regions", default="results/all_gap_regions.json")
    p.add_argument("--output", default="results/branch_cap_replay.json")
    args = p.parse_args()
    rows = [json.loads(line) for line in (ROOT/args.input).read_text().splitlines()]
    regions = json.loads((ROOT/args.regions).read_text())
    data = {"input": args.input, "regions": args.regions,
            "method": "Exact event/source-event filtering. Cap excludes main. Fixed largest-pool regions.",
            "subsets": {}}
    for label in ("all", "dev", "eval"):
        part = rows if label == "all" else [r for r in rows if r["split"] == label]
        data["subsets"][label] = [summarize(part, regions, g, c)
                                 for g in (.1, .125, .135) for c in (1, 2, 3, 4, 8, None)]
    (ROOT/args.output).write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")
    for row in data["subsets"]["all"]:
        print({k:v for k,v in row.items() if k not in ("ground_truth","rescued_regions")}, row["ground_truth"])


if __name__ == "__main__":
    main()