"""Gap-sweep coverage and strict reference-phrase audit; evaluation only."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

from whisper.tokenizer import get_tokenizer
from local_whisper.metrics import errors, normalize
from local_whisper.multi_branch import gap_value

ROOT = Path(__file__).resolve().parents[1]


def unique_span(words, needle):
    positions = [i for i in range(len(words)-len(needle)+1) if words[i:i+len(needle)] == needle]
    if not needle or len(positions) != 1:
        raise ValueError(f"Reference span is not unique: {needle} -> {positions}")
    return positions[0]


def group_regions(row, tok):
    """Fixed nonoverlapping overlap-components at the largest decoded gap."""
    result = row["result"]
    intervals = []
    for index, alt in sorted(enumerate(result["alternatives"]), key=lambda x:(x[1]["start"],x[1]["end"])):
        if intervals and alt["start"] < intervals[-1]["end"]:
            intervals[-1]["end"] = max(intervals[-1]["end"],alt["end"])
            intervals[-1]["indices"].append(index)
        else:
            intervals.append({"start":alt["start"],"end":alt["end"],"indices":[index]})
    groups = []
    for interval in intervals:
        start,end = interval["start"],interval["end"]
        original = tok.decode(result["tokens"][start:end])
        candidates = {}
        for index in interval["indices"]:
            alt = result["alternatives"][index]
            padded = result["tokens"][start:alt["start"]] + alt["tokens"] + result["tokens"][alt["end"]:end]
            text = tok.decode(padded)
            key = normalize(text)
            if key == normalize(original):
                continue
            if key not in candidates:
                candidates[key] = {"text":text,"normalized":key,"minimum_gap":alt["minimum_gap"],
                                   "alternative_indices":[],"candidate_ranks":[],
                                   "minimum_runner_up_gap":None}
            value = candidates[key]
            value["minimum_gap"] = min(value["minimum_gap"],alt["minimum_gap"])
            value["alternative_indices"].append(index)
            value["candidate_ranks"] += [result["events"][i]["candidate_rank"] for i in alt["source_events"]]
            runner_gaps=[result["events"][i]["gap"] for i in alt["source_events"]
                         if result["events"][i]["candidate_rank"]==2]
            if runner_gaps:
                current=value["minimum_runner_up_gap"]
                value["minimum_runner_up_gap"]=min(runner_gaps+([] if current is None else [current]))
        if candidates:
            groups.append({
                "region_id":f"{row['id']}:{start}:{end}","id":row["id"],
                "split":row["split"],"corpus":row["corpus"],
                "start":start,"end":end,"original":original,"original_normalized":normalize(original),
                "candidates":list(candidates.values()),"reference":row["reference"],
                "primary":result["text"],
            })
    return groups


def score_regions(active_regions):
    """Strict match counts; partial improvements never count as GT rescue."""
    if any("primary_correct" not in region for region,_ in active_regions):
        return None
    counts=collections.Counter()
    correct_candidates=partial_regions=0
    candidates=sum(len(cs) for _,cs in active_regions)
    n=len(active_regions)
    for region,choices in active_regions:
        hit=any(c["correct"] for c in choices)
        correct_candidates+=sum(c["correct"] for c in choices)
        state="primary_correct" if region["primary_correct"] else "alternative_rescue" if hit else "neither_correct"
        counts[state]+=1
        partial_regions+=(state=="neither_correct" and any(
            c["region_errors"]<region["primary_region_errors"] for c in choices))
    wrong=counts["alternative_rescue"]+counts["neither_correct"]
    return {
        **{k:counts[k] for k in ("primary_correct","alternative_rescue","neither_correct")},
        "primary_correct_fraction":counts["primary_correct"]/n if n else None,
        "alternative_rescue_fraction_all_regions":counts["alternative_rescue"]/n if n else None,
        "rescue_fraction_when_primary_wrong":counts["alternative_rescue"]/wrong if wrong else None,
        "neither_correct_fraction":counts["neither_correct"]/n if n else None,
        "correct_alternatives":correct_candidates,
        "alternative_precision":correct_candidates/candidates if candidates else None,
        "neither_but_partial_improvement":partial_regions,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",default="results/all_gap.jsonl")
    p.add_argument("--audit",default="results/all_gap_reference_audit.json")
    p.add_argument("--output",default="results/all_gap_summary.json")
    p.add_argument("--require-audit",action="store_true")
    args=p.parse_args()
    rows=[json.loads(line) for line in (ROOT/args.input).read_text().splitlines()]
    meta=json.loads((ROOT/args.input).with_suffix(".meta.json").read_text())
    gaps=meta["decode_gaps"]
    tok=get_tokenizer(True,num_languages=100,language="en",task="transcribe")
    regions=[group for row in rows for group in group_regions(row,tok)]
    audit_path=ROOT/args.audit
    if not audit_path.exists():
        prior=json.loads((ROOT/"results/gap_candidate_reference_audit.json").read_text())["entries"]
        entries=[]
        for region in regions:
            matches=[a for a in prior if a["id"]==region["id"] and normalize(a["original"])==region["original_normalized"]]
            old=matches[0] if len(matches)==1 else {}
            entries.append({
                "region_id":region["region_id"],"original":region["original"],
                "reference_target":old.get("reference_target"),"reference_context":old.get("reference_context"),
                "surface_sensitive":old.get("surface_sensitive",False),
                "note":old.get("note",""),
                "review_status":"carried_from_existing_text_audit" if old else "pending",
            })
        audit_path.write_text(json.dumps({
            "review":"Assistant reference-text audit only; no listening or independent human annotation.",
            "unit":"Nonoverlapping overlap-components formed from the largest-gap candidates. Other gaps use this fixed partition. Each candidate is evaluated singly, with unchanged primary context padded to the region.",
            "entries":entries,
        },ensure_ascii=False,indent=2)+"\n")
    annotations=json.loads(audit_path.read_text())
    by_region={a["region_id"]:a for a in annotations["entries"]}
    if set(by_region)!={r["region_id"] for r in regions}:
        raise ValueError("Reference audit coverage differs from the generated regions")
    missing=[]
    for region in regions:
        a=by_region[region["region_id"]]
        if not a["reference_target"] or not a["reference_context"] or a["review_status"]=="pending":
            missing.append(region["region_id"])
            continue
        if a["original"]!=region["original"]:
            raise ValueError("Annotated original changed")
        ref=normalize(region["reference"]).split()
        context=normalize(a["reference_context"]).split()
        target=normalize(a["reference_target"]).split()
        context_start=unique_span(ref,context)
        local_start=unique_span(context,target)
        region.update(reference_target=a["reference_target"],
                      reference_target_normalized=" ".join(target),
                      reference_word_start=context_start+local_start,
                      reference_word_end=context_start+local_start+len(target),
                      surface_sensitive=a["surface_sensitive"],audit_note=a["note"])
        region["primary_correct"]=region["original_normalized"]==" ".join(target)
        region["primary_region_errors"]=errors(a["reference_target"],region["original"])["errors"]
        for candidate in region["candidates"]:
            candidate["correct"]=candidate["normalized"]==" ".join(target)
            candidate["region_errors"]=errors(a["reference_target"],candidate["text"])["errors"]
    (ROOT/"results/all_gap_regions.json").write_text(json.dumps(regions,ensure_ascii=False,indent=2)+"\n")
    with (ROOT/"results/all_gap_candidates.csv").open("w",newline="",encoding="utf-8-sig") as sink:
        writer=csv.writer(sink)
        writer.writerow(["region_id","split","corpus","primary","reference_target","alternative",
                         "minimum_gap","primary_correct","alternative_correct","candidate_ranks"])
        for region in regions:
            for candidate in region["candidates"]:
                writer.writerow([region["region_id"],region["split"],region["corpus"],region["original"],
                                 region.get("reference_target"),candidate["text"],candidate["minimum_gap"],
                                 region.get("primary_correct"),candidate.get("correct"),
                                 ",".join(map(str,sorted(set(candidate["candidate_ranks"]))))])

    parts={"all":rows,"dev":[r for r in rows if r["split"]=="dev"],"eval":[r for r in rows if r["split"]=="eval"]}
    parts.update({c:[r for r in rows if r["corpus"]==c] for c in sorted({r["corpus"] for r in rows})})
    summaries={}
    for label,selected in parts.items():
        if not selected:
            continue
        selected_ids={r["id"] for r in selected}
        word_total=sum(len(r["result"]["words"]) for r in selected)
        token_total=sum(len(r["result"]["sites"]) for r in selected)
        tables=[]
        for gap in gaps:
            threshold=gap_value(gap)
            active_regions=[(r,[c for c in r["candidates"] if c["minimum_gap"]<threshold])
                            for r in regions if r["id"] in selected_ids]
            active_regions=[(r,cs) for r,cs in active_regions if cs]
            covered_words=0
            clips=0
            effects=collections.Counter()
            events=[]
            raw_alternatives=0
            for row in selected:
                result=row["result"]
                active=[a for a in result["alternatives"] if a["minimum_gap"]<threshold]
                raw_alternatives+=len(active)
                clips+=bool(active)
                covered_words+=sum(any(a["start"]<w["end"] and w["start"]<a["end"] for a in active)
                                   for w in result["words"])
                events.extend(e for e in result["events"] if e["gap"]<threshold)
                for alt in active:
                    delta=alt["single_edit_errors"]-row["baseline"]["errors"]
                    effects["improve" if delta<0 else "worsen" if delta>0 else "same"]+=1
            profile_branches=sum(s["counts"][str(gap)] for r in selected for s in r["result"]["sites"])
            if profile_branches!=len(events):
                raise AssertionError("A qualifying branch was dropped or threshold filtering changed")
            n=len(active_regions)
            candidates=sum(len(cs) for _,cs in active_regions)
            gt=score_regions(active_regions)
            runner_regions=[(r,[c for c in cs if c["minimum_runner_up_gap"] is not None
                                and c["minimum_runner_up_gap"]<threshold]) for r,cs in active_regions]
            runner_regions=[(r,cs) for r,cs in runner_regions if cs]
            runner_gt=score_regions(runner_regions)
            added_rescues=[]
            if gt is not None:
                runner_hits={r["region_id"] for r,cs in runner_regions
                             if not r["primary_correct"] and any(c["correct"] for c in cs)}
                added_rescues=[r["region_id"] for r,cs in active_regions
                               if not r["primary_correct"] and any(c["correct"] for c in cs)
                               and r["region_id"] not in runner_hits]
            tables.append({
                "gap":gap,"fork_sites":sum(s["counts"][str(gap)]>0 for r in selected for s in r["result"]["sites"]),
                "branches":len(events),"extra_decoder_rows":sum(e["extra_decoder_rows"] for e in events),
                "raw_alternatives":raw_alternatives,"distinct_region_alternatives":candidates,
                "regions_with_alternatives":n,"covered_primary_words":covered_words,
                "primary_word_coverage":covered_words/word_total if word_total else None,
                "clips_with_alternatives":clips,"clip_coverage":clips/len(selected),
                "single_edit_effects":dict(effects),"ground_truth":gt,
                "runner_up_only":{"regions":len(runner_regions),
                                  "alternatives":sum(len(cs) for _,cs in runner_regions),
                                  "ground_truth":runner_gt},
                "rescues_added_beyond_runner_up":added_rescues,
                "ground_truth_excluding_surface_sensitive":score_regions(
                    [(r,cs) for r,cs in active_regions if not r.get("surface_sensitive",False)]),
            })
        summaries[label]={"clips":len(selected),"primary_words":word_total,"primary_text_tokens":token_total,
                          "reference_words":sum(r["baseline"]["reference_words"] for r in selected),
                          "baseline_errors":sum(r["baseline"]["errors"] for r in selected),"gaps":tables}

    profiles=[]
    for gap in [*gaps,*meta["profile_only_gaps"]]:
        sites=[s for row in rows for s in row["result"]["sites"]]
        counts=[s["counts"][str(gap)] for s in sites]
        profiles.append({"gap":gap,"decoded":gap in gaps,"fork_sites":sum(c>0 for c in counts),
                         "branches":sum(counts),"max_width":max(counts,default=0),
                         "entire_finite_text_vocabulary_sites":sum(c==s["eligible_text_alternatives"] and c>0 for c,s in zip(counts,sites))})
    result={
        "input":args.input,"audit":args.audit,"ground_truth_audit_complete":not missing,
        "missing_audit_regions":missing,"primary_verified":all(r["primary_verified"] for r in rows),
        "definition_alternative_ratio":"Primary lexical word positions touched by at least one displayed alternative / all primary lexical words; each word counted once. Distinct from candidate or region counts.",
        "definition_region":annotations["unit"],"review":annotations["review"],
        "definitions_ground_truth":"Strict normalized reference phrase match. A: primary exact; B: primary not exact and at least one alternative exact; C: neither exact. Partial improvements remain C. Categories partition regions with alternatives.",
        "profile":profiles,"subsets":summaries,
    }
    (ROOT/args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    with (ROOT/args.output).with_suffix(".csv").open("w",newline="",encoding="utf-8-sig") as sink:
        writer=csv.writer(sink)
        writer.writerow(["subset","gap","fork_sites","branches","regions","alternatives","covered_words","total_primary_words",
                         "primary_correct","alternative_rescue","neither_correct"])
        for name,part in summaries.items():
            for line in part["gaps"]:
                gt=line["ground_truth"] or {}
                writer.writerow([name,line["gap"],line["fork_sites"],line["branches"],line["regions_with_alternatives"],
                                 line["distinct_region_alternatives"],line["covered_primary_words"],part["primary_words"],
                                 gt.get("primary_correct"),gt.get("alternative_rescue"),gt.get("neither_correct")])
    print(json.dumps({"regions":len(regions),"missing_audit":missing,
                      "profile":profiles,"all":summaries["all"]},ensure_ascii=False,indent=2))
    if args.require_audit and missing:
        raise ValueError("Reference audit incomplete")


if __name__=="__main__":
    main()