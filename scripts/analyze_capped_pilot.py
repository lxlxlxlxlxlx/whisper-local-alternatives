"""Fixed-region cap/gap evaluation on a fresh pilot with explicit alignment ambiguity."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from whisper.tokenizer import get_tokenizer
from local_whisper.metrics import normalize, errors
from scripts.analyze_all_gap import group_regions
from scripts.analyze_branch_caps import summarize

ROOT = Path(__file__).resolve().parents[1]


def distances(a, b):
    table = [[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(len(a)+1): table[i][0] = i
    for j in range(len(b)+1): table[0][j] = j
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            table[i][j] = min(table[i-1][j]+1, table[i][j-1]+1,
                              table[i-1][j-1]+(a[i-1] != b[j-1]))
    return table


def possible_reference_boundaries(ref, hyp, boundaries):
    left = distances(ref,hyp)
    right = distances(ref[::-1],hyp[::-1])
    total = left[-1][-1]
    return [[i for i in range(len(ref)+1)
             if left[i][j]+right[len(ref)-i][len(hyp)-j] == total] for j in boundaries]


def annotate(region, row, tok, overrides):
    tokens = row["result"]["tokens"]
    prefix = normalize(tok.decode(tokens[:region["start"]])).split()
    original = normalize(region["original"]).split()
    suffix = normalize(tok.decode(tokens[region["end"]:])).split()
    hyp = normalize(row["result"]["text"]).split()
    ref = normalize(row["reference"]).split()
    override = overrides.get(region["region_id"])
    if override:
        a,b = override["reference_word_start"], override["reference_word_end"]
        assert " ".join(ref[a:b]) == normalize(override["reference_target"])
        region["alignment_review"] = override["note"]
    elif prefix+original+suffix != hyp:
        region["alignment_pending"] = "Normalization crosses region boundary"
        return region
    else:
        starts, ends = possible_reference_boundaries(ref,hyp,[len(prefix),len(prefix)+len(original)])
        if len(starts) != 1 or len(ends) != 1:
            region["alignment_pending"] = "Multiple optimal full-transcript edit alignments"
            region["possible_reference_starts"] = starts
            region["possible_reference_ends"] = ends
            region["possible_targets"] = [{"start":a,"end":b,"text":" ".join(ref[a:b])}
                                           for a in starts for b in ends if a<=b]
            return region
        a,b = starts[0], ends[0]
        region["alignment_review"] = "Unique boundaries across all minimum-edit full-transcript alignments"
    target = " ".join(ref[a:b])
    region.update(reference_word_start=a, reference_word_end=b, reference_target=target,
                  primary_correct=normalize(region["original"]) == target,
                  primary_region_errors=errors(target, region["original"])["errors"])
    for c in region["candidates"]:
        c["correct"] = c["normalized"] == target
        c["region_errors"] = errors(target,c["text"])["errors"]
    return region


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",default="results/ami_capped.jsonl")
    p.add_argument("--output",default="results/ami_capped_summary.json")
    p.add_argument("--audit",default="results/ami_reference_audit.json")
    args=p.parse_args()
    rows=[json.loads(l) for l in (ROOT/args.input).read_text().splitlines()]
    meta=json.loads((ROOT/args.input).with_suffix(".meta.json").read_text())
    tok=get_tokenizer(True,num_languages=100,language="en",task="transcribe")
    audit=ROOT/args.audit
    overrides={r["region_id"]:r for r in json.loads(audit.read_text())["entries"]} if audit.exists() else {}
    regions=[annotate(region,row,tok,overrides) for row in rows for region in group_regions(row,tok)]
    pending=[r for r in regions if "alignment_pending" in r]
    dest=ROOT/args.output
    dest.with_name(dest.stem.replace("_summary", "_regions")+".json").write_text(json.dumps(regions,indent=2)+"\n")
    data={"input":args.input,"primary_verified":all(r["primary_verified"] for r in rows),
          "ground_truth_audit_complete":not pending, "pending_regions":[r["region_id"] for r in pending],
          "protocol":"Fixed overlap-components at gap .30, cap 8. Text normalized by Whisper English normalizer. Reference boundaries derived from full-transcript edit alignment; ambiguous boundaries need explicit reference-text audit. No audio adjudication. A/B/C are region counts, not individual alternatives.",
          "subsets":{}}
    for label in ("all","dev","eval"):
        part=rows if label=="all" else [r for r in rows if r["split"]==label]
        refwords=sum(r["baseline"]["reference_words"] for r in part)
        errs=sum(r["baseline"]["errors"] for r in part)
        data["subsets"][label]={"clips":len(part),"reference_words":refwords,"baseline_errors":errs,
            "baseline_wer":errs/refwords,"truncated":sum(r["result"]["truncated"] for r in part),
            "primary_decoder_rows":sum(r["result"]["primary_decoder_rows"] for r in part),
            "sweeps":[summarize(part,regions,g,c) for g in meta["decode_gaps"] for c in (1,2,3,4,8)]}
    dest.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps({"pending":len(pending),"total_regions":len(regions),
                      **{k:{kk:vv for kk,vv in v.items() if kk!="sweeps"} for k,v in data["subsets"].items()}},indent=2))
    for r in pending:
        print(json.dumps({k:r[k] for k in ("region_id","original","primary","reference","possible_targets") if k in r}))


if __name__ == "__main__":
    main()