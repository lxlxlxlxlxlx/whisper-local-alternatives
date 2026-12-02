"""Candidate-only coverage, unchanged primary WER and matched runtime."""
from __future__ import annotations
import argparse,collections,csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def cluster_ci(rows,method,field="oracle_gain"):
    groups=sorted({r["group"] for r in rows})
    if len(groups)<2:return [None,None]
    vals=[]
    for group in groups:
        part=[r for r in rows if r["group"]==group]
        if field=="oracle_gain":
            vals.append([sum(r["methods"][method]["oracle"]["errors"]-r["baseline"]["errors"] for r in part),
                         sum(r["baseline"]["reference_words"] for r in part)])
        else:
            vals.append([sum(r["methods"][method]["seconds"] for r in part),
                         sum(r["methods"]["no_branch"]["seconds"] for r in part)])
    a=np.array(vals);rng=np.random.default_rng(20261105)
    draws=a[rng.integers(len(a),size=(2000,len(a)))].sum(1)
    ratio=draws[:,0]/draws[:,1]
    if field=="oracle_gain":ratio*=100
    return np.percentile(ratio,[2.5,97.5]).tolist()

def aggregate(rows):
    den=sum(r["baseline"]["reference_words"] for r in rows)
    err=sum(r["baseline"]["errors"] for r in rows)
    baseline_s=sum(r["methods"]["no_branch"]["seconds"] for r in rows)
    encoder_s=sum(r["encoder_seconds"] for r in rows)
    official_s=sum(r["official_seconds"] for r in rows)
    duration=sum(r["duration"] for r in rows)
    baseline_rows=sum(r["methods"]["no_branch"]["decoder_rows"] for r in rows)
    result={"clips":len(rows),"words":den,"baseline_errors":err,"baseline_wer":err/den,
            "audio_seconds":duration,"primary_verified":all(r["primary_verified_every_repeat"] for r in rows),
            "encoder_seconds":encoder_s,"no_branch_decoder_seconds":baseline_s,"official_decoder_seconds_single_repeat":official_s,
            "source_clusters":len({r["group"] for r in rows}),"methods":{}}
    for method in rows[0]["methods"]:
        vals=[r["methods"][method] for r in rows]
        events=[e for v in vals for e in v["events"]]
        alts=[c for v in vals for c in v["alternatives"]]
        seconds=sum(v["seconds"] for v in vals)
        oracle_errors=sum(v["oracle"]["errors"] for v in vals)
        oracle_terms={k:sum(v["oracle"][k] for v in vals) for k in
                      ("reference_terms","matched_terms","missed_terms","false_terms")}
        matches=[e for e in events if e["stop_reason"]=="rejoined"]
        improvement_examples=[]
        for r in rows:
            v=r["methods"][method]
            if v["oracle"]["errors"]<r["baseline"]["errors"]:
                improvement_examples.append({"id":r["id"],"reference":r["reference"],
                   "primary":r["baseline"]["text"],"oracle":v["oracle"]["text"],
                   "gain":r["baseline"]["errors"]-v["oracle"]["errors"],
                   "selected":[v["alternatives"][i] for i in v["oracle"]["selection"]]})
        result["methods"][method]={"forks":len(events),"alternatives":len(alts),
            "alternative_clips":sum(bool(v["alternatives"]) for v in vals),
            "stop_reasons":dict(collections.Counter(e["stop_reason"] for e in events)),
            "alternative_status":dict(collections.Counter(e["alternative_status"] for e in events)),
            "rejoin_fraction":len(matches)/len(events) if events else None,
            "branch_tokens_mean":float(np.mean([e["branch_tokens"] for e in events])) if events else None,
            "branch_tokens_median":float(np.median([e["branch_tokens"] for e in events])) if events else None,
            "branch_tokens_p95":float(np.percentile([e["branch_tokens"] for e in events],95)) if events else None,
            "shared_word_suffix_alternatives":sum(c["shared_suffix_tokens"]>0 for c in alts),
            "oracle_errors":oracle_errors,"oracle_wer":oracle_errors/den,"oracle_gain":err-oracle_errors,
            "oracle_delta_pp_ci95":cluster_ci(rows,method),
            "oracle_terms":oracle_terms,
            "improved_oracle_clips":len(improvement_examples),
            "individually_improving_alternatives":sum(c["single_edit_errors"]<r["baseline"]["errors"]
                for r in rows for c in r["methods"][method]["alternatives"]),
            "decoder_seconds":seconds,"decoder_ratio":seconds/baseline_s,
            "decoder_ratio_cluster_ci95":cluster_ci(rows,method,"runtime"),
            "encoder_decoder_ratio":(encoder_s+seconds)/(encoder_s+baseline_s),
            "versus_official_decoder_ratio_single_repeat":seconds/official_s,
            "versus_official_total_ratio_single_repeat":(encoder_s+seconds)/(encoder_s+official_s),
            "encoder_decoder_rtf":(encoder_s+seconds)/duration,
            "decoder_rows":sum(v["decoder_rows"] for v in vals),
            "extra_decoder_rows":sum(v["decoder_rows"] for v in vals)-baseline_rows,
            "examples":improvement_examples}
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default="results/branch_alternatives_v2.jsonl")
    p.add_argument("--output",default="results/branch_summary.json")
    args=p.parse_args()
    rows=list(map(json.loads,(ROOT/args.input).read_text().splitlines()))
    parts={"all":rows,"dev":[r for r in rows if r["split"]=="dev"],
           "eval":[r for r in rows if r["split"]=="eval"]}
    parts.update({c:[r for r in rows if r["corpus"]==c] for c in sorted({r["corpus"] for r in rows})})
    if "condition" in rows[0]:
        parts.update({c:[r for r in rows if r["condition"]==c] for c in sorted({r["condition"] for r in rows})})
    out={k:aggregate(v) for k,v in parts.items() if v}
    (ROOT/args.output).write_text(json.dumps(out,indent=2))
    csvpath=(ROOT/args.output).with_suffix(".csv")
    with csvpath.open("w") as f:
        writer=csv.writer(f);writer.writerow(["subset","method","clips","words","primary_errors",
          "forks","alternatives","oracle_errors","oracle_wer","decoder_ratio","total_ratio"])
        for subset,part in out.items():
            for method,s in part["methods"].items():
                writer.writerow([subset,method,part["clips"],part["words"],part["baseline_errors"],
                  s["forks"],s["alternatives"],s["oracle_errors"],s["oracle_wer"],
                  s["decoder_ratio"],s["encoder_decoder_ratio"]])
    for subset in ["all","eval"]:
        if subset not in out:continue
        print(subset,out[subset]["clips"],"primary errors",out[subset]["baseline_errors"])
        for name,s in out[subset]["methods"].items():
            print(name,json.dumps({k:s[k] for k in ["forks","alternatives","rejoin_fraction","branch_tokens_mean",
              "shared_word_suffix_alternatives","oracle_errors","oracle_gain","oracle_terms",
              "decoder_ratio","encoder_decoder_ratio","extra_decoder_rows"]}))
    print("saved",args.output)
if __name__=="__main__":main()
