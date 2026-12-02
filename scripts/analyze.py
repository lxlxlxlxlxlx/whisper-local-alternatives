"""Recompute labels, aggregate statistics and draw standalone research figures."""
from __future__ import annotations
import argparse,collections,csv,itertools,json,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from local_whisper.metrics import auc,recoveries,word_error_labels,errors
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
METHODS=["greedy","beam5","local_h0","local_h1","local_h3","local_h3_margin1","oracle_pool"]

def ratio(a,b):return a/b if b else None
def mean(x):return float(np.mean(x)) if len(x) else None

def ci_delta(rows,method,reps=2000):
    groups=sorted({r["group"] for r in rows})
    if len(groups)<2:return [None,None]
    values=[]
    for group in groups:
        part=[r for r in rows if r["group"]==group]
        values.append([sum(r["methods"][method]["errors"]-r["methods"]["greedy"]["errors"] for r in part),
                       sum(r["methods"]["greedy"]["reference_words"] for r in part)])
    array=np.asarray(values)
    rng=np.random.default_rng(20261105)
    sample=array[rng.integers(len(array),size=(reps,len(array)))].sum(axis=1)
    delta=100*sample[:,0]/sample[:,1]
    return [float(x) for x in np.percentile(delta,[2.5,97.5])]

def metrics(rows):
    words=[w for r in rows for w in r["words"]]
    lows=[w for w in words if w["confidence"]<.6]
    errs=[w for w in words if w["error"]]
    rec=[x for r in rows for x in recoveries([w["confidence"] for w in r["words"]])]
    eligible=[x for x in rec if x["within3_evaluable"]]
    finite=[x["distance"] for x in rec if x["distance"] is not None]
    alternatives=[c for r in rows for region in r["regions"] for c in region["candidates"][1:]]
    known=[c for c in alternatives if "textual_convergence" in c]
    full_context=[c for r in rows for region in r["regions"]
                  if region["context_words_available"]==3 for c in region["candidates"][1:]]
    strong_context=[c for r in rows for region in r["regions"]
                    if region["context_words_available"]==3 and region["context_high_confidence"]
                    for c in region["candidates"][1:]]
    regions=[region for r in rows for region in r["regions"]]
    ret={"clips":len(rows),"audio_seconds":sum(r["duration"] for r in rows),"groups":len({r["group"] for r in rows}),
         "reference_words":sum(r["methods"]["greedy"]["reference_words"] for r in rows),"hypothesis_words":len(words),
         "low_words":len(lows),"low_word_fraction":ratio(len(lows),len(words)),
         "flagged_error_precision":ratio(sum(w["error"] for w in lows),len(lows)),
         "flagged_error_recall_lexical":ratio(sum(w["error"] for w in lows),len(errs)),
         "high_conf_wrong_fraction":ratio(sum(w["error"] and w["confidence"]>=.8 for w in words),sum(w["confidence"]>=.8 for w in words)),
         "errors_high_conf_fraction":ratio(sum(w["error"] and w["confidence"]>=.8 for w in words),len(errs)),
         "word_errors":len(errs),"deletions_without_confidence":sum(r["methods"]["greedy"]["deletions"] for r in rows),
         "low_runs":len(rec),"run_length_median":float(np.median([x["length"] for x in rec])) if rec else None,
         "runs_length_1_fraction":mean([x["length"]==1 for x in rec]),
         "runs_length_le3_fraction":mean([x["length"]<=3 for x in rec]),
         "recoveries_observed":len(finite),"recovery_censored_or_absent":len(rec)-len(finite),
         "recovery_median_observed":float(np.median(finite)) if finite else None,
         "recovery_within3_eligible_n":len(eligible),
         "recovery_within3_eligible":mean([x["distance"] is not None and x["distance"]<=3 for x in eligible]),
         "recovery_within3_all_lower_bound":mean([x["distance"] is not None and x["distance"]<=3 for x in rec]),
         "regions_explored":len(regions),"candidate_alternatives":len(alternatives),
         "textual_convergence_n":len(known),
         "textual_convergence_fraction":mean([c["textual_convergence"]["matched"] for c in known]),
         "js_after3_median":float(np.median([c["distribution_after_context"]["js_nats"] for c in alternatives])) if alternatives else None,
         "js_after3_mean":mean([c["distribution_after_context"]["js_nats"] for c in alternatives]),
         "argmax_agreement_after3":mean([c["distribution_after_context"]["next_argmax_equal"] for c in alternatives]),
         "high_conf_context_regions":sum(r["context_high_confidence"] and r["context_words_available"]==3 for r in regions),
         "truncated_clips":sum(r["truncated"] for r in rows),
         "peak_cuda_mb":max(r["peak_cuda_mb"] for r in rows)}
    ret["full3_context_candidates"]=len(full_context)
    ret["full3_context_js_median"]=float(np.median([c["distribution_after_context"]["js_nats"] for c in full_context])) if full_context else None
    ret["full3_context_argmax_agreement"]=mean([c["distribution_after_context"]["next_argmax_equal"] for c in full_context])
    ret["high_conf_full3_candidates"]=len(strong_context)
    ret["high_conf_full3_argmax_agreement"]=mean([c["distribution_after_context"]["next_argmax_equal"] for c in strong_context])
    ret["full3_js_not_zero_fraction"]=mean([c["distribution_after_context"]["js_nats"]>1e-8 for c in full_context])
    from local_whisper.metrics import convergence
    ret["convergence_sensitivity"]={}
    for match in [2,3,4]:
        observed=[];eligible=[]
        for r in rows:
            for region in r["regions"]:
                suffix=" ".join(w["text"] for w in r["words"][region["word_index"]+region["span_words"]:])
                for c in region["candidates"][1:]:
                    if "continuation" not in c:continue
                    check=convergence(suffix,c["continuation"]["text"],match=match)
                    observed.append(check["matched"])
                    if check["baseline_words"]>=match and check["branch_words"]>=match:
                        eligible.append(check["matched"])
        ret["convergence_sensitivity"][str(match)]={"all":mean(observed),"eligible":mean(eligible),"eligible_n":len(eligible)}
    ret["auroc"]={key:auc([w["error"] for w in words],
                         [w[key] if key=="entropy" else -w[key] for w in words])
                  for key in ["confidence","geomean","first_prob","mean_prob","raw_min_prob","entropy","margin"]}
    ret["methods"]={}
    for method in METHODS:
        vals=[r["methods"][method] for r in rows]
        err=sum(v["errors"] for v in vals);den=ret["reference_words"]
        ret["methods"][method]={"errors":err,"wer":err/den,
            **{k:sum(v[k] for v in vals) for k in ["substitutions","deletions","insertions","reference_terms","matched_terms","missed_terms","false_terms"]},
            "improved_clips":sum(r["methods"][method]["errors"]<r["methods"]["greedy"]["errors"] for r in rows),
            "worsened_clips":sum(r["methods"][method]["errors"]>r["methods"]["greedy"]["errors"] for r in rows),
            "delta_pp_ci95":ci_delta(rows,method)}
    timing={k:sum(r["timing"][k] for r in rows) for k in ["encoder","greedy","beam5","trace","local_bundle","local_extra","diagnostics"]}
    timing["beam_decoder_ratio"]=timing["beam5"]/timing["greedy"]
    timing["local_decoder_ratio"]=timing["local_bundle"]/timing["greedy"]
    timing["trace_decoder_ratio"]=timing["trace"]/timing["greedy"]
    for name,key in [("greedy","greedy"),("beam","beam5"),("local","local_bundle")]:
        total=timing["encoder"]+timing[key]
        timing[name+"_encoder_decoder_rtf"]=total/ret["audio_seconds"]
        timing[name+"_encoder_decoder_ratio"]=total/(timing["encoder"]+timing["greedy"])
        timing[name+"_clip_latency_p50"]=float(np.median([r["timing"]["encoder"]+r["timing"][key] for r in rows]))
        timing[name+"_clip_latency_p95"]=float(np.percentile([r["timing"]["encoder"]+r["timing"][key] for r in rows],95))
    ret["timing"]=timing
    # Selection evidence evaluated independently at each region (no interaction).
    ret["lookahead_selection"]={}
    for h in [0,1,3]:
        gains=[];losses=[];changes=0;oracle=0
        for r in rows:
            base=r["methods"]["greedy"]["errors"]
            for region in r["regions"]:
                cs=region["candidates"]
                best=max(cs,key=lambda c:c["scores"][str(h)])
                gain=base-best["single_edit_errors"]
                gains.append(max(gain,0));losses.append(max(-gain,0))
                changes+=not best["is_baseline"]
                oracle+=base-min(c["single_edit_errors"] for c in cs)
        ret["lookahead_selection"][str(h)]={"errors_fixed":sum(gains),"errors_added":sum(losses),
                                             "changes":changes,"oracle_fixes_sum":oracle}
    return ret

def shuffled(rows,reps=400):
    rng=np.random.default_rng(20261105)
    recovery=[];single=[];le3=[]
    values=[np.array([w["confidence"] for w in r["words"]]) for r in rows]
    for _ in range(reps):
        runs=[x for v in values for x in recoveries(rng.permutation(v))]
        eligible=[x for x in runs if x["within3_evaluable"]]
        recovery.append(mean([x["distance"] is not None and x["distance"]<=3 for x in eligible]))
        single.append(mean([x["length"]==1 for x in runs]))
        le3.append(mean([x["length"]<=3 for x in runs]))
    return {k:{"mean":mean(v),"interval95":np.percentile(v,[2.5,97.5]).tolist()} for k,v in
            [("within3",recovery),("singleton",single),("run_le3",le3)]}

def inline_summary(rows,inline):
    table={}
    for label,sub in [("all",rows),("eval",[r for r in rows if r["split"]=="eval"])]+[
        (c,[r for r in rows if r["corpus"]==c]) for c in sorted({r["corpus"] for r in rows})]:
        vals=[inline[r["id"]] for r in sub if r["id"] in inline]
        if len(vals)!=len(sub):continue
        den=sum(v["greedy"]["reference_words"] for v in vals)
        g=sum(v["greedy"]["errors"] for v in vals);a=sum(v["inline"]["errors"] for v in vals)
        tg=sum(v["timing"]["greedy"] for v in vals);ta=sum(v["timing"]["inline"] for v in vals)
        te=sum(v["timing"]["encoder"] for v in vals)
        # Same grouped bootstrap machinery.
        temp=[{**v,"methods":{"greedy":v["greedy"],"inline":v["inline"]}} for v in vals]
        table[label]={"clips":len(vals),"greedy_errors":g,"inline_errors":a,"wer":a/den,
            "delta_pp":100*(a-g)/den,"delta_pp_ci95":ci_delta(temp,"inline"),
            "decoder_ratio":ta/tg,"encoder_decoder_ratio":(te+ta)/(te+tg),
            "rtf":(te+ta)/sum(v["duration"] for v in vals),
            "improved_clips":sum(v["inline"]["errors"]<v["greedy"]["errors"] for v in vals),
            "worsened_clips":sum(v["inline"]["errors"]>v["greedy"]["errors"] for v in vals),
            "forks":sum(len(v["inline"]["events"]) for v in vals),
            "non_greedy_choices":sum(e["selected_rank"]>0 for v in vals for e in v["inline"]["events"]),
            "reference_terms":sum(v["inline"]["reference_terms"] for v in vals),
            "missed_terms":sum(v["inline"]["missed_terms"] for v in vals),
            "false_terms":sum(v["inline"]["false_terms"] for v in vals),
            "baseline_tokenization_agrees":all(v["greedy"]["text"]==r["methods"]["greedy"]["text"] for v,r in zip(vals,sub))}
    return table

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="results/main.jsonl")
    p.add_argument("--prefix",default="main");args=p.parse_args()
    rows=[json.loads(s) for s in (ROOT/args.input).read_text().splitlines()]
    # Recompute labels from full-normalized strings, including numeric merges.
    for r in rows:
        labels,_=word_error_labels(r["reference"],r["words"],r["methods"]["greedy"]["text"])
        for w,label in zip(r["words"],labels):w["error"]=label
    groups={"all":rows,"eval":[r for r in rows if r["split"]=="eval"],
            **{c:[r for r in rows if r["corpus"]==c] for c in sorted({r["corpus"] for r in rows})}}
    summary={k:metrics(v) for k,v in groups.items() if v}
    summary["shuffle_null"]=shuffled(rows)
    inlinefile=OUT/"inline.jsonl"
    inline={json.loads(s)["id"]:json.loads(s) for s in inlinefile.read_text().splitlines()} if inlinefile.exists() else {}
    summary["inline"]=inline_summary(rows,inline)
    (OUT/(args.prefix+"_summary.json")).write_text(json.dumps(summary,indent=2,allow_nan=False))
    with (OUT/(args.prefix+"_table.csv")).open("w") as f:
        writer=csv.writer(f);writer.writerow(["subset","method","clips","words","errors","wer_percent","delta_ci95_low_pp","delta_ci95_high_pp","medical_misses","medical_false_additions"])
        for subset,data in summary.items():
            if "methods" not in data:continue
            for method,v in data["methods"].items():
                writer.writerow([subset,method,data["clips"],data["reference_words"],v["errors"],100*v["wer"],
                                 *v["delta_pp_ci95"],v["missed_terms"],v["false_terms"]])
    examples={"selection_improvements":[],"selection_regressions":[],"oracle_only":[],"medical_multi_token":[],"persistent_uncertainty":[]}
    for row in rows:
        b=row["methods"]["greedy"];l=row["methods"]["local_h3"];o=row["methods"]["oracle_pool"]
        ex={"id":row["id"],"reference":row["reference"],"greedy":b["text"],"selected":l["text"],
            "oracle":o["text"],"errors":[b["errors"],l["errors"],o["errors"]]}
        if l["errors"]<b["errors"]:examples["selection_improvements"].append(ex)
        if l["errors"]>b["errors"]:examples["selection_regressions"].append(ex)
        if o["errors"]<b["errors"] and l["errors"]>=b["errors"]:examples["oracle_only"].append(ex)
        if any(x["length"]>=3 for x in row["recovery"]):examples["persistent_uncertainty"].append(ex)
        for region in row["regions"]:
            wi=region["word_index"]
            if row["corpus"] in ["primock","medical_lessons"] and row["words"][wi]["token_count"]>1:
                examples["medical_multi_token"].append({**ex,"word":row["words"][wi],
                    "candidates":[{"text":c["text"],"scores":c["scores"],"single_edit_errors":c["single_edit_errors"]}
                                  for c in region["candidates"]]})
    (OUT/(args.prefix+"_examples.json")).write_text(json.dumps(examples,indent=2))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    methods=["greedy","beam5","local_h0","local_h3","oracle_pool"]
    labels=["Greedy","Beam 5","Local, 0 words","Local, 3 words","Candidate oracle"]
    wer=[100*summary["all"]["methods"][m]["wer"] for m in methods]
    axes[0,0].bar(labels,wer,color=["#334155","#6366f1","#0f766e","#0d9488","#f59e0b"])
    axes[0,0].set(ylabel="WER (%)",title=f"{len(rows)} clips: actual selection versus oracle")
    axes[0,0].tick_params(axis="x",rotation=18)
    rec=[x for r in rows for x in recoveries([w["confidence"] for w in r["words"]]) if x["within3_evaluable"]]
    xs=list(range(1,9))
    # Each horizon's denominator has adequate followup; not one survival curve.
    observed=[]
    for h in xs:
        eligible=[x for r in rows for x in recoveries([w["confidence"] for w in r["words"]]) if x["followup_words"]>=h+1]
        observed.append(mean([x["distance"] is not None and x["distance"]<=h for x in eligible]))
    axes[0,1].plot(xs,observed,"o-",color="#0d9488",label="Observed (eligible at each horizon)")
    axes[0,1].scatter([3],[summary["shuffle_null"]["within3"]["mean"]],color="#f59e0b",label="Shuffled mean at 3")
    axes[0,1].set(xlabel="Words after last low-confidence word",ylabel="Fraction recovered",
                  ylim=(0,1),title="Recovery = two words with min P ≥ 0.8")
    axes[0,1].legend(fontsize=8)
    corpora=sorted({r["corpus"] for r in rows});x=np.arange(len(corpora))
    for i,m in enumerate(["greedy","local_h3","oracle_pool"]):
        axes[1,0].bar(x+(i-1)*.25,[100*summary[c]["methods"][m]["wer"] for c in corpora],.25,label=m)
    axes[1,0].set(xticks=x,xticklabels=corpora,ylabel="WER (%)",title="Domain breakdown")
    axes[1,0].tick_params(axis="x",rotation=12);axes[1,0].legend(fontsize=8)
    t=summary["all"]["timing"]
    names=["Greedy","Beam 5","Local bundle"];ratios=[1,t["beam_encoder_decoder_ratio"],t["local_encoder_decoder_ratio"]]
    if "all" in summary["inline"]:names.append("Inline fork");ratios.append(summary["inline"]["all"]["encoder_decoder_ratio"])
    axes[1,1].bar(names,ratios,color="#64748b")
    axes[1,1].axhline(1,color="black",ls="--",lw=1)
    axes[1,1].set(ylabel="Encoder + decoder time / greedy",title="Warm RTX 3090; audio/mel I/O excluded")
    fig.savefig(OUT/(args.prefix+"_overview.png"),dpi=180);plt.close(fig)
    print(json.dumps({k:summary["all"][k] for k in ["clips","reference_words","low_word_fraction","flagged_error_precision",
          "flagged_error_recall_lexical","runs_length_1_fraction","recovery_within3_eligible",
          "textual_convergence_fraction","js_after3_median","argmax_agreement_after3","methods","timing"]},indent=2))
    print("SHUFFLE",json.dumps(summary["shuffle_null"]))
    print("INLINE",json.dumps(summary["inline"]))
if __name__=="__main__":main()
