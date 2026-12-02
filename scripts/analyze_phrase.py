import json,argparse
from pathlib import Path
from analyze import ci_delta
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument("--input",default="results/phrase.jsonl")
parser.add_argument("--output",default="results/phrase_summary.json")
args=parser.parse_args()
rows=list(map(json.loads,(ROOT/args.input).read_text().splitlines()))
summary={}
for label,part in [("all",rows),("eval",[r for r in rows if r["split"]=="eval"])]+[(c,[r for r in rows if r["corpus"]==c]) for c in sorted({r["corpus"] for r in rows})]:
    den=sum(r["methods"]["greedy"]["reference_words"] for r in part)
    vals={}
    for method in ["greedy","phrase_h0","phrase_h1","phrase_h3","phrase_oracle"]:
        vals[method]={"errors":sum(r["methods"][method]["errors"] for r in part),
            "wer":sum(r["methods"][method]["errors"] for r in part)/den,
            "delta_pp_ci95":ci_delta(part,method),
            "reference_terms":sum(r["methods"][method]["reference_terms"] for r in part),
            "missed_terms":sum(r["methods"][method]["missed_terms"] for r in part),
            "false_terms":sum(r["methods"][method]["false_terms"] for r in part),
            "improved_clips":sum(r["methods"][method]["errors"]<r["methods"]["greedy"]["errors"] for r in part),
            "worsened_clips":sum(r["methods"][method]["errors"]>r["methods"]["greedy"]["errors"] for r in part)}
    g=sum(r["timing"]["greedy"] for r in part);p=sum(r["timing"]["phrase"] for r in part);e=sum(r["timing"]["encoder"] for r in part)
    summary[label]={"clips":len(part),"reference_words":den,"methods":vals,
                    "decoder_ratio":p/g,"encoder_decoder_ratio":(e+p)/(e+g),
                    "encoder_decoder_rtf":(e+p)/sum(r["duration"] for r in part)}
(ROOT/args.output).write_text(json.dumps(summary,indent=2))
print(json.dumps(summary["all"],indent=2))
r=next(r for r in rows if r["id"]=="primock_day5_consultation08_patient_057")
print("INHALER",json.dumps({"methods":r["methods"],"regions":[{"start":a["start"],"end":a["end"],"alternatives":[c["text"] for c in a["candidates"]]} for a in r["regions"]]},indent=2))
