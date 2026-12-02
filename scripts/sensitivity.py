import json
from pathlib import Path
import numpy as np
from local_whisper.metrics import word_error_labels
ROOT=Path(__file__).resolve().parents[1]
rows=list(map(json.loads,(ROOT/"results/main.jsonl").read_text().splitlines()))
out={}
for name,part in [("all",rows),("eval",[r for r in rows if r["split"]=="eval"])]:
    words=[]
    for r in part:
        labels,_=word_error_labels(r["reference"],r["words"],r["methods"]["greedy"]["text"])
        for w,label in zip(r["words"],labels):words.append({**w,"error":label})
    errs=sum(w["error"] for w in words)
    out[name]=[]
    for threshold in [.2,.3,.4,.5,.6,.7,.8,.9]:
        flagged=[w for w in words if w["confidence"]<threshold]
        found=sum(w["error"] for w in flagged)
        out[name].append({"threshold":threshold,"flagged":len(flagged),"coverage":len(flagged)/len(words),
                         "precision":found/len(flagged) if flagged else None,"recall":found/errs})
(ROOT/"results/threshold_sensitivity.json").write_text(json.dumps(out,indent=2))
# Show noise cases where future context discarded a useful candidate.
noise=list(map(json.loads,(ROOT/"results/noise.jsonl").read_text().splitlines()))
failure=[{"id":r["id"],"reference":r["reference"],"greedy":r["methods"]["greedy"]["text"],
          "h0":r["methods"]["local_h0"]["text"],"h3":r["methods"]["local_h3"]["text"],
          "errors":[r["methods"][m]["errors"] for m in ["greedy","local_h0","local_h3"]]}
         for r in noise if r["methods"]["local_h0"]["errors"]<r["methods"]["local_h3"]["errors"]]
(ROOT/"results/lookahead_failures.json").write_text(json.dumps(failure,indent=2))
print("future context failures",json.dumps(failure,indent=2))
print("thresholds",json.dumps(out["all"]))
