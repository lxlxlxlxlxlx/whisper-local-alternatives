import json
from pathlib import Path
from analyze import metrics
from local_whisper.metrics import word_error_labels
ROOT=Path(__file__).resolve().parents[1]
clean={r["id"]:r for r in map(json.loads,(ROOT/"results/main.jsonl").read_text().splitlines())}
noise=list(map(json.loads,(ROOT/"results/noise.jsonl").read_text().splitlines()))
parents=sorted({r["parent_id"] for r in noise})
groups={"clean_matched":[clean[k] for k in parents]}
groups.update({c:[r for r in noise if r["condition"]==c] for c in sorted({r["condition"] for r in noise})})
result={}
for label,rows in groups.items():
    for r in rows:
        labs,_=word_error_labels(r["reference"],r["words"],r["methods"]["greedy"]["text"])
        for w,e in zip(r["words"],labs):w["error"]=e
    result[label]=metrics(rows)
(ROOT/"results/noise_summary.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:{key:v[key] for key in ["clips","reference_words","low_word_fraction","flagged_error_recall_lexical",
      "errors_high_conf_fraction","deletions_without_confidence","recovery_within3_eligible",
      "recovery_within3_eligible_n","textual_convergence_fraction","methods"]} for k,v in result.items()},indent=2))
