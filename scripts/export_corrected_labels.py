import json
from pathlib import Path
from local_whisper.metrics import word_error_labels
rows=[]
for line in Path("results/main.jsonl").read_text().splitlines():
    r=json.loads(line)
    labels,deletions=word_error_labels(r["reference"],r["words"],r["methods"]["greedy"]["text"])
    rows.append({"id":r["id"],"deletions":deletions,"words":[{**w,"error":e} for w,e in zip(r["words"],labels)]})
Path("results/word_labels_corrected.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
# Verify core conclusions are directly recoverable from the saved data.
s=json.loads(Path("results/main_summary.json").read_text())
assert len(rows)==120 and s["all"]["methods"]["greedy"]["errors"]==168
assert s["all"]["methods"]["oracle_pool"]["errors"]==144
assert sum(sum(w["error"] for w in r["words"]) for r in rows)==101
old={r["id"]:r for r in map(json.loads,Path("results/main.jsonl").read_text().splitlines())}
for r in map(json.loads,Path("results/final_smoke.jsonl").read_text().splitlines()):
    assert {k:v["errors"] for k,v in r["methods"].items()}=={k:v["errors"] for k,v in old[r["id"]]["methods"].items()}
print("Saved corrected word labels; summary totals and final GPU smoke agree.")
