import json,collections
from pathlib import Path
rows=list(map(json.loads,Path("results/branch_alternatives_v2.jsonl").read_text().splitlines()))
for method in ["probability","gap_020","ratio_080","gap_rate_matched","gap_020_boundary"]:
    c=collections.Counter()
    for row in rows:
        for alt in row["methods"][method]["alternatives"]:
            delta=alt["single_edit_errors"]-row["baseline"]["errors"]
            c["improve" if delta<0 else "worsen" if delta>0 else "same"]+=1
    print(method,dict(c))
for row in rows:
    for alt in row["methods"]["gap_020"]["alternatives"]:
        print(json.dumps({"id":row["id"],"split":row["split"],"original":alt["original"],"candidate":alt["text"],
          "reference":row["reference"],"primary":row["baseline"]["text"],
          "delta":alt["single_edit_errors"]-row["baseline"]["errors"],
          "start":alt["start"],"end":alt["end"]},ensure_ascii=False))
