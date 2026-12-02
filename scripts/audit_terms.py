"""Post-hoc evaluation-only glossary. Never passed to candidate generation."""
import json
from pathlib import Path
from local_whisper.metrics import term_counts,normalize
ROOT=Path(__file__).resolve().parents[1]
rows=[json.loads(s) for s in (ROOT/"results/main.jsonl").read_text().splitlines()]
inline={r["id"]:r for r in map(json.loads,(ROOT/"results/inline.jsonl").read_text().splitlines())}
result={}
for name in ["medical_terms","clinical_audit_terms","affix_audit_terms"]:
    terms=(ROOT/"data"/(name+".txt")).read_text().splitlines()
    result[name]={}
    for method in ["greedy","beam5","local_h3","oracle_pool","inline"]:
        sums=dict(reference_terms=0,matched_terms=0,missed_terms=0,false_terms=0)
        misses=[]
        for row in rows:
            if row["corpus"] not in ["primock","medical_lessons"]:continue
            hyp=inline[row["id"]]["inline"]["text"] if method=="inline" else row["methods"][method]["text"]
            counts=term_counts(row["reference"],hyp,terms)
            for k,v in counts.items():sums[k]+=v
            for term in terms:
                count=term_counts(row["reference"],hyp,[term])
                if count["missed_terms"]:
                    misses.append({"id":row["id"],"term":term,"count":count["missed_terms"],
                                   "reference":row["reference"],"hypothesis":hyp})
        result[name][method]={**sums,"recall":sums["matched_terms"]/sums["reference_terms"] if sums["reference_terms"] else None,
                             "misses":misses}
(ROOT/"results/medical_audit.json").write_text(json.dumps(result,indent=2))
print(json.dumps({g:{m:{k:v for k,v in s.items() if k!="misses"} for m,s in t.items()} for g,t in result.items()},indent=2))
