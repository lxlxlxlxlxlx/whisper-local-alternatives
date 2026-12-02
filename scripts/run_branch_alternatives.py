"""Evaluate gap-triggered alternatives while requiring the primary to stay greedy."""
from __future__ import annotations
import argparse,dataclasses,hashlib,itertools,json,statistics,subprocess
from pathlib import Path
import torch,whisper
from local_whisper.branch_alternatives import BranchPolicy,decode_alternatives
from local_whisper.decoder import Engine
from local_whisper.metrics import errors,term_counts

ROOT=Path(__file__).resolve().parents[1]

def oracle_candidates(engine,tokens,candidates,reference):
    """Evaluation only. Enumerate nonoverlapping edits, including no edits."""
    best=errors(reference,engine.tokenizer.decode(tokens))["errors"]
    best_text=engine.tokenizer.decode(tokens).strip()
    best_selection=[]
    for mask in itertools.product((False,True),repeat=len(candidates)):
        indices=[i for i,x in enumerate(mask) if x]
        selected=sorted((candidates[i] for i in indices),key=lambda c:c["start"])
        if any(a["end"]>b["start"] for a,b in zip(selected,selected[1:])):
            continue
        revised=list(tokens)
        for candidate in reversed(selected):
            revised[candidate["start"]:candidate["end"]]=candidate["tokens"]
        text=engine.tokenizer.decode(revised).strip()
        value=errors(reference,text)["errors"]
        if value<best:best=value;best_text=text;best_selection=indices
    return best_text,best_selection

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",default="data/manifest.jsonl")
    p.add_argument("--output",default="results/branch_alternatives.jsonl")
    p.add_argument("--calibration",default="results/branch_calibration.json")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    dest=ROOT/args.output;dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():raise FileExistsError(dest)
    if args.repeats<1:raise ValueError("At least one repeat required")
    calibration=json.loads((ROOT/args.calibration).read_text())
    policies={"no_branch":BranchPolicy(budget=0)}
    policies.update({name:BranchPolicy(**config) for name,config in calibration["configurations"].items()})
    rows=list(map(json.loads,(ROOT/args.manifest).read_text().splitlines()))
    if args.limit:rows=rows[:args.limit]
    torch.set_num_threads(4);torch.manual_seed(20261105)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for m in model.modules():
        if isinstance(m,torch.nn.LayerNorm):m.float()
    engine=Engine(model)
    features,_,_=engine.encode(ROOT/rows[0]["audio"])
    engine.official(features)
    for policy in policies.values():decode_alternatives(engine,features,policy)
    def gpu_state():
        return subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                                        "--format=csv,noheader"],text=True).strip()
    meta={"args":vars(args),"policies":{n:dataclasses.asdict(p) for n,p in policies.items()},
      "code_sha256":hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT/"local_whisper").glob("*.py")))).hexdigest(),
      "manifest_sha256":hashlib.sha256((ROOT/args.manifest).read_bytes()).hexdigest(),
      "gpu_start":gpu_state(),"torch":torch.__version__,"model":"official large-v3-turbo",
      "timing":"CUDA synchronized, resident weights, per-clip encoder shared, rotate policy order, median repeats; includes word-alternative construction, excludes I/O/mel and reference evaluation.",
      "calibration":calibration,
      "primary":"Every repeated policy output asserted token-identical to official greedy; no candidate selects the primary."}
    dest.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2))
    terms=(ROOT/"data/clinical_audit_terms.txt").read_text().splitlines()
    with dest.open("w") as sink:
        for n,row in enumerate(rows):
            features,encoder_s,_=engine.encode(ROOT/row["audio"])
            official=engine.official(features)
            times={name:[] for name in policies};results={}
            names=list(policies)
            for rep in range(args.repeats):
                offset=(n+rep)%len(names)
                for name in names[offset:]+names[:offset]:
                    result=decode_alternatives(engine,features,policies[name])
                    if result["tokens"]!=official["tokens"]:
                        raise AssertionError(f"Primary mismatch: {row['id']} {name}: {result['text']} != {official['text']}")
                    times[name].append(result["seconds"])
                    if name in results:
                        if [c["tokens"] for c in result["alternatives"]]!=[c["tokens"] for c in results[name]["alternatives"]]:
                            raise AssertionError(f"Non-deterministic alternatives: {row['id']} {name}")
                    results[name]=result
            base={**errors(row["reference"],official["text"]),
                  **term_counts(row["reference"],official["text"],terms),"text":official["text"]}
            for name,result in results.items():
                result["seconds"]=statistics.median(times[name])
                result["timing_repeats"]=times[name]
                oracle,selected=oracle_candidates(engine,result["tokens"],result["alternatives"],row["reference"])
                result["oracle"]={**errors(row["reference"],oracle),**term_counts(row["reference"],oracle,terms),
                                  "text":oracle,"selection":selected}
                for candidate in result["alternatives"]:
                    ids=(result["tokens"][:candidate["start"]]+candidate["tokens"]+
                         result["tokens"][candidate["end"]:])
                    candidate["single_edit_errors"]=errors(row["reference"],engine.tokenizer.decode(ids))["errors"]
            record={**row,"baseline":base,"encoder_seconds":encoder_s,"official_seconds":official["seconds"],
                    "methods":results,"primary_verified_every_repeat":True}
            sink.write(json.dumps(record,allow_nan=False)+"\n");sink.flush()
            print(f"{n+1}/{len(rows)} {row['id']} errors={base['errors']} " +
                  " ".join(f"{k}:forks={len(v['events'])},alts={len(v['alternatives'])},oracle={v['oracle']['errors']}"
                           for k,v in results.items() if k!="no_branch"),flush=True)
            del features
    meta["gpu_end"]=gpu_state()
    dest.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2))
    print("saved",dest,flush=True)
if __name__=="__main__":main()
