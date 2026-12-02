"""Paired cap timing, without multi-gap profiling, on fixed AMI pilot clips."""
from __future__ import annotations
import argparse
import hashlib
import json
import statistics
from pathlib import Path
import torch
import whisper
from local_whisper.decoder import Engine
from local_whisper.metrics import normalize
from local_whisper.multi_branch import MultiBranchPolicy, decode_multi_alternatives

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default="results/ami_cap_timing.json")
    p.add_argument("--repeats",type=int,default=3)
    args=p.parse_args()
    dest=ROOT/args.output
    if dest.exists(): raise FileExistsError(dest)
    rows=[json.loads(l) for l in (ROOT/"data/ami_v2_manifest.jsonl").read_text().splitlines()]
    sample=[min([r for r in rows if r["meeting"]==m],
                key=lambda r:hashlib.sha256(("cap-timing:"+r["id"]).encode()).hexdigest())
            for m in sorted({r["meeting"] for r in rows})]
    torch.set_num_threads(4); torch.manual_seed(20261105)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm): module.float()
    engine=Engine(model)
    configs={"instrumented_gap_0":(0,2), "cap2_gap0135":(.135,2),
             "cap2_gap030":(.3,2), "cap4_gap030":(.3,4), "cap8_gap030":(.3,8)}
    def run(name,features):
        if name=="official": return engine.official(features)
        gap,cap=configs[name]
        return decode_multi_alternatives(engine,features,MultiBranchPolicy(
            gap_threshold=gap,max_branches_per_site=cap))
    methods=["official",*configs]
    features,_,_=engine.encode(ROOT/sample[0]["audio"])
    for method in methods: run(method,features)
    records=[]
    for n,row in enumerate(sample):
        features,enc,_=engine.encode(ROOT/row["audio"])
        official=engine.official(features)
        times={m:[] for m in methods}
        for rep in range(args.repeats):
            offset=(n+rep)%len(methods)
            for method in methods[offset:]+methods[:offset]:
                normalize.cache_clear()
                out=run(method,features)
                assert out["tokens"]==official["tokens"],(row["id"],method,rep)
                times[method].append(out["seconds"])
        records.append({"id":row["id"],"encoder_seconds":enc,"times":times,
                        "medians":{m:statistics.median(ts) for m,ts in times.items()}})
        print(f"timing {n+1}/{len(sample)}",flush=True)
    encoder=sum(r["encoder_seconds"] for r in records)
    totals={m:sum(r["medians"][m] for r in records) for m in methods}
    out={"records":records,"clips":len(records),"repeats":args.repeats,
         "primary_verified_every_repeat":True,"decoder_seconds":totals,"encoder_seconds":encoder,
         "total_ratio_vs_official":{m:(encoder+t)/(encoder+totals["official"]) for m,t in totals.items()},
         "method":"One deterministic hash-selected clip per meeting; rotate method order; warm all methods; CUDA synchronized; clear text normalization cache. Sum per-clip median decoder time plus shared encoder time. Excludes loading, I/O, mel, reference evaluation; no multi-gap profiling. No simultaneous GPU jobs.",
         "code_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"local_whisper").glob("*.py")}}
    dest.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="records"},indent=2),flush=True)


if __name__=="__main__":main()