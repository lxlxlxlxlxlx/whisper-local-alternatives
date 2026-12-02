"""Fresh-normalization timing sensitivity on deterministic source clips."""
from __future__ import annotations
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np,torch,whisper
from local_whisper.branch_alternatives import BranchPolicy,decode_alternatives
from local_whisper.decoder import Engine
from local_whisper.metrics import normalize
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output",default="results/branch_fresh_timing.json");args=p.parse_args()
    dest=ROOT/args.output
    if dest.exists():raise FileExistsError(dest)
    rows=list(map(json.loads,(ROOT/"data/manifest.jsonl").read_text().splitlines()))
    sample=[]
    for corpus in sorted({r["corpus"] for r in rows}):
        sample+=sorted([r for r in rows if r["corpus"]==corpus],
                       key=lambda r:hashlib.sha256(("branch-timing:"+r["id"]).encode()).hexdigest())[:4]
    torch.set_num_threads(4)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for m in model.modules():
        if isinstance(m,torch.nn.LayerNorm):m.float()
    engine=Engine(model)
    calibration=json.loads((ROOT/"results/branch_calibration.json").read_text())
    configs={"official":None,"no_branch":BranchPolicy(budget=0),"gap_020":BranchPolicy(),
             "gap_rate_matched":BranchPolicy(**calibration["configurations"]["gap_rate_matched"])}
    features,_,_=engine.encode(ROOT/sample[0]["audio"])
    for cfg in configs.values():
        engine.official(features) if cfg is None else decode_alternatives(engine,features,cfg)
    records=[]
    for n,row in enumerate(sample):
        features,enc,_=engine.encode(ROOT/row["audio"]);official=engine.official(features)
        times={k:[] for k in configs};names=list(configs)
        for rep in range(args.repeats):
            offset=(n+rep)%len(names)
            for name in names[offset:]+names[:offset]:
                normalize.cache_clear()
                result=engine.official(features) if configs[name] is None else decode_alternatives(engine,features,configs[name])
                assert result["tokens"]==official["tokens"]
                times[name].append(result["seconds"])
        records.append({"id":row["id"],"group":row["group"],"corpus":row["corpus"],
                        "encoder_seconds":enc,"times":times,
                        "medians":{k:statistics.median(v) for k,v in times.items()}})
        print(n+1,len(sample),records[-1]["medians"],flush=True)
    sums={k:sum(r["medians"][k] for r in records) for k in configs}
    enc=sum(r["encoder_seconds"] for r in records)
    result={"clips":len(records),"repeats":args.repeats,"normalization_cache":"cleared before every timed decode",
            "seconds":sums,"encoder_seconds":enc,
            "decoder_ratios":{k:v/sums["no_branch"] for k,v in sums.items()},
            "total_ratios":{k:(enc+v)/(enc+sums["no_branch"]) for k,v in sums.items()},
            "official_decoder_ratios":{k:v/sums["official"] for k,v in sums.items()},
            "official_total_ratios":{k:(enc+v)/(enc+sums["official"]) for k,v in sums.items()},
            "records":records}
    dest.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="records"},indent=2))
if __name__=="__main__":main()
