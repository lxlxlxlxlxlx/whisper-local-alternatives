"""Matched backend timing: official greedy vs custom greedy vs inline branching."""
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np,torch,whisper
from local_whisper.decoder import Engine
from local_whisper.inline import inline_decode
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--repeats",type=int,default=7);args=p.parse_args()
    rows=list(map(json.loads,(ROOT/"data/manifest.jsonl").read_text().splitlines()))
    sample=[]
    for corpus in sorted({r["corpus"] for r in rows}):
        sample+=sorted([r for r in rows if r["corpus"]==corpus],key=lambda r:hashlib.sha256(("bench:"+r["id"]).encode()).hexdigest())[:6]
    torch.set_num_threads(4)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for m in model.modules():
        if isinstance(m,torch.nn.LayerNorm):m.float()
    engine=Engine(model)
    f,_,_=engine.encode(ROOT/sample[0]["audio"])
    engine.official(f);inline_decode(engine,f);inline_decode(engine,f,budget=0)
    results=[]
    for n,row in enumerate(sample):
        features,enc,_=engine.encode(ROOT/row["audio"])
        times={"official":[],"custom_greedy":[],"inline":[]}
        for rep in range(args.repeats):
            order=["official","custom_greedy","inline"]
            order=order[(n+rep)%3:]+order[:(n+rep)%3]
            out={}
            for method in order:
                if method=="official":out[method]=engine.official(features)
                else:out[method]=inline_decode(engine,features,budget=0 if method=="custom_greedy" else 3)
                times[method].append(out[method]["seconds"])
            assert out["official"]["tokens"]==out["custom_greedy"]["tokens"]
        results.append({"id":row["id"],"corpus":row["corpus"],"group":row["group"],"encoder":enc,
                        "timings":times,"medians":{k:statistics.median(v) for k,v in times.items()}})
        print(n+1,len(sample),results[-1]["medians"],flush=True)
    sums={k:sum(r["medians"][k] for r in results) for k in times}
    rng=np.random.default_rng(20261105)
    intervals={}
    for denominator in ["official","custom_greedy"]:
        a=np.array([[r["medians"]["inline"],r["medians"][denominator]] for r in results])
        totals=a[rng.integers(len(a),size=(2000,len(a)))].sum(axis=1)
        intervals[denominator]=np.percentile(totals[:,0]/totals[:,1],[2.5,97.5]).tolist()
    output={"clips":len(sample),"repeats":args.repeats,"seconds":sums,
        "inline_over_official":sums["inline"]/sums["official"],
        "inline_over_custom_greedy":sums["inline"]/sums["custom_greedy"],
        "paired_clip_bootstrap_ci95":intervals,"rows":results}
    (ROOT/"results/matched_timing.json").write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!="rows"},indent=2))
if __name__=="__main__":main()
