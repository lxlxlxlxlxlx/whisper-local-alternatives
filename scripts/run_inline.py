from __future__ import annotations
import argparse,hashlib,json,statistics
from pathlib import Path
import torch,whisper
from local_whisper.decoder import Engine
from local_whisper.inline import inline_decode
from local_whisper.metrics import errors,term_counts
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",default="data/manifest.jsonl")
    p.add_argument("--output",default="results/inline.jsonl")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--limit",type=int)
    p.add_argument("--threshold",type=float,default=.6)
    p.add_argument("--lookahead",type=int,default=4)
    p.add_argument("--budget",type=int,default=3)
    args=p.parse_args()
    dest=ROOT/args.output
    if dest.exists():raise FileExistsError(dest)
    torch.set_num_threads(4);torch.manual_seed(20261105)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm):module.float()
    engine=Engine(model)
    manifest=[json.loads(s) for s in (ROOT/args.manifest).read_text().splitlines()]
    if args.limit:manifest=manifest[:args.limit]
    features,_,_=engine.encode(ROOT/manifest[0]["audio"])
    engine.official(features);inline_decode(engine,features)
    # Budget zero must be exactly greedy, including cache advancement.
    no_search=inline_decode(engine,features,budget=0)
    assert no_search["tokens"]==engine.official(features)["tokens"]
    terms=(ROOT/"data/medical_terms.txt").read_text().splitlines()
    dest.with_suffix(".meta.json").write_text(json.dumps({"args":vars(args),
        "code_sha256":hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT/"local_whisper").glob("*.py")))).hexdigest(),
        "algorithm":"top3 token forks, four greedy successor tokens, summed log probability, retain winning cache; max3 forks",
        "timing":"warm GPU, synchronized, alternating order, 3 paired repeats, shared encoder; excludes audio/mel"},indent=2))
    with dest.open("w") as f:
        for n,row in enumerate(manifest):
            features,encoder_s,_=engine.encode(ROOT/row["audio"])
            gs=[];ls=[];out=None
            for rep in range(args.repeats):
                if (n+rep)%2:
                    out=inline_decode(engine,features,args.threshold,3,args.lookahead,args.budget)
                    base=engine.official(features)
                else:
                    base=engine.official(features)
                    out=inline_decode(engine,features,args.threshold,3,args.lookahead,args.budget)
                gs.append(base["seconds"]);ls.append(out["seconds"])
            result={**row,"greedy":{**errors(row["reference"],base["text"]),"text":base["text"]},
                    "inline":{**errors(row["reference"],out["text"]),**term_counts(row["reference"],out["text"],terms),
                              **out},"timing":{"encoder":encoder_s,"greedy":statistics.median(gs),
                                               "inline":statistics.median(ls),"greedy_repeats":gs,"inline_repeats":ls}}
            f.write(json.dumps(result)+"\n");f.flush()
            print(f"{n+1}/{len(manifest)} {row['id']} errors G/I={result['greedy']['errors']}/{result['inline']['errors']} "
                  f"sec G/I={statistics.median(gs):.3f}/{statistics.median(ls):.3f}",flush=True)
if __name__=="__main__":main()
