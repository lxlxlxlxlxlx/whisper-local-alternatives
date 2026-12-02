"""Exploratory variable-length phrase alternatives (one/two words)."""
from __future__ import annotations
import argparse,itertools,json
from pathlib import Path
import torch,whisper
from local_whisper.decoder import Engine,replace_regions
from local_whisper.metrics import errors,term_counts
ROOT=Path(__file__).resolve().parents[1]

def phrase_regions(words,threshold=.6,budget=2,window="left"):
    selected=[];covered=set()
    for i in sorted([i for i,w in enumerate(words) if w["confidence"]<threshold],key=lambda i:words[i]["confidence"]):
        start=max(0,i-1) if window=="left" else i;span=min(2,len(words)-start)
        if covered.intersection(range(start,start+span)):continue
        selected.append((start,span));covered.update(range(start,start+span))
        if len(selected)>=budget:break
    return sorted(selected)

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/phrase.jsonl");p.add_argument("--limit",type=int)
    p.add_argument("--window",choices=["left","right"],default="left")
    p.add_argument("--anchor-eot",action="store_true")
    args=p.parse_args()
    dest=ROOT/args.output
    if dest.exists():raise FileExistsError(dest)
    torch.set_num_threads(4)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for m in model.modules():
        if isinstance(m,torch.nn.LayerNorm):m.float()
    engine=Engine(model)
    rows=list(map(json.loads,(ROOT/"data/manifest.jsonl").read_text().splitlines()))
    if args.limit:rows=rows[:args.limit]
    features,_,_=engine.encode(ROOT/rows[0]["audio"]);engine.official(features)
    terms=(ROOT/"data/clinical_audit_terms.txt").read_text().splitlines()
    with dest.open("w") as f:
        for n,row in enumerate(rows):
            features,encoder,_=engine.encode(ROOT/row["audio"])
            base=engine.official(features);trace=engine.greedy(features)
            assert base["tokens"]==trace.tokens
            regions=[]
            for index,span in phrase_regions(trace.words,window=args.window):
                regions_by_length=[engine.candidates(features,trace,index,width=4,max_steps=12,span_words=span,
                                                    candidate_words=length) for length in (1,2)]
                region=regions_by_length[0]
                region["seconds"]=sum(r["seconds"] for r in regions_by_length)
                region["decoder_rows"]=sum(r["decoder_rows"] for r in regions_by_length)
                pool=[region["candidates"][0]];seen={tuple(pool[0]["tokens"])}
                for group in regions_by_length:
                    for candidate in group["candidates"][1:]:
                        key=tuple(candidate["tokens"])
                        if key not in seen:seen.add(key);pool.append(candidate)
                region["candidates"]=pool
                engine.rescore(features,trace,region,anchor_eot=args.anchor_eot)
                regions.append(region)
            hypotheses={"greedy":trace.text}
            for h in (0,1,3):
                tokens,_=replace_regions(trace.tokens,regions,h)
                hypotheses[f"phrase_h{h}"]=engine.tokenizer.decode(tokens).strip()
            best_error=errors(row["reference"],trace.text)["errors"];best_text=trace.text
            for choices in itertools.product(*(range(len(r["candidates"])) for r in regions)):
                ids=trace.tokens.copy()
                for r,c in reversed(list(zip(regions,choices))):ids[r["start"]:r["end"]]=r["candidates"][c]["tokens"]
                text=engine.tokenizer.decode(ids)
                err=errors(row["reference"],text)["errors"]
                if err<best_error:best_error=err;best_text=text
            hypotheses["phrase_oracle"]=best_text
            metrics={k:{**errors(row["reference"],v),**term_counts(row["reference"],v,terms),"text":v}
                     for k,v in hypotheses.items()}
            result={**row,"methods":metrics,"regions":regions,
                    "timing":{"encoder":encoder,"greedy":base["seconds"],"trace":trace.seconds,
                              "phrase":trace.seconds+sum(r["seconds"]+r["rescore_seconds"] for r in regions)}}
            f.write(json.dumps(result)+"\n");f.flush()
            print(f"{n+1}/{len(rows)} {row['id']} errors G/P/O={metrics['greedy']['errors']}/"
                  f"{metrics['phrase_h3']['errors']}/{metrics['phrase_oracle']['errors']}",flush=True)
    import hashlib
    dest.with_suffix(".meta.json").write_text(json.dumps({"code_sha256":hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT/"local_whisper").glob("*.py")))).hexdigest(),
      "settings":{"threshold":.6,"budget":2,"generation_width_per_length":4,"candidate_word_counts":[1,2],
                  "max_tokens_per_search":12,"rescore_horizons":[0,1,3],"window":args.window,"anchor_eot":args.anchor_eot},
      "scope":"Exploratory after main results: two-word regions ending at a low-confidence word. No references used at inference.",
      "timing":"One warm repeat, synchronized, same encoder, local bundle includes all horizons."},indent=2))
if __name__=="__main__":main()
