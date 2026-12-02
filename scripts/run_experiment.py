"""Run matched greedy/beam/local experiments and save every decision as JSONL."""
from __future__ import annotations
import argparse, datetime, hashlib, itertools, json, platform, statistics, subprocess, time
from pathlib import Path
import numpy as np
import torch
import whisper
from local_whisper.decoder import Engine,Timer,select_regions,replace_regions
from local_whisper.metrics import errors,word_error_labels,recoveries,convergence,term_counts

ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",default="data/manifest.jsonl")
    ap.add_argument("--output",default="results/main.jsonl")
    ap.add_argument("--limit",type=int)
    ap.add_argument("--split",choices=["dev","eval"])
    ap.add_argument("--threshold",type=float,default=.6)
    ap.add_argument("--budget",type=int,default=3)
    ap.add_argument("--width",type=int,default=4)
    ap.add_argument("--max-steps",type=int,default=12)
    ap.add_argument("--repeats",type=int,default=2)
    ap.add_argument("--no-continuations",action="store_true")
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261105);np.random.seed(20261105)
    rows=[json.loads(s) for s in (ROOT/args.manifest).read_text().splitlines()]
    if args.split:rows=[r for r in rows if r["split"]==args.split]
    if args.limit:rows=rows[:args.limit]
    output=ROOT/args.output;output.parent.mkdir(exist_ok=True,parents=True)
    code_hash=hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT/"local_whisper").glob("*.py")))).hexdigest()
    meta_path=output.with_suffix(".meta.json")
    done=set()
    if args.resume and output.exists():
        old_meta=json.loads(meta_path.read_text())
        if old_meta["code_sha256"]!=code_hash:raise ValueError("Code changed; use a new output file")
        done={json.loads(s)["id"] for s in output.read_text().splitlines()}
    elif output.exists():raise FileExistsError(f"{output} already exists; choose a new output or --resume")
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm): module.float()
    engine=Engine(model)
    meta={"date_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"args":vars(args),
          "code_sha256":code_hash,"manifest_sha256":hashlib.sha256((ROOT/args.manifest).read_bytes()).hexdigest(),
          "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"cuda":torch.version.cuda,
          "python":platform.python_version(),"model_dimensions":model.dims.__dict__,
          "gpu_start":subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                                                "--format=csv,noheader"],text=True).strip(),
          "normalization":"Whisper EnglishTextNormalizer; WER corpus-micro; no timestamps or fallback",
          "timing":"CUDA synchronized, resident model; audio decode/mel excluded, encoder separate; shared encoder",
          "local_timing":"trace + complete-word generation + all 0/1/3 lookahead scores; diagnostic free continuations excluded"}
    meta_path.write_text(json.dumps(meta,indent=2))
    warm,_t,_d=engine.encode(ROOT/rows[0]["audio"])
    engine.official(warm);engine.official(warm);engine.official(warm,beam=5)
    terms=(ROOT/"data/medical_terms.txt").read_text().splitlines()
    with output.open("a") as sink:
        for number,row in enumerate(rows):
            if row["id"] in done:continue
            start=time.perf_counter()
            features,encoder_s,duration=engine.encode(ROOT/row["audio"])
            timings=[];baseline=None
            # Reverse baseline/beam execution order on alternating clips.
            if number%2:beam=engine.official(features,beam=5)
            for _ in range(args.repeats):
                baseline=engine.official(features);timings.append(baseline["seconds"])
            if not number%2:beam=engine.official(features,beam=5)
            trace=engine.greedy(features)
            if baseline["tokens"]!=trace.tokens:
                raise AssertionError(f"Greedy mismatch in {row['id']}: {baseline['text']} vs {trace.text}")
            regions=[]
            for wi in select_regions(trace.words,args.threshold,args.budget):
                region=engine.candidates(features,trace,wi,args.width,args.max_steps)
                engine.rescore(features,trace,region)
                regions.append(region)
            # Inference is complete before any reference-based ranking below.
            methods={"greedy":trace.text,"beam5":beam["text"]}
            decisions={}
            for horizon in (0,1,3):
                tokens,selection=replace_regions(trace.tokens,regions,horizon)
                methods[f"local_h{horizon}"]=engine.tokenizer.decode(tokens).strip()
                decisions[f"local_h{horizon}"]=selection
            tokens,selection=replace_regions(trace.tokens,regions,3,margin=1.0)
            methods["local_h3_margin1"]=engine.tokenizer.decode(tokens).strip()
            decisions["local_h3_margin1"]=selection
            diagnostic_s=0.0
            if not args.no_continuations:
                with Timer(engine.device) as diagnostic:
                    for region in regions:
                        suffix=engine.tokenizer.decode(trace.tokens[region["end"]:])
                        for candidate in region["candidates"][1:]:
                            continuation=engine.continuation(features,trace,region,candidate)
                            candidate["continuation"]=continuation
                            candidate["textual_convergence"]=convergence(suffix,continuation["text"])
                diagnostic_s=diagnostic.seconds
            labels,deletion_count=word_error_labels(row["reference"],trace.words,trace.text)
            for w,label in zip(trace.words,labels):w["error"]=label
            # Oracle is an attainable combination upper bound, NEVER a method.
            best_errors=errors(row["reference"],trace.text)["errors"];best_text=trace.text;best_combo=[]
            for combo in itertools.product(*(range(len(r["candidates"])) for r in regions)):
                ids=list(trace.tokens)
                for r,c in reversed(list(zip(regions,combo))):
                    ids[r["start"]:r["end"]]=r["candidates"][c]["tokens"]
                text=engine.tokenizer.decode(ids).strip()
                err=errors(row["reference"],text)["errors"]
                if err<best_errors:best_errors=err;best_text=text;best_combo=combo
            methods["oracle_pool"]=best_text
            for region in regions:
                for c in region["candidates"]:
                    ids=trace.tokens[:region["start"]]+c["tokens"]+trace.tokens[region["end"]:]
                    c["single_edit_errors"]=errors(row["reference"],engine.tokenizer.decode(ids))["errors"]
            stats={name:{**errors(row["reference"],text),
                         **term_counts(row["reference"],text,terms),"text":text}
                   for name,text in methods.items()}
            local_extra=sum(r["seconds"]+r["rescore_seconds"] for r in regions)
            record={**row,"methods":stats,"words":trace.words,"token_stats":trace.stats,
                    "regions":regions,"decisions":decisions,"oracle_combination":best_combo,
                    "recovery":recoveries([w["confidence"] for w in trace.words]),
                    "confidence_unassigned_deletions":deletion_count,"truncated":trace.truncated,
                    "timing":{"encoder":encoder_s,"greedy":statistics.median(timings),
                        "greedy_repeats":timings,"beam5":beam["seconds"],"trace":trace.seconds,
                        "local_bundle":trace.seconds+local_extra,"local_extra":local_extra,
                        "diagnostics":diagnostic_s,"wall_case":time.perf_counter()-start},
                    "peak_cuda_mb":torch.cuda.max_memory_allocated()/2**20}
            sink.write(json.dumps(record,allow_nan=False)+"\n");sink.flush()
            print(f"{number+1}/{len(rows)} {row['id']} words={stats['greedy']['reference_words']} "
                  f"errors G/B/L/O={stats['greedy']['errors']}/{stats['beam5']['errors']}/"
                  f"{stats['local_h3']['errors']}/{best_errors} regions={len(regions)} "
                  f"sec G/B/L={record['timing']['greedy']:.2f}/{record['timing']['beam5']:.2f}/"
                  f"{record['timing']['local_bundle']:.2f}",flush=True)
            del trace,features
    print("saved",output,flush=True)

if __name__=="__main__":main()
