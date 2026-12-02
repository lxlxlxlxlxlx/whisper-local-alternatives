"""Reference-free CLI for <=30-second audio and local word alternatives."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch,whisper
from local_whisper.decoder import Engine,select_regions,replace_regions
from local_whisper.inline import inline_decode
from local_whisper.branch_alternatives import BranchPolicy,decode_alternatives
from local_whisper.multi_branch import MultiBranchPolicy,decode_multi_alternatives

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio",type=Path)
    p.add_argument("--mode",choices=["alternatives","inline","greedy","branch","branch-all"],default="alternatives")
    p.add_argument("--output",type=Path)
    p.add_argument("--threshold",type=float,default=.6)
    p.add_argument("--budget",type=int,default=3)
    p.add_argument("--branch-trigger",choices=["gap","ratio","probability"],default="gap")
    p.add_argument("--gap-threshold",type=float,default=None,help="Defaults to 0.10 for branch-all, 0.20 for branch")
    p.add_argument("--max-branches-per-site",type=int,default=2,help="Maximum side branches per main token position, excluding the main path; 0 explicitly disables the cap")
    p.add_argument("--all-branch-limit",type=int,default=10000,help="Abort branch-all if a clip requires more branches; 0 disables the guard. Applied after the per-site cap; never silently truncates the clip.")
    p.add_argument("--ratio-threshold",type=float,default=.8)
    p.add_argument("--branch-max-tokens",type=int,default=12)
    p.add_argument("--match-tokens",type=int,default=1)
    p.add_argument("--boundary-rejoin",action="store_true",help="Require the initial anchor to start at a boundary; independent word completion is always required")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    if args.gap_threshold is None:args.gap_threshold=.1 if args.mode=="branch-all" else .2
    if not 0<=args.threshold<=1 or args.budget<0:p.error("threshold must be [0,1] and budget nonnegative")
    policy=None;multi_policy=None
    if args.mode=="branch":
        try:
            policy=BranchPolicy(trigger=args.branch_trigger,probability_threshold=args.threshold,
                gap_threshold=args.gap_threshold,ratio_threshold=args.ratio_threshold,
                budget=args.budget,max_branch_tokens=args.branch_max_tokens,
                match_tokens=args.match_tokens,boundary_only=args.boundary_rejoin)
        except ValueError as error:p.error(str(error))
    if args.mode=="branch-all":
        if args.branch_trigger!="gap":p.error("branch-all uses the absolute probability gap")
        try:
            multi_policy=MultiBranchPolicy(gap_threshold=args.gap_threshold,
                max_branch_tokens=args.branch_max_tokens,match_tokens=args.match_tokens,
                max_shift=4,boundary_only=args.boundary_rejoin,
                max_total_branches=None if args.all_branch_limit==0 else args.all_branch_limit,
                max_branches_per_site=None if args.max_branches_per_site==0 else args.max_branches_per_site)
        except ValueError as error:p.error(str(error))
    torch.set_num_threads(4)
    root=Path(__file__).resolve().parents[1]
    model=whisper.load_model("turbo",device=args.device,download_root=str(root/"models")).eval()
    if model.device.type=="cuda":
        model.half()
        for module in model.modules():
            if isinstance(module,torch.nn.LayerNorm):module.float()
    engine=Engine(model)
    features,encode_s,duration=engine.encode(args.audio)
    result={"model":"large-v3-turbo","mode":args.mode,"audio":str(args.audio.resolve()),
            "duration":duration,"encoder_seconds":encode_s}
    if args.mode=="greedy":result.update(engine.official(features))
    elif args.mode=="branch":result.update(decode_alternatives(engine,features,policy))
    elif args.mode=="branch-all":result.update(decode_multi_alternatives(engine,features,multi_policy))
    elif args.mode=="inline":result.update(inline_decode(engine,features,threshold=args.threshold,budget=args.budget))
    else:
        trace=engine.greedy(features)
        regions=[]
        for wi in select_regions(trace.words,args.threshold,args.budget):
            region=engine.candidates(features,trace,wi)
            engine.rescore(features,trace,region)
            regions.append(region)
        selected,decisions=replace_regions(trace.tokens,regions,3)
        result.update(text=trace.text,rescored_text=engine.tokenizer.decode(selected).strip(),
                      words=trace.words,regions=regions,decisions=decisions,
                      decoder_seconds=trace.seconds+sum(r["seconds"]+r["rescore_seconds"] for r in regions),
                      truncated=trace.truncated)
    payload=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x") as f:f.write(payload)
    else:print(payload,end="")
if __name__=="__main__":main()
