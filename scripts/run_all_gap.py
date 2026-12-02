"""Gap sweep on a fixed greedy primary, with an explicit optional width cap.

Decode the maximum tested gap once. With independent sites and no nested
branches, smaller-gap pools are exact subsets, independent of sibling paths.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import torch
import whisper

from local_whisper.decoder import Engine
from local_whisper.metrics import errors
from local_whisper.multi_branch import MultiBranchPolicy, decode_multi_alternatives, gap_value

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gaps", nargs="+", type=float, default=[.01,.02,.05,.10,.125,.135])
    p.add_argument("--profile-only-gaps", nargs="*", type=float, default=[.15,.20,.30])
    p.add_argument("--output", default="results/all_gap.jsonl")
    p.add_argument("--limit", type=int)
    p.add_argument("--manifest", default="data/manifest.jsonl")
    p.add_argument("--max-branches-per-site", type=int, default=0,
                   help="Side cap; 0 preserves the historical exhaustive protocol")
    p.add_argument("--max-branches-per-clip", type=int, default=10000)
    args = p.parse_args()
    dest = ROOT / args.output
    if dest.exists():
        raise FileExistsError(dest)
    gaps = sorted(set(args.gaps))
    policy = MultiBranchPolicy(gap_threshold=max(gaps),max_total_branches=args.max_branches_per_clip,
        max_branches_per_site=args.max_branches_per_site or None)
    manifest = ROOT / args.manifest
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    if args.limit:
        rows = rows[:args.limit]
    torch.set_num_threads(4)
    torch.manual_seed(20261105)
    model = whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm):
            module.float()
    engine = Engine(model)
    features,_,_ = engine.encode(ROOT/rows[0]["audio"])
    engine.official(features)
    decode_multi_alternatives(engine,features,policy)
    meta = {
        "args": vars(args), "policy": dataclasses.asdict(policy),
        "decode_gaps": gaps,
        "threshold_float32": {str(g):gap_value(g) for g in gaps},
        "profile_only_gaps": args.profile_only_gaps,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "code_sha256": {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT/"local_whisper").glob("*.py"))},
        "method": "All ordinary text candidates with finite filtered log probability and p(top1)-p(token)<gap. Explicit per-site side cap in policy (None means exhaustive), no fork-site limit, no nested branching. Greedy independently completed sides, maximum 12 tokens each.",
        "timing": "Maximum-gap run measured once, CUDA synchronized; includes primary profiling, cached side execution and rendering, excludes I/O, mel, model loading and reference evaluation. Not a per-gap latency benchmark.",
        "primary": "Every clip checked token-for-token against official greedy.",
    }
    dest.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2))
    with dest.open("x") as sink:
        for n,row in enumerate(rows):
            features,encoder_s,_ = engine.encode(ROOT/row["audio"])
            official = engine.official(features)
            result = decode_multi_alternatives(engine,features,policy,
                                               profile_gaps=(*gaps,*args.profile_only_gaps))
            if result["tokens"] != official["tokens"]:
                raise AssertionError(f"Primary mismatch: {row['id']}")
            baseline = {**errors(row["reference"],official["text"]),"text":official["text"]}
            for alt in result["alternatives"]:
                ids = result["tokens"][:alt["start"]] + alt["tokens"] + result["tokens"][alt["end"]:]
                alt["single_edit_errors"] = errors(row["reference"],engine.tokenizer.decode(ids))["errors"]
            record = {**row,"baseline":baseline,"encoder_seconds":encoder_s,
                      "official_seconds":official["seconds"],"primary_verified":True,"result":result}
            sink.write(json.dumps(record,allow_nan=False)+"\n")
            sink.flush()
            width = max((s["counts"][str(max(gaps))] for s in result["sites"]),default=0)
            print(f"{n+1}/{len(rows)} {row['id']} sites={result['fork_sites']} "
                  f"branches={result['branches']} max_width={width} "
                  f"alternatives={len(result['alternatives'])}",flush=True)
    print("saved",dest,flush=True)


if __name__ == "__main__":
    main()