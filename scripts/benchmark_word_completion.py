"""Paired old/new branch timing with the same weights, clips, and cache policy."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import whisper

from local_whisper.branch_alternatives import BranchPolicy, decode_alternatives
from local_whisper.decoder import Engine
from local_whisper.metrics import normalize

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="results/branch_word_completion_timing.json")
    p.add_argument("--legacy", default="results/code_snapshots/branch_alternatives_before_word_completion.py")
    args = p.parse_args()
    if args.repeats < 1:
        raise ValueError("At least one repeat is required")
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(output)
    legacy_path = ROOT / args.legacy
    spec = importlib.util.spec_from_file_location("local_whisper._legacy_word_completion", legacy_path)
    legacy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = legacy
    spec.loader.exec_module(legacy)

    rows = [json.loads(line) for line in (ROOT / "data/manifest.jsonl").read_text().splitlines()]
    sample = []
    for corpus in sorted({r["corpus"] for r in rows}):
        sample += sorted(
            [r for r in rows if r["corpus"] == corpus],
            key=lambda r: hashlib.sha256(("branch-timing:" + r["id"]).encode()).hexdigest(),
        )[:4]

    torch.set_num_threads(4)
    torch.manual_seed(20261105)
    model = whisper.load_model("turbo", download_root=str(ROOT / "models"), device="cuda").eval().half()
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.float()
    engine = Engine(model)
    functions = {
        "official": lambda features: engine.official(features),
        "no_branch": lambda features: decode_alternatives(engine, features, BranchPolicy(budget=0)),
        "legacy_gap_020": lambda features: legacy.decode_alternatives(engine, features, legacy.BranchPolicy()),
        "complete_gap_020": lambda features: decode_alternatives(engine, features, BranchPolicy()),
    }
    features, _, _ = engine.encode(ROOT / sample[0]["audio"])
    for run in functions.values():
        run(features)

    records = []
    for n, row in enumerate(sample):
        features, enc, _ = engine.encode(ROOT / row["audio"])
        official = engine.official(features)
        times = {name: [] for name in functions}
        counts = {}
        names = list(functions)
        for rep in range(args.repeats):
            offset = (n + rep) % len(names)
            for name in names[offset:] + names[:offset]:
                normalize.cache_clear()
                result = functions[name](features)
                if result["tokens"] != official["tokens"]:
                    raise AssertionError(f"Primary mismatch: {row['id']} {name} {rep}")
                times[name].append(result["seconds"])
                if name != "official":
                    counts[name] = {
                        "forks": len(result["events"]), "alternatives": len(result["alternatives"]),
                        "decoder_rows": result["decoder_rows"],
                    }
        record = {
            "id": row["id"], "group": row["group"], "corpus": row["corpus"],
            "encoder_seconds": enc, "times": times, "counts": counts,
            "medians": {name: statistics.median(values) for name, values in times.items()},
        }
        records.append(record)
        print(f"{n + 1}/{len(sample)} " + json.dumps(record["medians"]), flush=True)

    totals = {name: sum(r["medians"][name] for r in records) for name in functions}
    encoder = sum(r["encoder_seconds"] for r in records)
    result = {
        "clips": len(records), "repeats": args.repeats,
        "timing": "Same 16 deterministic clips as branch_fresh_timing; rotate methods; CUDA synchronization; clear normalization cache before every decode; sum clip median decoder times plus shared encoder time. Excludes I/O, mel, loading, and reference scoring.",
        "primary_verified_every_repeat": True,
        "torch": torch.__version__,
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip(),
        "code_sha256": hashlib.sha256((ROOT / "local_whisper/branch_alternatives.py").read_bytes()).hexdigest(),
        "legacy_code_sha256": hashlib.sha256(legacy_path.read_bytes()).hexdigest(),
        "seconds": totals, "encoder_seconds": encoder,
        "total_ratios_vs_official": {
            name: (encoder + value) / (encoder + totals["official"]) for name, value in totals.items()
        },
        "total_ratios_vs_no_branch": {
            name: (encoder + value) / (encoder + totals["no_branch"]) for name, value in totals.items()
        },
        "complete_vs_legacy_total": (encoder + totals["complete_gap_020"]) / (encoder + totals["legacy_gap_020"]),
        "complete_vs_legacy_decoder": totals["complete_gap_020"] / totals["legacy_gap_020"],
        "records": records,
    }
    with output.open("x") as sink:
        json.dump(result, sink, indent=2)
        sink.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()