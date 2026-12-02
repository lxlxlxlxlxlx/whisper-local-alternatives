"""Label-free DEV calibration of candidate trigger opportunities."""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
from whisper.tokenizer import get_tokenizer
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/branch_calibration.json")
    args=p.parse_args()
    eot=get_tokenizer(True,language="en").eot
    dev=[]
    for line in (ROOT/"results/main.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["split"]!="dev":continue
        # Do not access reference, errors, oracle or any correctness labels.
        values=[]
        for token in row["token_stats"]:
            eligible=[p for t,p in zip(token["top_ids"],token["top_probs"]) if t<eot]
            if len(eligible)<2:raise ValueError("Stored top8 lacks two eligible text tokens")
            values.append((eligible[0],eligible[1]))
        dev.append({"id":row["id"],"values":values})
    flat=[pair for row in dev for pair in row["values"]]
    gaps=sorted(p1-p2 for p1,p2 in flat)
    target=sum(p1<.6 for p1,p2 in flat)
    # Strict less-than threshold; nextafter includes each observed gap.
    options=[0.0]+[math.nextafter(v,math.inf) for v in gaps]
    threshold=min(options,key=lambda t:(abs(sum(v<t for v in gaps)-target),t))
    settings={
      "probability":dict(trigger="probability",probability_threshold=.6),
      "gap_020":dict(trigger="gap",gap_threshold=.2),
      "ratio_080":dict(trigger="ratio",ratio_threshold=.8),
      "gap_rate_matched":dict(trigger="gap",gap_threshold=threshold),
      "gap_020_boundary":dict(trigger="gap",gap_threshold=.2,boundary_only=True),
    }
    output={"dev_clips":len(dev),"dev_tokens":len(flat),"target_token_opportunities":target,
      "matched_gap_threshold":threshold,"matched_token_opportunities":sum(v<threshold for v in gaps),
      "configurations":settings,"calibration":"Greedy DEV token opportunity counts only; no labels. Live fork counts need not match.",
      "dev_ids":[r["id"] for r in dev],
      "source_trace_sha256":hashlib.sha256((ROOT/"results/main.jsonl").read_bytes()).hexdigest()}
    (ROOT/args.output).write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!="dev_ids"},indent=2))
if __name__=="__main__":main()
