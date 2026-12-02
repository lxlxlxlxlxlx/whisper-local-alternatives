"""Check all-gap completeness/provenance and independently rerun smaller gaps."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import whisper

from local_whisper.decoder import Engine
from local_whisper.multi_branch import MultiBranchPolicy, decode_multi_alternatives, gap_value

ROOT=Path(__file__).resolve().parents[1]


def candidate_key(alt):
    return alt["start"],alt["end"],tuple(alt["tokens"])


def event_key(event):
    return (event["token_offset"],event["candidate_token"],tuple(event["side_path"]),
            event["stop_reason"],json.dumps(event["rejoin"],sort_keys=True))


def main():
    source=ROOT/"results/all_gap.jsonl"
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    meta=json.loads(source.with_suffix(".meta.json").read_text())
    checked=0
    for row in rows:
        result=row["result"]
        assert row["primary_verified"]
        for gap in meta["decode_gaps"]:
            assert sum(e["gap"]<gap_value(gap) for e in result["events"])==sum(
                s["counts"][str(gap)] for s in result["sites"])
        for alt in result["alternatives"]:
            assert alt["shared_suffix_tokens"]==0 and alt["completion"]=="side_generated"
            for index in alt["source_events"]:
                event=result["events"][index]
                fork=event["token_offset"]
                rejoin=event["rejoin"]
                assert alt["end"]==fork+rejoin["primary_end"]
                assert alt["tokens"]==result["tokens"][alt["start"]:fork]+event["side_path"][:rejoin["side_end"]]
                assert event["primary_path"][rejoin["primary_end"]]==event["side_path"][rejoin["side_end"]]
            checked+=1

    selected=[r for r in rows if r["id"] in {"libri_other_4852-28319-0011","lesson_1_029"}]
    assert len(selected)==2
    torch.set_num_threads(4)
    torch.manual_seed(20261105)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm):
            module.float()
    engine=Engine(model)
    reruns=[]
    for row in selected:
        features,_,_=engine.encode(ROOT/row["audio"])
        official=engine.official(features)
        for gap in (.05,.10,.125):
            actual=decode_multi_alternatives(engine,features,MultiBranchPolicy(gap_threshold=gap,max_branches_per_site=None))
            assert actual["tokens"]==official["tokens"]==row["result"]["tokens"]
            expected_events=[e for e in row["result"]["events"] if e["gap"]<gap_value(gap)]
            expected_alts=[a for a in row["result"]["alternatives"] if a["minimum_gap"]<gap_value(gap)]
            assert {event_key(e) for e in actual["events"]}=={event_key(e) for e in expected_events}
            assert {candidate_key(a) for a in actual["alternatives"]}=={candidate_key(a) for a in expected_alts}
            result={"id":row["id"],"gap":gap,"branches":actual["branches"],
                    "alternatives":len(actual["alternatives"]),"exact_subset_match":True}
            reruns.append(result)
            print(json.dumps(result),flush=True)
    output={
        "clips":len(rows),"seed_count_matches_full_probability_profile_every_gap":True,
        "displayed_candidates_with_verified_side_provenance":checked,
        "primary_verified":True,"independent_gap_reruns":reruns,
    }
    (ROOT/"results/all_gap_verification.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()