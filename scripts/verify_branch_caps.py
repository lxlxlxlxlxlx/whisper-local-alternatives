"""Independently rerun caps and verify replay matches actual generation."""
import json
from pathlib import Path
import torch
import whisper
from local_whisper.decoder import Engine
from local_whisper.multi_branch import MultiBranchPolicy, decode_multi_alternatives
from scripts.analyze_branch_caps import event_selected, alternative_selected
from scripts.verify_all_gap import event_key, candidate_key

ROOT=Path(__file__).resolve().parents[1]

def main():
    rows=[json.loads(l) for l in (ROOT/"results/all_gap.jsonl").read_text().splitlines()]
    selected=[r for r in rows if r["id"] in {"libri_other_4852-28319-0011","lesson_1_029"}]
    torch.set_num_threads(4)
    model=whisper.load_model("turbo",download_root=str(ROOT/"models"),device="cuda").eval().half()
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm):module.float()
    engine=Engine(model)
    verified=[]
    for row in selected:
        features,_,_=engine.encode(ROOT/row["audio"])
        old=row["result"]
        for cap in (1,2,4,8):
            actual=decode_multi_alternatives(engine,features,MultiBranchPolicy(gap_threshold=.135,max_branches_per_site=cap))
            expected_events=[e for e in old["events"] if event_selected(e,.135,cap)]
            expected_alts=[a for a in old["alternatives"] if alternative_selected(a,old["events"],.135,cap)]
            assert actual["tokens"]==old["tokens"]==engine.official(features)["tokens"]
            assert {event_key(e) for e in actual["events"]}=={event_key(e) for e in expected_events}
            assert {candidate_key(a) for a in actual["alternatives"]}=={candidate_key(a) for a in expected_alts}
            verified.append({"id":row["id"],"cap":cap,"branches":actual["branches"],"matched":True})
    (ROOT/"results/branch_cap_verification.json").write_text(json.dumps(verified,indent=2)+"\n")
    print(json.dumps(verified,indent=2))

if __name__=="__main__":main()