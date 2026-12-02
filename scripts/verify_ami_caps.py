"""Audit the fresh AMI run, speaker split, candidate provenance and cap replay."""
import json
import hashlib
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
import torch
import whisper
from local_whisper.decoder import Engine
from local_whisper.multi_branch import MultiBranchPolicy, decode_multi_alternatives
from scripts.analyze_branch_caps import event_selected, alternative_selected
from scripts.verify_all_gap import event_key, candidate_key
ROOT=Path(__file__).resolve().parents[1]


def main():
    rows=[json.loads(l) for l in (ROOT/'results/ami_capped.jsonl').read_text().splitlines()]
    with zipfile.ZipFile(ROOT/'data/cache/ami/ami_public_manual_1.6.2.zip') as z:
        meetings=ET.fromstring(z.read('corpusResources/meetings.xml'))
    identities={(m.get('observation'),s.get('nxt_agent')):s.get('global_name') for m in meetings for s in m}
    split_ids={split:sorted({identities[r['meeting'],r['speaker']] for r in rows if r['split']==split})
               for split in ('dev','eval')}
    assert not set(split_ids['dev']) & set(split_ids['eval'])
    provenance=0
    for row in rows:
        res=row['result']
        assert row['primary_verified'] and not res['truncated']
        assert res['branches']==sum(min(s['counts']['0.3'],8) for s in res['sites'])
        assert res['eligible_branches']==res['branches']+res['dropped_by_cap']
        assert hashlib.sha256((ROOT/row['audio']).read_bytes()).hexdigest()==row['audio_sha256']
        for alt in res['alternatives']:
            assert alt['shared_suffix_tokens']==0 and alt['completion']=='side_generated'
            for i in alt['source_events']:
                event=res['events'][i]; rejoin=event['rejoin']; fork=event['token_offset']
                assert alt['end']==fork+rejoin['primary_end']
                assert alt['tokens']==res['tokens'][alt['start']:fork]+event['side_path'][:rejoin['side_end']]
                assert event['primary_path'][rejoin['primary_end']]==event['side_path'][rejoin['side_end']]
            provenance+=1
    torch.set_num_threads(4)
    model=whisper.load_model('turbo',download_root=str(ROOT/'models'),device='cuda').eval().half()
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm):module.float()
    engine=Engine(model)
    checks=[]
    for row in rows:
        if row['id'] not in {'ami_TS3003c_C_565','ami_TS3003a_A_37','ami_ES2014c_C_598'}:continue
        features,_,_=engine.encode(ROOT/row['audio'])
        old=row['result']
        for gap in (.135,.3):
            for cap in (2,4):
                actual=decode_multi_alternatives(engine,features,MultiBranchPolicy(gap_threshold=gap,max_branches_per_site=cap))
                expected_events=[e for e in old['events'] if event_selected(e,gap,cap)]
                expected_alts=[a for a in old['alternatives'] if alternative_selected(a,old['events'],gap,cap)]
                assert actual['tokens']==old['tokens']
                assert {event_key(e) for e in actual['events']}=={event_key(e) for e in expected_events}
                assert {candidate_key(a) for a in actual['alternatives']}=={candidate_key(a) for a in expected_alts}
                checks.append({'id':row['id'],'gap':gap,'cap':cap,'exact_subset_match':True})
    output={'clips':len(rows),'verified_alternative_provenance':provenance,
            'speaker_ids_by_split':split_ids,'speaker_overlap':[],
            'independent_checks':checks,'primary_all_match_official_greedy':True}
    (ROOT/'results/ami_cap_verification.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()