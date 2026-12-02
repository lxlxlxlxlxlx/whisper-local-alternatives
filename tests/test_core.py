import numpy as np
import pytest
import torch
from whisper.tokenizer import get_tokenizer
from whisper.model import Whisper,ModelDimensions
from local_whisper.decoder import CacheSession,word_spans,select_regions,replace_regions
from local_whisper.metrics import recoveries,convergence,errors,auc,term_counts

def test_recovery_and_right_censoring():
    r=recoveries([.9,.3,.4,.85,.86,.2,.9])
    assert r[0]["length"]==2 and r[0]["distance"]==1
    assert r[1]["distance"] is None and not r[1]["within3_evaluable"]

def test_multi_token_word_mapping():
    tok=get_tokenizer(True,language="en")
    ids=tok.encode(" The patient takes hydrochlorothiazide, daily.")
    spans=word_spans(tok,ids)
    word=next(w for w in spans if "hydrochlorothiazide" in w["text"])
    assert word["token_count"]>1
    assert tok.decode(ids[word["start"]:word["end"]]).strip()=="hydrochlorothiazide"
    assert all("," not in w["text"] for w in spans)

def test_shifted_convergence_and_no_match():
    c=convergence("the patient is stable today","a patient is stable today")
    assert c["matched"] and c["baseline_offset"]==1
    assert not convergence("a b c","d e f")["matched"]

def test_deletions_are_counted():
    assert errors("the patient has diabetes","the patient")["deletions"]==2
    assert auc([0,1],[.1,.9])==1
    assert auc([0,1],[.5,.5])==.5
    assert auc([0,0],[.1,.9]) is None

def test_term_boundaries():
    r=term_counts("hypoglycemia not hyperglycemia","hypoglycemia hypoglycemia",["hypoglycemia","hyperglycemia"])
    assert r=={"reference_terms":2,"matched_terms":1,"missed_terms":1,"false_terms":1}

def test_selective_edits_no_index_shift():
    words=[{"confidence":.1},{"confidence":.9},{"confidence":.2}]
    assert select_regions(words,budget=1)==[0]
    rs=[{"start":1,"end":3,"word_index":0,"candidates":[
        {"tokens":[2,3],"scores":{"3":-3}},{"tokens":[9],"scores":{"3":-1}}]},
        {"start":4,"end":5,"word_index":2,"candidates":[
        {"tokens":[5],"scores":{"3":-1}},{"tokens":[8,8],"scores":{"3":-5}}]}]
    assert replace_regions([1,2,3,4,5],rs,3)[0]==[1,9,4,5]
    assert replace_regions([1,2,3,4,5],rs,3,margin=3)[0]==[1,2,3,4,5]

def test_branch_cache_matches_full_prefix_and_does_not_merge_states():
    torch.manual_seed(7)
    model=Whisper(ModelDimensions(n_mels=4,n_audio_ctx=8,n_audio_state=16,n_audio_head=2,n_audio_layer=1,
        n_vocab=32,n_text_ctx=16,n_text_state=16,n_text_head=2,n_text_layer=2)).eval()
    # The decoder positional embeddings are uninitialized in a fresh model.
    torch.nn.init.normal_(model.decoder.positional_embedding,std=.02)
    features=torch.randn(1,8,16)
    with torch.inference_mode():
        with CacheSession(model,features) as session:
            session.step(torch.tensor([[1,2,3]]))
            snapshot=session.snapshot()
        with CacheSession(model,features,snapshot) as session:
            session.select([0,0])
            first=session.step(torch.tensor([[4],[5]]))
            final=session.step(torch.tensor([[6],[6]]))
        expected=model.decoder(torch.tensor([[1,2,3,4,6],[1,2,3,5,6]]),features.expand(2,-1,-1))[:,-1]
        assert torch.allclose(final,expected,atol=2e-5,rtol=2e-5)
        assert not torch.allclose(final[0],final[1])
        assert next(iter(snapshot.values())).shape[1]==3
        assert all(not m._forward_hooks for m in model.decoder.modules())

def test_full_number_normalization_does_not_create_errors():
    from local_whisper.metrics import word_error_labels
    words=[{"text":" twenty"},{"text":" five"},{"text":" milligrams"}]
    labels,deletions=word_error_labels("twenty five milligrams",words,"twenty five milligrams")
    assert labels==[False,False,False] and deletions==0

@pytest.mark.parametrize("anchor_eot",[False,True])
def test_rescoring_matches_uncached_teacher_forcing(anchor_eot):
    from local_whisper.decoder import Engine,Trace
    torch.manual_seed(5)
    torch.set_num_threads(2)
    model=Whisper(ModelDimensions(n_mels=4,n_audio_ctx=8,n_audio_state=16,n_audio_head=2,n_audio_layer=1,
        n_vocab=51866,n_text_ctx=64,n_text_state=16,n_text_head=2,n_text_layer=1)).eval()
    torch.nn.init.normal_(model.decoder.positional_embedding,std=.02)
    engine=Engine(model,max_tokens=16)
    tok=engine.tokenizer
    ids=tok.encode(" cardiomyopathy is stable today")
    words=word_spans(tok,ids)
    for w in words:w["confidence"]=.9
    features=torch.randn(1,8,16)
    with torch.inference_mode():
        with CacheSession(model,features) as session:
            raw=session.step(torch.tensor([engine.initial]))
            snapshot=session.snapshot()
        trace=Trace(ids,[],words,[snapshot],[raw],tok.decode(ids),0,False)
        original=ids[:words[0]["end"]]
        region={"start":0,"end":words[0]["end"],"word_index":0,"span_words":1,"candidates":[
            {"tokens":original,"is_baseline":True},{"tokens":tok.encode(" anemia"),"is_baseline":False}]}
        engine.rescore(features,trace,region,anchor_eot=anchor_eot)
        for c in region["candidates"]:
            for h in (0,1,3):
                suffix=ids[words[0]["end"]:words[min(h,len(words)-1)]["end"]] if h else []
                if anchor_eot and h>=len(words)-1:suffix=ids[words[0]["end"]:]+[tok.eot]
                seq=c["tokens"]+suffix
                full=engine.initial+seq
                logits=model.decoder(torch.tensor([full]),features)
                score=0
                for pos,tid in enumerate(seq):
                    idx=len(engine.initial)+pos-1
                    lp=engine.filtered(logits[:,idx],torch.tensor([full[:idx+1]])).log_softmax(-1)
                    score+=float(lp[0,tid])
                lp=engine.filtered(logits[:,-1],torch.tensor([full])).log_softmax(-1)
                if not (anchor_eot and seq[-1]==tok.eot):
                    score+=float(torch.logsumexp(lp[0,engine.boundary],dim=0))
                assert abs(score-c["scores"][str(h)])<2e-4
