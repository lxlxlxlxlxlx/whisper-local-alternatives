"""Tests for primary-preserving alternative-only branching."""
from dataclasses import replace
from types import SimpleNamespace
import math
import pytest
import torch
from whisper.tokenizer import get_tokenizer
import local_whisper.branch_alternatives as module
from local_whisper.branch_alternatives import BranchPolicy,find_rejoin,complete_alternative,decode_alternatives

def test_gap_focuses_two_competitors_and_ratio_handles_scale():
    probability=BranchPolicy(trigger="probability")
    gap=BranchPolicy(trigger="gap",gap_threshold=.2)
    ratio=BranchPolicy(trigger="ratio",ratio_threshold=.8)
    assert probability.fires(.55,.10) and not gap.fires(.55,.10)
    assert gap.fires(.49,.48) and ratio.fires(.49,.48)
    assert gap.fires(.10,.02) and not ratio.fires(.10,.02)
    assert not gap.fires(.8,.15)
    for p1 in (.1,.3,.5,.7,.9):
        for p2 in (.01,.05,.1):
            if p2<=p1 and p1+p2<=1 and gap.fires(p1,p2):
                assert p1<.6

def test_invalid_thresholds_and_budgets():
    for kwargs in [dict(trigger="entropy"),dict(gap_threshold=float("nan")),
                   dict(ratio_threshold=1.1),dict(budget=-1),dict(max_branch_tokens=1)]:
        with pytest.raises(ValueError):BranchPolicy(**kwargs)

def test_rejoin_can_shift_but_respects_completion_and_match_length():
    policy=BranchPolicy()
    assert find_rejoin([1,2,3],[8,9,2],policy,{2},99)=={
        "primary_offset":1,"side_offset":2,"anchor_tokens":[2],
        "primary_end":1,"side_end":2,"boundary_token":2}
    assert find_rejoin([1,2],[8,2],replace(policy,boundary_only=True),{3},99) is None
    assert find_rejoin([1,2],[8,2],replace(policy,match_tokens=2),{2},99) is None
    assert find_rejoin([1,2],[8,2],policy,set(),99) is None
    assert find_rejoin([1,2,3],[8,2,3],replace(policy,max_shift=0),{3},99)["primary_end"]==2


def test_complete_multi_token_alternative_uses_only_generated_side_tokens():
    tok=get_tokenizer(True,language="en")
    a=tok.encode(" cardiomyopathy is stable")
    b=tok.encode(" neuropathy is stable")
    policy=BranchPolicy(max_shift=20)
    boundaries={token for token in set(a+b) if tok.decode([token]).startswith(" ")}
    rejoin=find_rejoin(a,b,policy,boundaries,tok.eot)
    assert rejoin is not None
    words=module.word_spans(tok,a)
    event={"stop_reason":"rejoined","token_offset":0,"rejoin":rejoin,
           "primary_path":a,"side_path":b,"p1":.45,"p2":.44,"gap":.01,"ratio":.44/.45}
    alt,reason=complete_alternative(tok,a,words,event)
    assert reason is None and alt["text"]==" neuropathy"
    assert alt["start"]==0 and alt["end"]==words[0]["end"]
    assert alt["tokens"]==b[:rejoin["side_end"]]
    assert alt["shared_suffix_tokens"]==0


class FakeTokenizer:
    eot=8
    pieces={0:"<start>",1:" old",2:" new",3:" word",4:" again",5:" different",
            6:" last",7:" finish",8:"<eot>"}
    def decode(self,tokens):
        return "".join(self.pieces[t] for t in tokens if t<self.eot and t!=0)
    def split_to_word_tokens(self,tokens):
        return [self.decode([t]) for t in tokens],[[t] for t in tokens]

class FakeSession:
    selections=[]
    stepped_rows=[]
    def __init__(self,model,features):
        self.prefixes=[[]];self.model=model
    def __enter__(self):return self
    def __exit__(self,*exc):pass
    def select(self,indices):
        type(self).selections.append(indices.copy())
        self.prefixes=[self.prefixes[i].copy() for i in indices]
    def snapshot(self):return {"prefixes":[p.copy() for p in self.prefixes]}
    def restore(self,cache):self.prefixes=[p.copy() for p in cache["prefixes"]]
    def step(self,tokens):
        type(self).stepped_rows.append(len(tokens))
        rows=[]
        for prefix,addition in zip(self.prefixes,tokens.tolist()):
            prefix+=addition
            probs=self.model(prefix)
            rows.append([math.log(probs.get(i,1e-12)) for i in range(9)])
        return torch.tensor(rows)

def fake_engine(distribution,max_tokens=20):
    return SimpleNamespace(model=distribution,device=torch.device("cpu"),initial=[0],
        tokenizer=FakeTokenizer(),boundary_ids=set(range(1,9)),max_tokens=max_tokens,
        filtered=lambda raw,history:raw)

def test_never_promote_better_scoring_side_and_stop_at_rejoin(monkeypatch):
    # Side has the much stronger local continuation. Primary must still survive.
    def distribution(prefix):
        if prefix==[0]:return {1:.51,2:.48,8:.01}
        if prefix==[0,1]:return {3:.6,5:.39,8:.01}
        if prefix==[0,2]:return {3:.99,5:.005,8:.005}
        return {8:.99,6:.01}
    monkeypatch.setattr(module,"CacheSession",FakeSession)
    FakeSession.selections=[];FakeSession.stepped_rows=[]
    out=decode_alternatives(fake_engine(distribution),None,BranchPolicy())
    assert out["tokens"]==[1,3]
    assert out["alternatives"][0]["text"]==" new"
    assert out["events"][0]["stop_reason"]=="rejoined"
    assert out["events"][0]["branch_tokens"]==2
    assert FakeSession.selections==[]
    assert FakeSession.stepped_rows==[1,1,1,1]

def test_no_fork_and_unanchored_horizon_keep_primary(monkeypatch):
    def distribution(prefix):
        if prefix==[0]:return {1:.51,2:.48,8:.01}
        if 2 in prefix:return {5:.99,8:.01}
        if len(prefix)<5:return {3:.99,8:.01}
        return {8:.99,3:.01}
    monkeypatch.setattr(module,"CacheSession",FakeSession)
    no_branch=decode_alternatives(fake_engine(distribution),None,BranchPolicy(budget=0))
    branch=decode_alternatives(fake_engine(distribution),None,BranchPolicy(budget=1,max_branch_tokens=3))
    assert no_branch["tokens"]==branch["tokens"]==[1,3,3,3]
    assert branch["events"][0]["stop_reason"]=="horizon"
    assert branch["alternatives"]==[]


def test_cache_restore_keeps_primary_prefix_and_original_hooks():
    from whisper.model import Whisper,ModelDimensions
    from local_whisper.decoder import CacheSession
    torch.manual_seed(16)
    model=Whisper(ModelDimensions(n_mels=4,n_audio_ctx=8,n_audio_state=16,n_audio_head=2,n_audio_layer=1,
        n_vocab=32,n_text_ctx=16,n_text_state=16,n_text_head=2,n_text_layer=2)).eval()
    torch.nn.init.normal_(model.decoder.positional_embedding,std=.02)
    features=torch.randn(1,8,16)
    with torch.inference_mode():
        with CacheSession(model,features) as session:
            session.step(torch.tensor([[1,2,3]]))
            fork=session.snapshot()
            session.step(torch.tensor([[4]]))
            primary=session.snapshot()
            session.restore(fork)
            session.step(torch.tensor([[5]]))
            side=session.snapshot()
            session.restore(primary)
            actual=session.step(torch.tensor([[6]]))
            assert next(iter(fork.values())).shape[1]==3
            assert next(iter(side.values())).shape[1]==4
        expected=model.decoder(torch.tensor([[1,2,3,4,6]]),features)[:,-1]
        assert torch.allclose(actual,expected,atol=2e-5,rtol=2e-5)
        assert all(not m._forward_hooks for m in model.decoder.modules())

def test_exact_ties_do_not_change_primary_argmax(monkeypatch):
    def distribution(prefix):
        if prefix==[0]:return {1:.49,2:.49,8:.02}
        if len(prefix)==2:return {3:.99,8:.01}
        return {8:.99,3:.01}
    monkeypatch.setattr(module,"CacheSession",FakeSession)
    out=decode_alternatives(fake_engine(distribution),None,BranchPolicy())
    assert out["tokens"]==[1,3]


class MultiTokenFakeTokenizer(FakeTokenizer):
    pieces={0:"<start>",1:" in",2:" but",3:"ter",4:"national",5:"fly",
            6:" is",7:" finished",8:"<eot>"}
    def split_to_word_tokens(self,tokens):
        texts,groups=[],[]
        for token in tokens:
            piece=self.decode([token])
            if not groups or token==self.eot or piece.startswith(" "):
                texts.append(piece);groups.append([token])
            else:
                texts[-1]+=piece;groups[-1].append(token)
        return texts,groups


def multi_token_engine(max_tokens=20):
    def distribution(prefix):
        if prefix==[0]:return {1:.51,2:.48,8:.01}
        path=[3,4,6,8] if prefix[1]==1 else [3,5,6,8]
        token=path[min(len(prefix)-2,len(path)-1)]
        return {token:.99,7:.01}
    engine=fake_engine(distribution,max_tokens)
    engine.tokenizer=MultiTokenFakeTokenizer()
    engine.boundary_ids={1,2,6,7,8}
    return engine


def test_decoder_continues_past_midword_match_without_changing_primary(monkeypatch):
    monkeypatch.setattr(module,"CacheSession",FakeSession)
    baseline=decode_alternatives(multi_token_engine(),None,BranchPolicy(budget=0))
    result=decode_alternatives(multi_token_engine(),None,BranchPolicy())
    assert result["tokens"]==baseline["tokens"]==[1,3,4,6]
    assert result["text"]=="international is"
    assert result["alternatives"][0]["text"]==" butterfly"
    assert result["alternatives"][0]["tokens"]==[2,3,5]
    assert result["alternatives"][0]["shared_suffix_tokens"]==0
    assert result["events"][0]["branch_tokens"]==4
    assert result["events"][0]["stop_reason"]=="rejoined"


@pytest.mark.parametrize("horizon",[2,3])
def test_decoder_suppresses_incomplete_words_at_the_side_budget(monkeypatch,horizon):
    monkeypatch.setattr(module,"CacheSession",FakeSession)
    result=decode_alternatives(multi_token_engine(),None,
                              BranchPolicy(budget=1,max_branch_tokens=horizon))
    assert result["tokens"]==[1,3,4,6]
    assert result["alternatives"]==[]
    assert result["events"][0]["stop_reason"]=="horizon"
    assert result["events"][0]["branch_tokens"]==horizon


def test_decoder_suppresses_unclosed_words_at_the_primary_limit(monkeypatch):
    monkeypatch.setattr(module,"CacheSession",FakeSession)
    result=decode_alternatives(multi_token_engine(max_tokens=3),None,BranchPolicy())
    assert result["tokens"]==[1,3,4]
    assert result["alternatives"]==[]
    assert result["truncated"]
    assert result["events"][0]["stop_reason"]=="primary_limit"