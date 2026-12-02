import math
from types import SimpleNamespace

import pytest
import torch

import local_whisper.multi_branch as module
from local_whisper.multi_branch import MultiBranchPolicy, decode_multi_alternatives, eligible_candidates


class Tokenizer:
    eot = 8
    pieces = {0: "", 1: " main", 2: " alt", 3: " correct", 4: " end",
              5: " later", 6: " other", 7: " unused", 8: ""}
    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)
    def split_to_word_tokens(self, ids):
        texts, groups = [], []
        for token in ids:
            text = self.pieces[token]
            if not groups or text.startswith(" ") or token == self.eot:
                texts.append(text); groups.append([token])
            else:
                texts[-1] += text; groups[-1].append(token)
        return texts, groups


class Session:
    calls = []
    def __init__(self, model, features, cache=None):
        self.model = model
        self.prefix = list(cache["prefix"]) if cache else []
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return None
    def snapshot(self):
        return {"prefix": self.prefix.copy()}
    def step(self, ids):
        assert len(ids) == 1
        self.prefix.extend(ids[0].tolist())
        type(self).calls.append(self.prefix.copy())
        probs = self.model(self.prefix)
        return torch.tensor([[math.log(probs.get(i, 1e-12)) for i in range(9)]])


def engine(distribution, tokenizer=None):
    return SimpleNamespace(
        model=distribution, device=torch.device("cpu"), initial=[0], max_tokens=20,
        tokenizer=tokenizer or Tokenizer(), boundary_ids={1,2,3,4,5,6,7,8},
        filtered=lambda raw, history: raw,
    )


def test_every_finite_in_gap_token_is_selected_and_suppressed_tokens_are_excluded():
    lp = torch.tensor([math.log(.2), math.log(.19), math.log(.02),
                       math.log(1e-20), -torch.inf, math.log(.59)])
    candidates = eligible_candidates(lp, 0, eot=5, gap=.21)
    assert [x["token"] for x in candidates] == [1, 2, 3]
    assert [x["rank"] for x in candidates] == [2, 3, 4]


def test_gap_is_strict_and_equal_probabilities_keep_the_existing_primary():
    lp = torch.log(torch.tensor([.5, .25, .25, .0]))
    assert eligible_candidates(lp, 0, 3, .25) == []
    assert [x["token"] for x in eligible_candidates(lp, 0, 3, .251)] == [1, 2]
    tie = torch.log(torch.tensor([.49, .49, .02]))
    assert eligible_candidates(tie, 0, 2, 0) == []
    assert [x["token"] for x in eligible_candidates(tie, 0, 2, .01)] == [1]


def test_all_siblings_and_later_fork_sites_are_explored_independently(monkeypatch):
    def distribution(prefix):
        if prefix == [0]:
            return {1:.45, 2:.31, 3:.23, 8:.01}
        if len(prefix) == 2:
            return {4:.99, 7:.01}
        if prefix == [0,1,4]:
            return {5:.51, 6:.48, 8:.01}
        return {8:.99, 7:.01}
    monkeypatch.setattr(module, "CacheSession", Session)
    Session.calls = []
    result = decode_multi_alternatives(engine(distribution), None,
                                      MultiBranchPolicy(gap_threshold=.25), profile_gaps=(.1,))
    assert result["tokens"] == [1,4,5]
    assert result["branches"] == 3 and result["fork_sites"] == 2
    assert [e["candidate_token"] for e in result["events"]] == [2,3,6]
    assert [c["text"] for c in result["alternatives"]] == [" alt"," correct"," other"]
    assert result["primary_decoder_rows"] == 4
    assert result["extra_decoder_rows"] == 3
    assert result["sites"][0]["counts"]["0.1"] == 0
    assert result["sites"][2]["counts"]["0.1"] == 1
    assert all(c["shared_suffix_tokens"] == 0 for c in result["alternatives"])
    # Each side starts from the original prefix, not a sibling's history.
    assert [0,2] in Session.calls and [0,3] in Session.calls
    assert [0,1,4,6] in Session.calls
    assert [0,2,3] not in Session.calls


def test_resource_guard_aborts_instead_of_returning_top_k_results(monkeypatch):
    def distribution(prefix):
        return {1:.45,2:.31,3:.23,8:.01} if prefix == [0] else {8:.99,7:.01}
    monkeypatch.setattr(module, "CacheSession", Session)
    with pytest.raises(RuntimeError, match="No top-k pruning"):
        decode_multi_alternatives(engine(distribution), None,
                                  MultiBranchPolicy(gap_threshold=.25,max_total_branches=1,max_branches_per_site=None))


@pytest.mark.parametrize("horizon,expected", [(2, []), (4, [" butterfly"])])
def test_multi_branch_retains_full_word_verification(monkeypatch,horizon,expected):
    tok = Tokenizer()
    tok.pieces = {**tok.pieces,1:" in",2:" but",3:"ter",4:"national",5:"fly",6:" is"}
    def distribution(prefix):
        if prefix == [0]:
            return {1:.51,2:.48,8:.01}
        path = [3,4,6,8] if prefix[1] == 1 else [3,5,6,8]
        return {path[min(len(prefix)-2,3)]:.99,7:.01}
    eng = engine(distribution,tok)
    eng.boundary_ids = {1,2,6,7,8}
    monkeypatch.setattr(module, "CacheSession", Session)
    result = decode_multi_alternatives(eng,None,MultiBranchPolicy(
        gap_threshold=.1,max_branch_tokens=horizon))
    assert result["tokens"] == [1,3,4,6]
    assert [c["text"] for c in result["alternatives"]] == expected
    if not expected:
        assert result["events"][0]["stop_reason"] == "horizon"


def test_invalid_multi_branch_policy():
    for kwargs in ({"gap_threshold":float("nan")},{"gap_threshold":1.1},
                   {"max_total_branches":0},{"max_branch_tokens":1}):
        with pytest.raises(ValueError):
            MultiBranchPolicy(**kwargs)

def test_width_cap_bounds_large_gap_and_preserves_deterministic_ties():
    lp = torch.log(torch.tensor([.3, .2, .2, .2, .1]))
    assert [c["token"] for c in eligible_candidates(lp, 0, 5, .9, 2)] == [1, 2]
    assert len(eligible_candidates(lp, 0, 5, .9)) == 4


def test_cap_does_not_change_main_or_suppress_later_sites(monkeypatch):
    def distribution(prefix):
        if prefix == [0]:
            return {1:.35, 2:.3, 3:.2, 6:.14, 8:.01}
        if len(prefix) == 2:
            return {4:.99, 7:.01}
        if prefix == [0,1,4]:
            return {5:.51, 6:.48, 8:.01}
        return {8:.99, 7:.01}
    monkeypatch.setattr(module, "CacheSession", Session)
    outputs = [decode_multi_alternatives(engine(distribution), None,
               MultiBranchPolicy(gap_threshold=.25, max_branches_per_site=c))
               for c in (1, 2, None)]
    assert all(r["tokens"] == [1,4,5] for r in outputs)
    assert [r["branches"] for r in outputs] == [2,3,4]
    assert [r["dropped_by_cap"] for r in outputs] == [2,1,0]
    for r in outputs:
        assert r["eligible_branches"] == 4
        assert r["events"][-1]["token_offset"] == 2
        assert r["top_k_cap"] == r["max_branches_per_site"]


@pytest.mark.parametrize("cap", [0, -1, 1.5, True])
def test_width_cap_validation(cap):
    with pytest.raises(ValueError, match="max_branches_per_site"):
        MultiBranchPolicy(max_branches_per_site=cap)
