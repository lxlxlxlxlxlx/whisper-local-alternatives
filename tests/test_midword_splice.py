"""Regression cases for complete-word candidates; synthetic pieces are not BPE IDs."""
from dataclasses import replace

import pytest

from local_whisper.branch_alternatives import BranchPolicy, complete_alternative, find_rejoin
from local_whisper.decoder import word_spans


class ThreePieceTokenizer:
    eot = 99
    pieces = {1: " in", 2: " but", 3: "ter", 4: "national", 5: "fly", 6: " is"}

    def decode(self, tokens):
        return "".join(self.pieces[t] for t in tokens if t != self.eot)

    def split_to_word_tokens(self, tokens):
        texts, groups = [], []
        for token in tokens:
            piece = self.decode([token])
            if not groups or token == self.eot or piece.startswith(" "):
                texts.append(piece)
                groups.append([token])
            else:
                texts[-1] += piece
                groups[-1].append(token)
        return texts, groups


def make_event(main, side, rejoin, fork=0):
    return {
        "stop_reason": "rejoined", "token_offset": fork, "rejoin": rejoin,
        "primary_path": main, "side_path": side,
        "p1": 0.50, "p2": 0.49, "gap": 0.01, "ratio": 0.98,
    }


@pytest.mark.parametrize("boundary_only", [False, True])
def test_midword_match_waits_and_uses_the_independent_side_tail(boundary_only):
    tok = ThreePieceTokenizer()
    main, side = [1, 3, 4, 6], [2, 3, 5, 6]
    policy = BranchPolicy(boundary_only=boundary_only)
    assert find_rejoin(main[:2], side[:2], policy, {6}, tok.eot) is None
    assert find_rejoin(main[:3], side[:3], policy, {6}, tok.eot) is None
    rejoin = find_rejoin(main, side, policy, {6}, tok.eot)
    alt, reason = complete_alternative(
        tok, main, word_spans(tok, main), make_event(main, side, rejoin)
    )
    assert reason is None
    assert alt["original"] == " international"
    assert alt["text"] == " butterfly"
    assert alt["tokens"] == side[:3]
    assert alt["completion"] == "side_generated"
    assert alt["shared_suffix_tokens"] == 0
    assert alt["end"] == 3
    assert main == [1, 3, 4, 6]


@pytest.mark.parametrize("boundary_only", [False, True])
def test_insertion_cannot_borrow_the_unobserved_anchor_word_tail(boundary_only):
    tok = ThreePieceTokenizer()
    tok.pieces = {**tok.pieces, 7: " the", 8: "mediate"}
    main, side = [1, 3, 4, 6], [7, 1, 3, 8, 6]
    policy = BranchPolicy(boundary_only=boundary_only)
    for n in (2, 3, 4):
        assert find_rejoin(main[:n], side[:n], policy, {1, 6, 7}, tok.eot) is None
    rejoin = find_rejoin(main, side, policy, {1, 6, 7}, tok.eot)
    alt, reason = complete_alternative(
        tok, main, word_spans(tok, main), make_event(main, side, rejoin)
    )
    assert reason is None
    assert alt["text"] == " the intermediate"
    assert alt["text"] != " the international"
    assert alt["tokens"] == side[:-1]
    assert alt["shared_suffix_tokens"] == 0


def test_identical_word_tail_must_be_observed_even_if_it_later_matches():
    tok = ThreePieceTokenizer()
    tok.pieces = {**tok.pieces, 7: " g", 8: "irt", 9: "land", 10: " k"}
    main, side = [10, 8, 9, 6], [7, 8, 9, 6]
    policy = BranchPolicy()
    for n in (2, 3):
        assert find_rejoin(main[:n], side[:n], policy, {6}, tok.eot) is None
    rejoin = find_rejoin(main, side, policy, {6}, tok.eot)
    assert rejoin["primary_offset"] == 1
    assert rejoin["primary_end"] == rejoin["side_end"] == 3
    alt, reason = complete_alternative(
        tok, main, word_spans(tok, main), make_event(main, side, rejoin)
    )
    assert reason is None and alt["text"] == " girtland"
    assert alt["tokens"] == side[:-1]
    assert alt["verified_suffix_tokens"] == 2
    assert alt["shared_suffix_tokens"] == 0


def test_renderer_rejects_old_midword_events_instead_of_repairing_them():
    tok = ThreePieceTokenizer()
    main, side = [1, 3, 4, 6], [2, 3]
    old = {"primary_offset": 1, "side_offset": 1, "anchor_tokens": [3]}
    alt, reason = complete_alternative(
        tok, main, word_spans(tok, main), make_event(main[:2], side, old)
    )
    assert alt is None and reason == "unverified_completion"


def test_renderer_rejects_fabricated_completion_and_a_divergent_shared_tail():
    tok = ThreePieceTokenizer()
    main, side = [1, 3, 4, 6], [2, 3, 4, 6]
    rejoin = find_rejoin(main, side, BranchPolicy(), {6}, tok.eot)
    for unverified in (side[:2], [2, 3, 5, 6]):
        alt, reason = complete_alternative(
            tok, main, word_spans(tok, main), make_event(main, unverified, rejoin)
        )
        assert alt is None and reason == "unverified_completion"


def test_terminal_eot_is_an_observed_word_boundary():
    tok = ThreePieceTokenizer()
    main_path, side = [1, 3, 4, tok.eot], [2, 3, 5, tok.eot]
    rejoin = find_rejoin(main_path, side, BranchPolicy(), set(), tok.eot)
    assert rejoin is not None
    main = main_path[:-1]
    alt, reason = complete_alternative(
        tok, main, word_spans(tok, main), make_event(main_path, side, rejoin)
    )
    assert reason is None and alt["text"] == " butterfly"
    assert alt["end"] == len(main)
    assert tok.eot not in alt["tokens"]


def test_an_inherited_prefix_may_remain_when_the_side_deletes_a_word_suffix():
    tok = ThreePieceTokenizer()
    main = [1, 3, 4, 6]
    # Fork inside the word: the side ends "inter" where the main adds "national".
    main_path, side = main[2:], [6]
    rejoin = find_rejoin(main_path, side, BranchPolicy(), {6}, tok.eot)
    alt, reason = complete_alternative(
        tok, main, word_spans(tok, main), make_event(main_path, side, rejoin, fork=2)
    )
    assert reason is None and alt["text"] == " inter"
    assert alt["tokens"] == main[:2]
    assert alt["inherited_prefix_tokens"] == 2
    assert alt["side_generated_tokens"] == 0


def test_match_length_and_shift_limits_still_apply_after_completion():
    tok = ThreePieceTokenizer()
    tok.pieces = {**tok.pieces, 7: " today", 8: " the"}
    main, side = [1, 3, 4, 6, 7], [8, 2, 3, 5, 6, 7]
    policy = BranchPolicy(match_tokens=2)
    assert find_rejoin(main[:-1], side[:-1], policy, {6, 7, 8}, tok.eot) is None
    rejoin = find_rejoin(main, side, policy, {6, 7, 8}, tok.eot)
    assert rejoin["primary_end"] == 3 and rejoin["side_end"] == 4
    assert find_rejoin(main, side, replace(policy, max_shift=0), {6, 7, 8}, tok.eot) is None