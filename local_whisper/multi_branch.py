"""Gap-qualified token branches with a width cap on a fixed greedy primary.

The primary is decoded once. Prefix caches let each side run independently,
which avoids changing the primary batch shape and avoids width-dependent
suppression of later fork sites. All references stay outside this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .branch_alternatives import BranchPolicy, complete_alternative, find_rejoin
from .decoder import CacheSession, Timer, word_spans


@dataclass(frozen=True)
class MultiBranchPolicy:
    gap_threshold: float = .10
    max_branch_tokens: int = 12
    match_tokens: int = 1
    max_shift: int = 4
    boundary_only: bool = False
    # Side branches per primary token position; the main path is excluded.
    max_branches_per_site: int | None = 2
    # Abort guard per clip, applied after the explicit per-site cap.
    max_total_branches: int | None = 10000

    def __post_init__(self):
        BranchPolicy(gap_threshold=self.gap_threshold,
                     max_branch_tokens=self.max_branch_tokens,
                     match_tokens=self.match_tokens, max_shift=self.max_shift)
        if self.max_branches_per_site is not None and (
                type(self.max_branches_per_site) is not int or self.max_branches_per_site < 1):
            raise ValueError("max_branches_per_site must be a positive integer or None")
        if self.max_total_branches is not None and self.max_total_branches < 1:
            raise ValueError("max_total_branches must be positive or None")


def gap_value(value):
    """Use the same float32 threshold for selection and saved-run filtering."""
    return float(torch.tensor(value, dtype=torch.float32))


def eligible_candidates(log_probs, primary_token, eot, gap, max_candidates=None):
    """All finite ordinary-text tokens with p(top1)-p(token) < gap.

    Suppressed tokens, EOT, and other special tokens are excluded. There is no
    probability-floor pruning. An explicit cap retains the highest-probability
    alternatives; None preserves exhaustive selection. Ties use token ID.
    """
    probs = log_probs[:eot].exp()
    delta = probs[primary_token] - probs
    allowed = torch.isfinite(log_probs[:eot])
    allowed[primary_token] = False
    ids = torch.nonzero(allowed & (delta < gap), as_tuple=False).flatten()
    if max_candidates is not None:
        if type(max_candidates) is not int or max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer or None")
        if ids.numel() > max_candidates:
            # Bound CPU transfer even if the gap admits the entire vocabulary.
            values = probs[ids]
            cutoff = values.topk(max_candidates).values.min()
            higher = ids[values > cutoff]
            tied = ids[values == cutoff][:max_candidates - higher.numel()]
            ids = torch.cat([higher, tied])
    probabilities = probs[ids].tolist()
    differences = delta[ids].tolist()
    selected = [
        {"token": token, "probability": probability, "gap": difference}
        for token, probability, difference in zip(ids.tolist(), probabilities, differences)
    ]
    selected.sort(key=lambda x: (-x["probability"], x["token"]))
    for rank, candidate in enumerate(selected, start=2):
        candidate["rank"] = rank
    return selected


def collect_primary(engine, features, policy, profile_gaps):
    """Save only fork-prefix snapshots needed by the requested decoding gap."""
    tok = engine.tokenizer
    history = torch.tensor([engine.initial], device=engine.device)
    primary, seeds, sites = [], [], []
    finished = False
    rows = 0
    gaps = sorted(set([policy.gap_threshold, *profile_gaps]))
    if any(not math.isfinite(g) or not 0 <= g <= 1 for g in gaps):
        raise ValueError("Profile gaps must be finite values in [0,1]")
    with Timer(engine.device) as timer, CacheSession(engine.model, features) as session:
        raw = session.step(history)
        rows += 1
        while len(primary) < engine.max_tokens:
            lp = engine.filtered(raw, history).log_softmax(-1)[0]
            first = int(lp.argmax())
            if first == tok.eot:
                finished = True
                break
            if first >= tok.eot:
                raise AssertionError("Primary maximum is not ordinary text")
            probs = lp[:tok.eot].exp()
            allowed = torch.isfinite(lp[:tok.eot])
            allowed[first] = False
            differences = probs[first] - probs
            counts = torch.stack([(allowed & (differences < g)).sum() for g in gaps]).tolist()
            p1 = float(probs[first])
            runner_up = float(probs.masked_fill(~allowed, -1).max())
            offset = len(primary)
            eligible_count = counts[gaps.index(policy.gap_threshold)]
            selected_count = (eligible_count if policy.max_branches_per_site is None else
                              min(eligible_count, policy.max_branches_per_site))
            sites.append({
                "token_offset": offset, "token": first, "p1": p1,
                "runner_up_probability": max(0., runner_up),
                "eligible_text_alternatives": int(allowed.sum()),
                "counts": {str(g): count for g, count in zip(gaps, counts)},
                "selected_branches": selected_count,
                "dropped_by_cap": eligible_count - selected_count,
            })
            candidates = eligible_candidates(lp, first, tok.eot, policy.gap_threshold,
                                             policy.max_branches_per_site)
            if candidates:
                seeds.append({
                    "token_offset": offset, "p1": p1,
                    "runner_up_probability": max(0., runner_up),
                    "candidates": candidates, "cache": session.snapshot(),
                })
            primary.append(first)
            history = torch.cat([history, torch.tensor([[first]], device=engine.device)], dim=1)
            if len(primary) >= engine.max_tokens:
                break
            raw = session.step(history[:, -1:])
            rows += 1
        words = word_spans(tok, primary)
    return {
        "tokens": primary, "text": tok.decode(primary).strip(), "words": words,
        "seeds": seeds, "sites": sites, "truncated": not finished,
        "decoder_rows": rows, "seconds": timer.seconds, "profile_gaps": gaps,
    }


def decode_side(engine, features, primary, seed, candidate, policy):
    tok = engine.tokenizer
    fork = seed["token_offset"]
    tail = primary["tokens"][fork:] + ([] if primary["truncated"] else [tok.eot])
    history = torch.tensor(
        [engine.initial + primary["tokens"][:fork] + [candidate["token"]]],
        device=engine.device,
    )
    side = [candidate["token"]]
    rows = 0
    rejoin_policy = BranchPolicy(
        max_branch_tokens=policy.max_branch_tokens, match_tokens=policy.match_tokens,
        max_shift=policy.max_shift, boundary_only=policy.boundary_only,
    )
    with CacheSession(engine.model, features, cache=seed["cache"]) as session:
        while True:
            visible_primary = tail[:len(side)]
            rejoin = find_rejoin(visible_primary, side, rejoin_policy, engine.boundary_ids, tok.eot)
            reason = (
                "rejoined" if rejoin else
                "side_eot" if side[-1] == tok.eot else
                "primary_eot" if visible_primary and visible_primary[-1] == tok.eot else
                "horizon" if len(side) >= policy.max_branch_tokens else
                "primary_limit" if len(side) >= len(tail) else None
            )
            if reason:
                break
            raw = session.step(history[:, -1:])
            rows += 1
            next_token = int(engine.filtered(raw, history).argmax(-1))
            side.append(next_token)
            history = torch.cat(
                [history, torch.tensor([[next_token]], device=engine.device)], dim=1
            )
    event = {
        "token_offset": fork, "p1": seed["p1"],
        "p2": seed["runner_up_probability"],
        "candidate_token": candidate["token"], "candidate_probability": candidate["probability"],
        "candidate_rank": candidate["rank"], "gap": candidate["gap"],
        "ratio": candidate["probability"] / seed["p1"],
        "trigger": "all_within_gap", "primary_path": visible_primary, "side_path": side,
        "stop_reason": reason, "rejoin": rejoin, "branch_tokens": len(side),
        "extra_decoder_rows": rows,
    }
    alt, status = complete_alternative(
        tok, primary["tokens"], primary["words"], event
    )
    event["alternative_status"] = status or "recorded"
    if alt:
        alt["trigger_candidate_probability"] = candidate["probability"]
        alt["candidate_rank"] = candidate["rank"]
    return event, alt


@torch.inference_mode()
def decode_multi_alternatives(engine, features, policy=None, profile_gaps=()):
    policy = policy or MultiBranchPolicy()
    with Timer(engine.device) as total_timer:
        primary = collect_primary(engine, features, policy, profile_gaps)
        branch_count = sum(len(seed["candidates"]) for seed in primary["seeds"])
        if policy.max_total_branches is not None and branch_count > policy.max_total_branches:
            raise RuntimeError(
                f"Selected gap branches require {branch_count} branches, exceeding the explicit "
                f"run guard {policy.max_total_branches}. "
                + ("No top-k pruning was applied. " if policy.max_branches_per_site is None else
                   f"Per-site side cap is {policy.max_branches_per_site}. ")
                + "Choose a smaller gap/cap or explicitly raise/disable the guard."
            )
        events, alternatives, seen = [], [], {}
        with Timer(engine.device) as side_timer:
            for seed in primary["seeds"]:
                for candidate in seed["candidates"]:
                    event, alt = decode_side(engine, features, primary, seed, candidate, policy)
                    index = len(events)
                    if alt:
                        key = (alt["start"], alt["end"], tuple(alt["tokens"]))
                        if key not in seen:
                            seen[key] = len(alternatives)
                            alternatives.append({**alt, "source_events": [], "minimum_gap": alt["gap"]})
                        alt_index = seen[key]
                        alternatives[alt_index]["source_events"].append(index)
                        alternatives[alt_index]["minimum_gap"] = min(
                            alternatives[alt_index]["minimum_gap"], event["gap"]
                        )
                        event["alternative_index"] = alt_index
                    events.append(event)
        result = {
            "text": primary["text"], "tokens": primary["tokens"], "words": primary["words"],
            "truncated": primary["truncated"], "events": events, "alternatives": alternatives,
            "sites": primary["sites"], "profile_gaps": primary["profile_gaps"],
            "primary_seconds": primary["seconds"], "side_seconds": side_timer.seconds,
            "primary_decoder_rows": primary["decoder_rows"],
            "extra_decoder_rows": sum(e["extra_decoder_rows"] for e in events),
            "fork_sites": len(primary["seeds"]), "branches": branch_count,
            "primary_policy": "greedy_always",
            "candidate_policy": ("all_gap_complete_words_v1" if policy.max_branches_per_site is None
                                 else "capped_gap_complete_words_v2"),
            "eligible_branches": sum(s["counts"][str(policy.gap_threshold)] for s in primary["sites"]),
            "dropped_by_cap": sum(s["dropped_by_cap"] for s in primary["sites"]),
            "execution": "single_row_greedy_then_independent_cached_sides",
            "site_budget": None, "nested_branches": False, "top_k_cap": policy.max_branches_per_site,
            "max_branches_per_site": policy.max_branches_per_site,
            "cap_excludes_primary": True,
        }
    result["seconds"] = total_timer.seconds
    return result