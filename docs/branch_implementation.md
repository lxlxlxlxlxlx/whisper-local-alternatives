# Candidate-only branches: implementation notes

The primary remains the original greedy transcript. Side paths collect local
alternatives and are discarded; they never replace the primary's history or KV
cache. The current candidate policy is side_generated_complete_words_v1.

## Complete-word stopping rule

1. Score the current primary prefix. A small top-two probability gap opens one
   side path with the runner-up token.
2. Advance the primary and side with separate cache snapshots and single-row
   forward calls.
3. A common token inside a word is provisional. Continue independently until
   the shared tail, including a closing word boundary, has been observed on
   both paths. If that tail diverges, seek a later common anchor.
4. The closing boundary is excluded from the candidate. The candidate consists
   of the inherited prefix before the fork and the observed side tokens up to
   that boundary. It never copies an unobserved primary suffix.
5. If the anchor starts at primary offset zero, also finish that anchor word.
   This covers insertions such as primary "international" versus side
   "the intermediate"; matching the initial "in" is not sufficient.
6. On a verified rejoin, record the candidate and discard the side cache.
   If the side budget, primary limit, or unmatched EOT arrives first, keep the
   event as diagnostics and omit an incomplete suggestion.

A common token and even a common suffix do not prove equal decoder states or
acoustic alignment. This change prevents fabricated word tails; it does not
guarantee a dictionary word, a correct transcription, or a correct textual
alignment in repeated phrases.

The renderer independently validates the completion indices, observed boundary,
equal suffix, primary span, and lexical boundaries. Old events lacking completion
evidence are rejected instead of being silently repaired. Unicode-invalid,
punctuation-only, broken-left-boundary, and normalization-equivalent results are
also suppressed.

## Why the original suffix splice was insufficient

These are synthetic pieces, not claims about Whisper's actual BPE segmentation:

~~~text
primary: in  + ter + national  -> international
side:    but + ter + fly       -> butterfly
~~~

The former rule stopped at "ter" and displayed "butternational" by borrowing
"national". The current decoder keeps the side alive, observes its own "fly",
and can emit "butterfly" once a closing boundary and valid splice are observed.

The old boundary_only option alone was insufficient: a token at the start of
the primary word could be matched after an inserted word, with the remainder
still copied before the side generated it. Both settings now require verified
word completion. boundary_only additionally requires the initial anchor itself
to start at a boundary; it is not the switch that enables completion safety.

Regression cases cover divergent and identical word tails, insertions, EOT,
inherited prefixes, invalid old events, full decoder execution, budget limits,
and unchanged primary tokens. See [tests](../tests/test_midword_splice.py) and
[decoder regressions](../tests/test_branch_alternatives.py).

## Primary execution and numerical behavior

An earlier two-row FP16 implementation changed a primary output. The current
implementation alternates single-row forwards and restores the primary cache
after each side forward. CacheSession.restore mutates the dictionary captured
by the hooks instead of replacing it.

Word completion changes only the side lifetime and which suggestions are shown.
More time with a live side can also suppress later fork opportunities, because
there is still at most one active side. Tests and audio experiments compare
actual primary tokens with official greedy; they do not claim numerical
equivalence on all hardware or configurations.

## Output contract and CLI

~~~bash
.venv/bin/python scripts/transcribe_alternatives.py recording.wav \
  --mode branch --gap-threshold 0.20 --branch-max-tokens 12 \
  --output alternatives.json
~~~

text is the unchanged primary. alternatives contains word/phrase suggestions;
start/end index the primary token list, not characters or timestamps.

- completion is side_generated for every displayed candidate.
- shared_suffix_tokens is retained for compatibility and is always zero.
- verified_suffix_tokens counts common suffix tokens independently observed on
  the side before the closing boundary.
- inherited_prefix_tokens counts the common prefix retained before the fork.
- side_generated_tokens counts the side tokens included in the suggestion.
- rejoin includes primary_end, side_end, and boundary_token as completion
  evidence; offsets inside rejoin are relative to the fork.
- candidate_policy identifies the corrected rule in saved results.

For relative trigger closeness, use --branch-trigger ratio --ratio-threshold 0.80.
--match-tokens controls the initial matching run. --boundary-rejoin restricts
that initial anchor to a boundary; complete-word validation always applies.

The historical v2 results and their candidate error audit describe the former
suffix-splice rule. New measurements are stored separately in
the local trace `results/branch_word_completion.jsonl` and
[paired timing](../results/branch_word_completion_timing.json).
The pre-change source used by the timing comparison is preserved in
[the snapshot](../results/code_snapshots/branch_alternatives_before_word_completion.py).