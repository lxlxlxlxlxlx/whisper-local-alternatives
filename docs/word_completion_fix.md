# Verifying the end of a suggested word

The original runner-up decoder could join two paths at a shared token inside a word and copy an unverified ending from the primary. The current decoder keeps both paths alive until they have independently produced the shared tail and a closing word boundary. The renderer checks that evidence again before displaying a suggestion.

## A three-token regression case

| Path | First piece | Shared piece | Last piece | Complete word |
|---|---|---|---|---|
| Primary | in | ter | national | international |
| Side | but | ter | fly | butterfly |

The old splice stopped at “ter” and displayed “butternational”. The revised decoder continues through “fly” and can display “butterfly” once it observes a valid boundary. These synthetic pieces isolate the failure mechanism. A second regression uses “international” and “the intermediate” to show why a shared token at the start of a word also needs verification.

If paths diverge again, the decoder looks for a later anchor. Insertions must complete the anchor word as well. An unfinished branch that reaches a token budget or an unmatched end-of-text contributes only diagnostics. A displayed alternative consists of the common prefix before the fork and actual side tokens. A complete suggestion can still be an incorrect word, or align to the wrong occurrence of a repeated word.

## Regression on recorded speech

At this stage 32 tests passed, including divergent and matching word tails, insertions, legacy events, EOT, inherited prefixes, budgets, full decoding and primary-cache consistency. The corrected decoder reran all 120 clips (3,394 reference words) once at the original gap < 0.20. Every primary matched both official greedy and the saved original token sequence, with 168 errors and 4.950% WER.

| Measurement | Before | After |
|---|---:|---:|
| Forks | 114 | 113 |
| Displayed suggestions | 26 | 26 |
| Mean side tokens, including seed | 2.56 | 2.88 |
| 95th percentile side tokens | 4 | 4 |
| Additional single-token decoder calls | 178 | 213 |
| Suggestions with borrowed primary suffixes | 5 | 0 |
| Errors under reference-informed candidate selection | 156 | 156 |

All 26 suggestions retained their text, token sequence and replacement span. The side independently generated all five formerly borrowed tails. One longer-lived branch suppressed a later fork. Nine suggestions reduced errors when applied individually, seven left the count unchanged and ten increased it. The reference-text audit found seven exact matches, two partial improvements and 17 other misses. “girtland” persisted even with its ending verified. The regression establishes token provenance. This sample showed no gain in candidate accuracy. [Candidate quality audit](candidate_quality.md).

## Paired timing

The saved old implementation, the corrected decoder, the instrumented no-branch decoder and official greedy ran on the same RTX 3090 and 16 clips. Each had three rotating, CUDA-synchronized repeats with a fresh normalization cache. The table sums per-clip median decoder time and shared encoder time. Each timed primary was checked against official greedy.

| Configuration | Encode + decode relative to official greedy |
|---|---:|
| Official greedy | 1.0000× |
| Instrumented, no branch | 1.0266× |
| Previous gap decoder | 1.0465× |
| Verified complete-word decoder | 1.0585× |

The corrected decoder took about 1.15% longer than the old one, 5.85% longer than official greedy and 3.10% longer than the instrumented baseline. Measurements exclude audio I/O, mel computation, model loading and reference scoring. The GPU was shared.

## Output and reproduction

- `candidate_policy` is `side_generated_complete_words_v1`. Displayed items have `completion = side_generated`.
- `shared_suffix_tokens` remains zero. `verified_suffix_tokens` counts a common tail observed on both paths.
- `inherited_prefix_tokens` and `side_generated_tokens` identify the two sources of candidate tokens.
- `rejoin.primary_end`, `side_end` and `boundary_token` record observed boundaries. `--boundary-rejoin` additionally restricts the initial anchor.
- `start` and `end` index primary tokens. A transcript viewer must map these to character offsets.

After preparing the original corpus and weights, run the regression and collect fresh measurements from the repository root.

```bash
python -m pytest -q
python -m scripts.run_branch_alternatives --calibration results/branch_word_completion_calibration.json --output results/word_completion_replication.jsonl --repeats 1
python -m scripts.benchmark_word_completion --output results/word_completion_timing_replication.json
python -m scripts.analyze_candidate_quality --input results/word_completion_replication.jsonl --output results/word_completion_quality_replication.json
```

The original before/after comparison used archived pre-fix traces. All clips had previously been inspected. [Decoder](../local_whisper/branch_alternatives.py), [regression tests](../tests/test_midword_splice.py), [historical implementation](../results/code_snapshots/branch_alternatives_before_word_completion.py), [paired comparison](../results/branch_word_completion_comparison.json) and [timings](../results/branch_word_completion_timing.json).
