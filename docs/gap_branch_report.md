# Runner-up branches triggered by a probability gap

The original single-branch experiment kept the primary on its greedy path. A side path supplied a local suggestion when the paths reached a shared text token. The current decoder additionally verifies complete words. See the [word-completion study](word_completion_fix.md).

## Historical algorithm

1. Read the top two ordinary text-token probabilities, p1 and p2, from the full filtered distribution.
2. When p1 − p2 < 0.20, start a side path with the runner-up. The primary takes the highest-probability token.
3. Continue both paths greedily. A single common token could anchor the splice with an offset of up to four tokens.
4. Discard the side cache after recording the event. Allow three forks per clip and 12 tokens per side.
5. The historical renderer borrowed the remaining primary suffix at a within-word rejoin and recorded its length in shared_suffix_tokens.
6. Unaligned, truncated, invalid, punctuation-only and normalization-equivalent events remain diagnostics.

For p1/p2 of 0.55/0.10, the original p1 < 0.60 rule fires while the gap rule stays closed. At 0.45/0.44 both fire. Even 0.10/0.02 has a small absolute gap. The experiment also tested a probability ratio.

## Verification and coverage

120 original clips and 3,394 reference words were decoded three times per configuration. Every primary matched official greedy token for token. **The primary had 168 errors at 4.950% WER.**

The reference-informed oracle selects helpful, nonoverlapping suggestions. It measures the potential coverage of the candidate pool.

| Trigger | Forks | Suggestions | Oracle errors | Word errors avoided by oracle |
|---|---:|---:|---:|---:|
| p1 < 0.60 | 167 | 45 | 150 | 18 |
| p1−p2 < 0.20 | 114 | 26 | 156 | 12 |
| p2/p1 > 0.80 | 66 | 15 | 160 | 8 |
| gap < 0.3300 (matched development opportunities) | 170 | 43 | 151 | 17 |
| gap < 0.20, wait for a word boundary | 113 | 26 | 156 | 12 |

With gap < 0.20, branches averaged **2.56 tokens** including the seed, with median **2** and p95 **4**. **97.4%** of branches found an anchor. 5 suggestions borrowed a primary suffix.

On the previously inspected 84-clip evaluation subset the primary made 107 errors and the default gap oracle made 101 errors. The follow-up is exploratory.

A threshold of 0.330003 matched the historical trigger's 94 development opportunities using only probability traces from 36 clips. Active branches suppress nested forks, so equal opportunity counts can still yield different fork counts.

## Numerical behavior and timing

A two-row FP16 implementation produced an extra comma on the first clip even when retaining only the primary row. Changing batch size at a fixed prefix produced a maximum observed logit difference of 0.0078125. The single-step probe did not flip the argmax, but full decoding reproduced the change. The final implementation alternated independent single-row forwards. Token equality was checked on actual outputs.

Timing used 16 fixed clips, three rotating runs and a fresh normalization cache for each measurement. CUDA-synchronized times include candidate construction and exclude audio reading, mel computation, model loading and reference scoring.

| Configuration | Encode + decode / instrumented no-branch | Encode + decode / official greedy |
|---|---:|---:|
| no_branch | 1.000× | 1.024× |
| gap_020 | 1.022× | 1.046× |
| gap_rate_matched | 1.034× | 1.058× |

Across all 120 clips, default gap encode + decode took 1.025× the instrumented no-branch time with an additional 178 single-token decoder calls on a shared RTX 3090.

## Medical terminology and noise

The reference-selected candidate pool retained or recovered 95/100 occurrences in a post-hoc medical audit. The primary matched 95/100. The glossary was used only for evaluation.

| Noise condition (12 clips each) | Primary errors | Gap forks | Oracle errors |
|---|---:|---:|---:|
| global10 | 30 | 12 | 28 |
| global0 | 69 | 25 | 64 |
| local0 | 19 | 10 | 18 |

The 36 corruptions used 12 source clips and one run per configuration. Conditions are paired by source.

## Interpretation

- The primary transcript and suggestions can be displayed separately for review.
- Tighter gaps saved computation and reduced suggestions, including useful ones.
- Single-token anchors can misalign repeated words. Options include requiring two matching tokens or a word boundary.
- Within-word triggers can reach multi-token terms. Rank-three seeds and paths requiring several nongreedy choices lie outside this mode.
- Candidate coverage, harmful suggestions and review time need separate evaluation.

## Usage

~~~bash
.venv/bin/python scripts/transcribe_alternatives.py recording.wav --mode branch --gap-threshold 0.20 --output alternatives.json
~~~

The output contains primary text and a list of alternatives. Each start/end pair indexes primary tokens.

[Implementation](../local_whisper/branch_alternatives.py), [aggregate results](../results/branch_summary.json), [quality audit](candidate_quality.md) and [paired timing](../results/branch_fresh_timing.json).
The [protocol](gap_trigger_protocol.md) records the design. The historical suite passed 18 tests covering path priority, early stopping, cache restoration, multi-token completion, boundaries and tied probabilities.

## Candidate quality and the within-word splice

Nine of the 26 suggestions reduced word errors, seven had no net effect and ten increased errors. Seven matched the full reference phrase and two partially improved it. Keeping both the primary and the suggestion gave an exact match in 17 regions. See the [candidate audit](candidate_quality.md).

A synthetic regression exposed a splice error. The paths in + ter + national and but + ter + fly can meet at ter. Borrowing the primary ending then yields butternational. Requiring a word-initial anchor also fails for some insertions. The [complete-word fix](word_completion_fix.md) verifies the ending independently and the [regression tests](../tests/test_midword_splice.py) cover both cases.
