# Which tokens fall within the probability gap?

At each greedy text-token position, the exhaustive experiment opens an independent side path for every eligible token within the probability gap. The decoder returns complete words or phrases alongside the original transcript.

## Experiment design

- The sample contains 120 clips and 3,394 normalized reference words. The primary transcript contains 3,286 word positions and 4,097 text tokens. Tokenizer word boundaries and the normalized WER denominator use different units.
- Probabilities come from the softmax over the full filtered vocabulary. The historical run considered all ordinary text tokens, excluding suppressed tokens, special tokens and EOT.
- All primary positions are eligible. Each side path continues greedily for up to 12 tokens without further branching.
- A shared token must pass complete-word verification. Incomplete or unaligned branches remain in the diagnostics.
- The decoder first saves the relevant greedy prefix caches, then runs each side path independently from its own primary prefix. Sibling paths cannot block later forks.
- The largest fully decoded gap was 0.135. Smaller gaps select exact subsets because the primary stays fixed and the experiment imposes no fork-site budget. Two clips were independently decoded at three smaller gaps.
- Prior probability traces and compute cost determined the sweep before scoring. At gaps 0.15, 0.20 and 0.30 the study counted eligible seeds only.

## Coverage and agreement with the reference

**Word coverage** counts each primary word touched by a displayed candidate once. Region and candidate counts are reported separately because one region can have many suggestions.

Overlapping replacement spans at the largest gap define fixed, disjoint regions for all gaps. Each candidate is scored independently with the unchanged primary words in the rest of its region. No edits from different branches are combined.

The audit compares each region to an annotated reference span after EnglishTextNormalizer normalization. A means the primary matches, B means only an alternative matches, and C means neither matches. Partial improvements count in C.

| Gap | Covered primary words | Regions | Candidates | A | B | C |
|---|---:|---:|---:|---:|---:|---:|
| 0.01 | 2/3286 (0.06%) | 1 | 1 | 0 | 0 | 1 |
| 0.02 | 4/3286 (0.12%) | 3 | 3 | 1 | 0 | 2 |
| 0.05 | 14/3286 (0.43%) | 12 | 12 | 6 | 2 | 4 |
| 0.1 | 23/3286 (0.70%) | 20 | 23 | 7 | 6 | 7 |
| 0.125 | 34/3286 (1.03%) | 27 | 40 | 8 | 7 | 12 |
| 0.135 | 35/3286 (1.07%) | 28 | 55 | 9 | 8 | 11 |

| Gap | Primary correct / regions | Rescue among incorrect regions | Exact candidates / candidates | Clips with candidates |
|---|---:|---:|---:|---:|
| 0.01 | 0.00% | 0/1 (0.00%) | 0/1 (0.00%) | 1/120 (0.83%) |
| 0.02 | 33.33% | 0/2 (0.00%) | 0/3 (0.00%) | 3/120 (2.50%) |
| 0.05 | 50.00% | 2/6 (33.33%) | 2/12 (16.67%) | 10/120 (8.33%) |
| 0.1 | 35.00% | 6/13 (46.15%) | 6/23 (26.09%) | 18/120 (15.00%) |
| 0.125 | 29.63% | 7/19 (36.84%) | 7/40 (17.50%) | 24/120 (20.00%) |
| 0.135 | 32.14% | 8/19 (42.11%) | 8/55 (14.55%) | 25/120 (20.83%) |

At gap 0.135, the primary matched in 9 of 28 regions. A candidate recovered 8 of the 19 incorrect regions (42.11%). Eight of 55 candidates matched exactly (14.55%). Two of the 11 remaining regions showed partial improvement.

These rates cover regions with a displayed candidate. Errors elsewhere are outside the denominator. The greedy transcript contained 168 errors (4.950% WER).

## Contribution beyond the runner-up

Keeping only candidate_rank=2 from the same branch pool isolates the effect of adding lower-ranked seeds under identical fork-site rules.

| Gap | Runner-up candidates | All candidates | Runner-up rescues | All rescues | Additional rescues |
|---|---:|---:|---:|---:|---:|
| 0.01 | 1 | 1 | 0 | 0 | 0 |
| 0.02 | 3 | 3 | 0 | 0 | 0 |
| 0.05 | 12 | 12 | 2 | 2 | 0 |
| 0.1 | 19 | 23 | 6 | 6 | 0 |
| 0.125 | 24 | 40 | 7 | 7 | 0 |
| 0.135 | 25 | 55 | 7 | 8 | 1 |

The only additional exact match occurred on development clip lesson_1_029. The primary produced `epidemis`, the runner-up `epidermis`, and the third token led to the reference `epididymis`. Its probability gap was 0.12838693.

A single region in libri_other_4852-28319-0011 produced 23 alternatives. The closest, `but close by`, retained an extra word relative to `close by`. Wider branching still depends on the primary prefix and on greedy continuation after the fork.

## Growth in branch count

| Gap | Fork sites | Branches | Maximum width | Sites admitting the full text vocabulary | Decoded |
|---|---:|---:|---:|---:|---|
| 0.01 | 7 | 7 | 1 | 0 | Yes |
| 0.02 | 12 | 12 | 1 | 0 | Yes |
| 0.05 | 42 | 42 | 1 | 0 | Yes |
| 0.1 | 80 | 87 | 3 | 0 | Yes |
| 0.125 | 96 | 119 | 13 | 0 | Yes |
| 0.135 | 99 | 143 | 32 | 0 | Yes |
| 0.15 | 107 | 50,299 | 50,174 | 1 | Seed counts only |
| 0.2 | 130 | 150,672 | 50,174 | 3 | Seed counts only |
| 0.3 | 201 | 351,469 | 50,174 | 7 | Seed counts only |

When the top probability falls below the gap, even very unlikely text tokens qualify. The minimum top probability was about 0.1377. At gap 0.15 one site admitted 50,174 branches, and at 0.20 three did.

## Compute cost and verification

| Gap | Additional single-token decoder calls |
|---|---:|
| 0.01 | 9 |
| 0.02 | 20 |
| 0.05 | 77 |
| 0.1 | 161 |
| 0.125 | 217 |
| 0.135 | 252 |

Calls can be summed exactly across independent branches. Wall-clock timing at the largest gap included threshold profiling. This sweep did not measure paired latency at each gap.

The historical suite passed 42 tests. Across 120 clips the primary matched official greedy token for token. The audit verified side-token provenance for 55 displayed candidates. Across two clips, all 6 independent reruns reproduced the paths and candidate tokens from filtering the largest pool.

The 84-clip evaluation subset had already been inspected. Its exploratory results follow.

| Gap | Regions | Primary correct | Alternative rescue | Neither | Additional rescues beyond runner-up |
|---|---:|---:|---:|---:|---:|
| 0.01 | 0 | 0 | 0 | 0 | 0 |
| 0.02 | 2 | 1 | 0 | 1 | 0 |
| 0.05 | 5 | 4 | 0 | 1 | 0 |
| 0.1 | 10 | 4 | 3 | 3 | 0 |
| 0.125 | 14 | 5 | 4 | 5 | 0 |
| 0.135 | 15 | 6 | 4 | 5 | 0 |

The evaluation subset yielded zero additional exact matches beyond the runner-up. The sole gain from wider search was on development data.

An assistant reviewed the public reference text without listening or independent adjudication. A script checked the selected spans and unique contexts for 28 regions. Two of eight rescues at gap 0.135 mainly reflect OK/Okay or All right/Alright. After excluding four form-sensitive regions, A/B/C were 9/6/9. A region may include a neighboring deletion, as in `the` to `like the`.

## Running the experiment

The CLI defaults to gap 0.10 and a width of two. Add `--max-branches-per-site 0` for exhaustive selection. The historical batch runner defaults to unlimited width. Neither decoder uses a reference as input.

~~~bash
.venv/bin/python scripts/transcribe_alternatives.py recording.wav --mode branch-all --gap-threshold 0.10 --output all_candidates.json
.venv/bin/python scripts/run_all_gap.py --output results/all_gap.jsonl
.venv/bin/python scripts/analyze_all_gap.py --require-audit
.venv/bin/python scripts/verify_all_gap.py
.venv/bin/python -m pytest -q
~~~

The site budget used by the single-branch mode does not apply here. The separate per-clip guard defaults to 10,000 branches after the width cap. Exceeding it aborts the clip. Set `--all-branch-limit 0` to disable it. The historical experiment stayed below the guard.

- [Decoder implementation](../local_whisper/multi_branch.py)
- The runner generates per-clip traces and metadata locally.
- [Aggregate statistics](../results/all_gap_summary.json) and [CSV](../results/all_gap_summary.csv)
- Analysis writes local region records and a per-candidate CSV.
- [Annotated reference spans](../results/all_gap_reference_audit.json)
- [Independent verification](../results/all_gap_verification.json)
