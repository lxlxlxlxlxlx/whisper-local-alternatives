# How often is a suggested phrase correct?

On 120 clips with 3,394 normalized reference words, the original runner-up policy (p1 − p2 < 0.20) displayed 26 alternatives. Each suggestion replaces a word or phrase and may contain several tokens. The unit of analysis here is one displayed suggestion. The later complete-word decoder produced the same 26 texts and replacement spans. [Word-completion regression](word_completion_fix.md).

## Effect of applying one suggestion

Each suggestion was applied on its own. The table compares whole-clip word edit counts before and after that single change. The reference length stays fixed.

| Trigger | Suggestions | Fewer errors | Equal errors | More errors |
|---|---:|---:|---:|---:|
| p1 < 0.60 | 45 | 15 (33.3%) | 10 (22.2%) | 20 (44.4%) |
| p1 − p2 < 0.20 | 26 | 9 (34.6%) | 7 (26.9%) | 10 (38.5%) |
| p2/p1 > 0.80 | 15 | 6 (40.0%) | 3 (20.0%) | 6 (40.0%) |
| Gap < 0.3300 | 43 | 14 (32.6%) | 9 (20.9%) | 20 (46.5%) |
| Gap < 0.20, wait for a word boundary | 26 | 9 (34.6%) | 7 (26.9%) | 10 (38.5%) |

On the previously inspected 84-clip evaluation subset, 4 of 14 default suggestions helped, 4 had equal error counts and 6 hurt. On the full sample, the nine helpful suggestions together avoided 12 word edits under reference-informed selection. The greedy transcript itself had 168 errors (4.950% WER).

## Exact agreement with the reference

The audit identifies a reference phrase and unique context for each suggestion. The analysis checks coverage, verifies the span and compares phrases after Whisper's EnglishTextNormalizer. Seven suggestions matched the entire phrase (26.9%), two partially improved it (7.7%), and 17 failed to improve it (65.4%). Under the strict whole-phrase criterion, 19 of 26 suggestions missed the target (73.1%).

| Primary | Suggestion | Reference | Result |
|---|---|---|---|
| a normal | an abnormal | an abnormal | Exact |
| shuttle breeze | short breath | short of breath | Missing “of” |
| it's | we that is | we that it is (normalized) | Missing “it” |
| clock | cost | clot | Both missed |
| albumin | albumen | albumin | The primary was correct |

An assistant compared the public reference text without listening or independent adjudication. Two exact matches mainly reflect Okay/OK and Alright/All right. Oh/Ohh also depends on transcription convention. Removing those three cases post hoc left five exact matches, two partial improvements and 16 other misses.

## When the primary was already correct

A replacement region can include a neighboring deletion. For example, the suggestion `the → like the` restores a missing “like”. The audit includes that deletion and records the chosen boundary.

| Primary region | Suggestions | Exact | Partial | Other misses |
|---|---:|---:|---:|---:|
| Matches reference | 10 | 0 | 0 | 10 |
| Contains an error or omission | 16 | 7 | 2 | 7 |

Among the 16 incorrect regions with suggestions, 7/16 (43.8%) had an exact rescue and 9/16 (56.3%) improved. Across all 26 regions, retaining both options left 17 with an exact match (65.4%) and 9 without one. Errors outside suggested regions never enter these denominators.

## Primary behavior and cost

Each side path has its own cache, and the primary keeps its greedy history and scores. Earlier two-row FP16 execution changed a primary token, so the experiment used independent single-row forwards. In the original runs all 120 primary token sequences matched official greedy across three repeats per configuration. Sharing a text token does not establish equivalent model states.

Paired timing on 16 clips with fresh normalization caches put the original default branch mode at 1.046× official greedy encode-plus-decode time. This excludes loading the model, reading audio and computing the mel spectrogram. The recorded suggestions share clips, speakers and sources. Both the quality estimates and the timing apply to this pilot.

The analysis reads saved per-clip single-edit counts and recomputes phrase errors from the annotated spans. With the historical traces available locally, run `python -m scripts.analyze_candidate_quality`. [Evaluation code](../scripts/analyze_candidate_quality.py) and [reference annotations](../results/gap_candidate_reference_audit.json).
