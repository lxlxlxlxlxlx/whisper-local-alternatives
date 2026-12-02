# Whisper Turbo local alternatives: measured results


> This report covers the original selection and rescoring study. The [runner-up branch study](gap_branch_report.md) evaluates suggestions alongside a fixed greedy transcript.

Study date: 2026-11-05. Model: official Whisper large-v3-turbo. Machine:
RTX 3090, PyTorch 2.10.0+cu128, Python 3.12.3, openai-whisper 20250625.

**Uncertainty was usually short and later text often agreed, but this did not
translate into reliable automatic correction.** A bounded word-candidate pool
contained useful corrections; Whisper's own future-context scores usually
preserved the original choice. A small inline decoder preserved observed
speed, but its accuracy gain was inconclusive. These findings support a
candidate/review workflow more strongly than automatic replacement.

The code, original observations, metadata, figures and reproducible scripts are
included in this workspace. This is a completed exploratory pilot, not a claim
of general clinical performance or a production decoder.

## 1. What was tested

The main sample has 120 public clips, 20.98 minutes and 3,394 normalized reference
words: 48 PriMock57 consultation clips, 24 medical lesson clips, and 24 each from
LibriSpeech test-clean/test-other. There are 33 grouping units but only one
medical-lesson presenter. A fixed evaluation slice has 84 clips and 2,276 words.

Data selection occurred before decoding. Initial low/high thresholds and search
budgets were recorded in [protocol.md](protocol.md). Later inline and phrase
variants were exploratory follow-ups, not independently validated methods.
[Data provenance and limitations](data.md) covers licensing, selection,
normalization, grouping and the post-hoc terminology audit.

All methods use the same model, English transcription prefix, suppression rules,
FP16 matrix operations with FP32 LayerNorm, and cached 30-second audio features.
No timestamps, prompts, VAD, language detection, fallback sampling or cross-clip
context. Maximum 224 generated tokens; no original clip hit that cap.

The exact checkpoint dimensions are 32 encoder layers / four decoder layers,
width 1280, 20 heads, 128 mel channels and a 448-token text context. Turbo is a
pruned/fine-tuned large-v3 according to its
[official model card](https://huggingface.co/openai/whisper-large-v3-turbo).
See [literature.md](literature.md) for implementation analysis and prior work,
including [Min Lookahead for Whisper](https://arxiv.org/abs/2309.10299).

## 2. Locality: descriptive support, weak evidence of a special mechanism

Word confidence is the minimum **filtered** next-token probability across the
word's tokens. Punctuation is excluded. The raw probability is also logged.
This is an uncertainty heuristic, not a calibrated probability of correctness.

Low confidence means <0.60. Recovery means two consecutive words each >=0.80.
Distance is counted from the last word of a low-confidence run to the first
word of that recovery pair. Recovery-within-three needs four subsequent words
to be fully observable; shorter tails are not counted as failures.

| Measurement | Result |
|---|---:|
| Low-confidence lexical units | 140 / 3,286 = 4.26% |
| Low-confidence runs | 125 |
| One-word runs | 112 / 125 = 89.6% |
| Runs of at most three words | 125 / 125 |
| Recovery observed before clip end | 116 / 125 |
| Recovery within three words, adequate follow-up | 108 / 112 = 96.4% |
| Recovery within three, all-run lower bound | 113 / 125 = 90.4% |
| Median distance among observed recoveries | One word |

A within-utterance shuffle control matters: retaining the same confidence values
and permuting their order yields **94.9%** average recovery within three words
(95% shuffle interval 90.7–98.2%). Observed 96.4% lies inside that interval.
High-confidence words are common, so quick recovery is expected even without
a special recovery mechanism. Observed singleton runs are actually less common
than the shuffled mean of 94.4%, suggesting modest clustering of uncertainty.

These results establish that short windows are common in this sample; they
do not establish that all errors are local, that the region is correctly located,
or that confidence recovery validates an earlier decision.

## 3. Confidence detects some errors and misses others

Minimum probability achieved lexical error-detection AUROC 0.877. Entropy was
0.881; geometric mean 0.875; first-token probability 0.867. Differences this
small are not established as meaningful by this sample.

At threshold 0.60, flags have 31.4% precision and capture 43.6% of lexical units
labeled erroneous. **36.6% of erroneous lexical units have confidence >=0.80.**
Greedy also made 66 deletions, which have no emitted word to flag. Lexical-unit
labels and normalized WER tokens use different units; their counts must not be
added as though they were interchangeable.

| Threshold | Fraction of words flagged | Error precision | Lexical error recall |
|---|---:|---:|---:|
| 0.40 | 0.94% | 64.5% | 19.8% |
| 0.50 | 2.04% | 50.7% | 33.7% |
| 0.60 | 4.26% | 31.4% | 43.6% |
| 0.80 | 10.19% | 19.1% | 63.4% |

This argues for budgeted selective work, with an explicit recall ceiling.
Calibration and deletion/coverage detection remain separate problems.

## 4. Alternatives often converge textually, never exactly in state

The word prototype explored 127 regions, yielding 380 non-baseline candidates.
Each branch was allowed 12 continuation tokens, and compared against the
greedy suffix within the first eight normalized words.

- Two consecutive matching words: 347/380 = **91.3%**.
- Three matching words: **87.1%** of all branches.
- Four matching words: **83.7%** of all branches.
- Some branches are too short for a match before the clip/horizon ends.
  Among branches with enough words, two-word agreement is 98.6%, but that
  favorable denominator excludes short/end-of-transcript cases.

This is a bounded textual rejoining statistic, not a proof the paths stay
identical afterward. The first continuation is constrained to a word boundary
because the candidate is explicitly a completed word. No acoustic-time
alignment or chance-match correction is imposed; common word sequences can
inflate agreement.

After teacher-forcing the same three predicted context words, 331/341 candidate
branches share the greedy next-token argmax (**97.1%**). Median Jensen–Shannon
divergence is 0.000441 nats. However, **all 341 distributions differ above 1e-8**.
The transformer retains the changed prefix in its KV cache.

Implementation consequence: share the prefix, batch branches, and retain the
selected branch's cache. Do not splice the baseline cache onto an alternative
just because later words match. Our tests compare branching against uncached
full-prefix evaluation and verify the two diverged states remain distinct.

## 5. Accuracy and latency

Main WER uses corpus error counts divided by 3,394 words.

| Method | Errors | WER | Encoder + decoder time / greedy |
|---|---:|---:|---:|
| Official greedy | 168 | **4.950%** | 1.000× |
| Official beam 5 | 172 | 5.068% | 1.895× |
| Complete-word pool, 0 following words | 168 | 4.950% | — |
| Complete-word pool, 1 following word | 168 | 4.950% | — |
| Complete-word pool, 3 following words | 168 | 4.950% | 1.275× for the entire scoring bundle |
| Inline top-3 fork + four-token rollout | 167 | 4.920% | 0.985× in the main paired run |
| Word-pool oracle, references choose candidates | 144 | **4.243%** | Not deployable |

The oracle fixes 24 net word errors across 20 clips: a 14.3% relative WER
opportunity in this pool, **not an achieved correction gain**. The 95% clustered
bootstrap interval for that oracle WER difference is −1.154 to −0.413 percentage
points. Oracle selection explicitly uses references and is isolated from
generation/ranking.

The original word-rescoring variants made only punctuation/casing-equivalent
changes under normalization. The future context usually did not overturn
candidate priors. The inline method improved three clips and worsened two.
Its net difference is −0.029 percentage points, with clustered 95% interval
**−0.390 to +0.171**. One improvement was a surface-form distinction
("Alright" versus "All right"). There is no persuasive accuracy gain.

On the fixed 84-clip evaluation slice: greedy and inline both make 107 errors
(**4.701%**); beam makes 111 (**4.877%**); local word selection also makes 107.
The word-pool oracle makes 93 (**4.086%**). Because later methods were designed
after seeing the pilot, this slice does not independently validate those changes.

### Fair interpretation of speed

Main synchronized GPU measurements, with resident weights and one shared encoder:

- Greedy encoder + decoder: 24.61 seconds for 1,258.62 seconds of audio,
  **RTF 0.0196**. Median clip 177 ms, p95 373 ms.
- Beam 5: RTF 0.0371, median clip 328 ms, p95 757 ms.
- Full word-alternative scoring bundle: RTF 0.0249, median 231 ms, p95 489 ms.
- Trace instrumentation itself adds about 9.3% decoder time.
- Main word-pool overhead: +36.9% decoder time or +27.5% encoder + decoder time.
- Peak allocated CUDA memory observed in the main run: about **4.59 GiB**.

Audio loading, FFmpeg, mel preprocessing, model loading, JSON serialization and
diagnostic free continuations are excluded from these inference numbers.
The free-continuation diagnostics took an additional 18.84 seconds. Main greedy
has two repeats; beam and local bundle one. These are not complete service latency
benchmarks or optimized-backend comparisons.

A separate 24-clip timing study rotates method order and uses seven paired
repeats. Inline / official-greedy decoder time is 0.989×. More fairly, inline /
the **same custom decoder with branching disabled** is **0.999×**, paired
clip-bootstrap interval **0.992–1.007×**. This is evidence of no measurable
overhead at this operating point, not evidence that branching is intrinsically
faster. Fused batch work, less Python bookkeeping, fixed branch budgets and
shorter paths can offset added arithmetic. Other GPUs/backends may behave
differently; no theoretical speedup is claimed.

## 6. Medical terminology

The prewritten broad glossary had just 20 reference occurrences, all correct
under greedy. It was insufficient to assess medical gains. An explicitly
post-hoc, evaluation-only audit identified 100 clinical/anatomical term
occurrences and 56 instructional affix occurrences. Those lists were never
passed into inference.

| Method | Clinical terms recalled / 100 | Affixes recalled / 56 |
|---|---:|---:|
| Greedy | 95 | 45 |
| Beam 5 | 95 | 45 |
| Word alternatives + three-word score | 95 | 45 |
| Inline fork | 95 | 44 |
| Word-pool WER oracle | 98 | 47 |

One false clinical-term addition remains in each reported main method.
These are phrase-count diagnostics, not an independently annotated clinical
term-error benchmark.

Examples reveal the two bottlenecks:

- **sclerodermal → scleroderma:** the correct multi-token candidate is in the
  word pool, but the original score is −1.073 versus −1.201 for the correction.
  The term is at clip end, leaving no later lexical context.
- **epidemis → epididymis** and **belenitis → balanitis:** the word pool can
  repair the reference terms under oracle selection but automatic selection does not.
- **inhaler → in here:** requires changing the number of words; a one-word edit
  cannot fully represent the correction.
- **rhinorrhagia → rhinoragia:** a rare spelling may be absent or under-ranked
  despite plausible subword alternatives.

Confidence recovery alone cannot settle clinically meaningful variants.
The sample contains too few independent rare-term errors to support a medical
performance claim.

## 7. Variable-length phrases: exploratory follow-up

A second prototype replaces a two-word region with one- or two-word candidates,
up to two regions per clip. It keeps up to three alternatives per candidate
length, caps each search at 12 tokens, and scores a common predicted suffix.

| Variant | H0 WER | H1 WER | H3 WER | Pool oracle WER |
|---|---:|---:|---:|---:|
| Two-word window ending at uncertainty | 7.160% | 4.979% | 4.979% | 4.037% |
| Window starting at uncertainty, terminal EOT anchor | 7.484% | 4.979% | 4.920% | 4.184% |

**Zero-context variable-length scoring is a failed approach.** It compares
probabilities of unequal spans and strongly favors shorter replacements.
Adding a shared following word largely removes the deletion bias. The second
variant also scores punctuation and EOT when the common suffix reaches clip end.
Its H3 result fixes one error, improves clinical term recall to 96/100, and costs
**1.388×** greedy encoder + decoder time. It is not a compelling speed/accuracy
tradeoff.

Changing the region's direction matters: the first variant chose "this in";
the second chose "in here" and generated **"inhaler"** and **"inhaler. Yeah"**.
The correct phrase is now representable, but the model still selects the
original. This distinguishes candidate-boundary failure from score failure.

Phrase windows, anchoring and lexical scoring were revised after observing
failures, so these are explicitly exploratory results. They change more than
one factor and do not isolate the causal effect of EOT anchoring. No parameter
sweep is presented as a validated optimum.

## 8. Noise: recovery is not correctness

Three deterministic corruptions of 12 fixed originals, 318 reference words per
condition:

| Condition | Greedy errors / WER | Beam errors | H3 word-local errors | Word-pool oracle errors |
|---|---:|---:|---:|---:|
| Matched original | 15 / 4.72% | 14 | 15 | 15 |
| Whole-clip Gaussian, 10 dB | 30 / 9.43% | 29 | 30 | 26 |
| Whole-clip Gaussian, 0 dB | 69 / 21.70% | 68 | 69 | 64 |
| Central one-second burst, 0 dB whole-clip RMS basis | 19 / 5.97% | 21 | 19 | 19 |

At global 0 dB, 23/25 eligible uncertain regions still recover within three words
(**92%**), even though WER rises to 21.70%. There are 31 deletions. Rapid
confidence recovery therefore does not indicate transcription recovery.

Future context can reinforce the wrong path. In one noisy clip, a zero-context
phrase changed "closed" to the correct "both"; scoring subsequent incorrect
context restored "closed". H0 makes 67 total errors at 0 dB while H3 makes 69.
Another H0 WER improvement produces awkward text, illustrating that a one-error
WER reduction need not correspond to a meaningful clinical correction.

The noise study is tiny and artificial. It is a controlled failure probe, not
an estimate of performance in real clinical noise.

## 9. Recommendations

1. **Retain greedy as the default.** The pilot does not justify replacing it with
   global beam search or unconditional local score-based corrections.
2. **Expose bounded, complete alternatives for review.** The word pool has real
   oracle coverage at lower overhead than beam 5. Include the original, confidence,
   candidate scores and audio context; do not label softmax as calibrated correctness.
3. **Separate fast detection from expensive evidence gathering.** The inline
   prototype demonstrates that sparse batched branching can stay near greedy
   latency. Keep strict fork/work budgets and branch-specific caches.
4. **Improve selection and region definition before widening search.**
   Use independently supplied medical vocabulary, acoustic alignment and
   phonetic candidates to address word splits/rare terms; rank with common
   acoustic endpoints and appropriate length/EOT treatment. Evaluate any
   vocabulary bonus against false additions and common-word regressions.
5. **Add complementary signals for confident errors and deletions.**
   Candidates cannot repair a term that never triggers or falls outside the
   region. Investigate learned calibration, coverage/alignment evidence and
   occasional model disagreement, keeping their cost separate.
6. **Require a larger independent medical test before automatic edits.**
   Include multiple clinicians/accents, drug/dose/negation cases, spontaneous
   speech, natural noise and adjudicated phrase boundaries. Predeclare an
   accuracy target and a latency budget, e.g. <=10% overhead on the target
   runtime, then evaluate without tuning on that test set.

For deployment, [CTranslate2's Whisper API](https://opennmt.net/CTranslate2/python/ctranslate2.models.Whisper.html)
can reuse encoded features and return N-best/log probabilities, but its inspected
Python interface does not expose arbitrary mid-decode cache forks. A fast
production port would require backend work; the current PyTorch measurements
cannot be advertised as faster-whisper performance.

## 10. Verification and artifacts

Ten tests pass, covering lexical grouping, shifted convergence, right censoring,
deletions, term boundaries, edit offsets, number normalization, cache isolation,
and cached-versus-full teacher-forced scores with/without EOT anchoring.
Instrumented greedy matched upstream greedy token-for-token on all experiment
clips; branch-disabled inline matched greedy in the smoke and matched timing
checks. No reference text is accepted by the decoder APIs or reference-free CLI.

The main figure is [results/main_overview.png](../results/main_overview.png).
Machine-readable outputs include [main_summary.json](../results/main_summary.json),
[main_table.csv](../results/main_table.csv),
[medical_audit.json](../results/medical_audit.json),
[noise_summary.json](../results/noise_summary.json),
[matched_timing.json](../results/matched_timing.json) and the complete JSONL
traces. Corrected full-normalization word error labels are exported to
the local file `results/word_labels_corrected.jsonl`; archived
main.jsonl labels predate that metric correction. See [README.md](../README.md) for commands.

Limitations remain: short English clips, small clinical error counts, one lesson
speaker, imperfect references/boundaries, no realistic long-form pipeline,
heuristic confidence, no externally validated correction scorer, and
research-oriented memory-heavy prefix snapshots. Preserving these limitations
is part of the result.
