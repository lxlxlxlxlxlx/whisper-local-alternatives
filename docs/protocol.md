# Whisper Turbo local-alternative experiment protocol

Written before inspecting model outputs, 2026-11-05.

## Falsifiable hypotheses

1. Local uncertainty: after a word with min-token probability <0.60, do two
   consecutive words reach >=0.80 within three words? Report recovery distribution,
   unrecovered/right-censored cases, and a within-utterance shuffled control.
2. Textual convergence: do alternative continuations share two normalized words
   within a bounded horizon? Matching text does not imply equal decoder states.
3. Coverage: do completed alternatives improve oracle WER? Report actual selected
   WER separately. References must never enter generation or ranking.
4. Lookahead: compare zero, one and three subsequent predicted words for candidate
   scoring. High-confidence predicted context can itself be wrong.
5. Speed: compare greedy, beam 5 and selective decoding with the same precision,
   filters, audio features and limits. Use GPU-synchronized time and warmup.

## Initial settings

English Turbo FP16; no timestamps, prompts or temperature fallback; <=30-second
clips and max 224 generated tokens. Bounded width 4; max three trigger regions per
clip and 12 continuation tokens per branch initially. Keep greedy in the pool.
Complete multi-token words; guard boundaries; keep branch-specific caches.
Treat local search and second-pass rescoring as distinct prototypes.

## Evaluation

Select public licensed medical speech and general-speech controls deterministically
before decoding. Label any synthetic or noise-corrupted conditions. Track
speaker/consultation grouping. Inference vocabulary must not use test references.

Measure WER (S/D/I), medical-term recall and false additions using a fixed list,
confidence error-detection precision/recall (including the limitation on deletions),
run lengths, recovery, convergence, oracle coverage, gains/regressions, encoder
and decoder times, real-time factor and branch work. Bootstrap by speaker or
consultation when possible.

Do not label exploratory tuning as held-out results. Record package/model
versions, settings, seeds, failed approaches and compute limitations. Small pilot
results do not establish population behavior.
