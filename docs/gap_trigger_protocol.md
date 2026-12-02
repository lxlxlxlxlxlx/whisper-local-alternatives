# Gap-triggered, alternative-only branching (2026-11-05)

The user clarified the objective after the initial gap-trigger proposal:
keep the original greedy primary path; side branches only record word alternatives.
Once a side branch reaches a matching token, discard it and continue the primary.
Do not rank the side path against the primary or change the transcript.

## Implementation under test

- Branch on close probabilities of the top TWO eligible ordinary text tokens.
  Keep probabilities normalized over the entire filtered vocabulary.
- Triggers: p1<0.60 (control), p1-p2<0.20 (gap), p2/p1>0.80 (relative closeness),
  and a gap threshold calibrated on development greedy token opportunities to
  match the absolute-trigger rate. Calibration reads no reference/correctness.
- Maximum three side branches per clip and 12 tokens per side path.
- Keep the primary decoder batch size at one, with a disposable separate side
  cache. The original two-row batching attempt failed exact primary equivalence
  on the first clip (an extra comma), so it was stopped before measurements.
  Primary and side forwards now alternate using saved prefix caches. Textual
  rejoining discards the side cache, without switching the primary path.
- By default one matching token is sufficient; allow a maximum offset of four
  tokens. Matching may happen at different token counts.
- Record complete words/phrases using the common primary suffix. If the match
  is inside a word, explicitly mark/count borrowed suffix tokens. Do not claim
  those tokens were independently generated on the terminated branch.
- A conservative comparison only stops at matching whitespace/punctuation/EOT
  boundary tokens. Report censoring, invalid/normalization-equivalent candidates,
  and surface-form artifacts.
- EOT as overall winner ends the primary. EOT is not an initial word alternative.
  Unanchored/truncated side paths are diagnostics, not displayed alternatives.

## Measurements

Primary text must match official greedy token-for-token for every tested clip.
No automatic accuracy improvement is expected or claimed: WER should be invariant.
Measure alternative coverage, independently reference-chosen oracle potential,
medical-term availability, branch lengths, rejoin rates, extra decoder rows,
and synchronized total latency including candidate construction.

Use the existing 120 clips and fixed dev/eval assignment (36/84). The corpus has
already been inspected: this remains a controlled exploratory follow-up.
Run three-repeat rotated-order timing with a custom no-branch baseline and
compare all triggers with identical machinery. Reference-based oracle choice
happens only after inference. No vocabulary or reference enters generation.

Rate matching uses DEV eligible token opportunities; live branching skips
opportunities while a side path is active. Report realized fork counts rather
than claiming exactly equal work. Also inspect existing noise variants separately.

## Interpretation

p2<=1-p1 implies p1-p2>=2*p1-1. Gap<0.20 therefore implies p1<0.60;
the gap condition can focus the old trigger set. Absolute gap can also flag a
flat distribution, so log p1,p2 and top-two mass.
Textual rejoining is a heuristic splice, not exact equality of transformer states.
No state equivalence is needed to preserve the primary and terminate the side.
