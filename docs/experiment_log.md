# Experiment log

- Main word experiment: width 4, <=3 low-confidence words, 12-token candidate
  search, lookahead 0/1/3. Initial protocol setting; 120 clips.
- Inline experiment: top-3 token forks and four greedy successor tokens, <=3
  forks. Follow-up after main pilot; 120 clips, three repeats.
- Matched speed study: official greedy, custom no-fork greedy, custom fork decoder;
  24 hash-selected clips and seven rotating-order repetitions.
- Noise probe: 12 independently selected source clips, three corruptions each.
- Phrase-left: <=2 two-word windows ending at an uncertain word, one/two-word
  candidate lengths. Follow-up after observed split/merge errors.
- Phrase-right: windows starting at uncertainty and optional EOT anchoring.
  Changes both factors, so effects are not causally separable.
- Post-hoc clinical/affix audit: evaluation only, never candidate input.
- Confidence labels were corrected to align complete normalized text before
  mapping to lexical units; raw saved traces are retained. Aggregate summaries
  recompute labels with the corrected metric. Do not use the archived words.error
  fields from main.jsonl as the final analysis labels.
- Final guards reject empty/over-30-second input instead of silently truncating.
  Optional phrase/EOT parameters default to the original word algorithm.
- Model.half() initially failed because OpenAI LayerNorm requires FP32 parameters.
  Final runtime uses half matrix weights and float LayerNorm, consistently for
  greedy, beam and custom decoders.
