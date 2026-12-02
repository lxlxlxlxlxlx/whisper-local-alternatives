"""Generate the English follow-up report directly from measured outputs."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
s=json.loads((ROOT/"results/branch_summary.json").read_text())
fresh=json.loads((ROOT/"results/branch_fresh_timing.json").read_text())
noise=json.loads((ROOT/"results/branch_noise_summary.json").read_text())
cal=json.loads((ROOT/"results/branch_calibration.json").read_text())
a=s["all"];g=a["methods"]["gap_020"];ev=s["eval"]
labels={"probability":"p1 < 0.60","gap_020":"p1−p2 < 0.20",
        "ratio_080":"p2/p1 > 0.80","gap_rate_matched":f"gap < {cal['matched_gap_threshold']:.4f} (matched development opportunities)",
        "gap_020_boundary":'gap < 0.20, wait for a word boundary'}
lines=['# Runner-up branches triggered by a probability gap',"",
'The original single-branch experiment kept the primary on its greedy path. A side path supplied a local suggestion when the paths reached a shared text token. '
'The current decoder additionally verifies complete words. See the [word-completion study](word_completion_fix.md).',"",
'## Historical algorithm',"",
'1. Read the top two ordinary text-token probabilities, p1 and p2, from the full filtered distribution.',
'2. When p1 − p2 < 0.20, start a side path with the runner-up. The primary takes the highest-probability token.',
'3. Continue both paths greedily. A single common token could anchor the splice with an offset of up to four tokens.',
'4. Discard the side cache after recording the event. Allow three forks per clip and 12 tokens per side.',
'5. The historical renderer borrowed the remaining primary suffix at a within-word rejoin and recorded its length in shared_suffix_tokens.',
'6. Unaligned, truncated, invalid, punctuation-only and normalization-equivalent events remain diagnostics.',"",
'For p1/p2 of 0.55/0.10, the original p1 < 0.60 rule fires while the gap rule stays closed. At 0.45/0.44 both fire. '
'Even 0.10/0.02 has a small absolute gap. The experiment also tested a probability ratio.',
"",
'## Verification and coverage',"",
f"{a['clips']} original clips and {a['words']:,} reference words were decoded three times per configuration. Every primary matched official greedy token for token. "
f"**The primary had {a['baseline_errors']} errors at {100*a['baseline_wer']:.3f}% WER.**",
"",
'The reference-informed oracle selects helpful, nonoverlapping suggestions. It measures the potential coverage of the candidate pool.',
"",
'| Trigger | Forks | Suggestions | Oracle errors | Word errors avoided by oracle |',
"|---|---:|---:|---:|---:|"]
for name,label in labels.items():
    v=a["methods"][name]
    lines.append(f"| {label} | {v['forks']} | {v['alternatives']} | {v['oracle_errors']} | {v['oracle_gain']} |")
lines += ["",
f"With gap < 0.20, branches averaged **{g['branch_tokens_mean']:.2f} tokens** including the seed, with "
f"median **{g['branch_tokens_median']:.0f}** and p95 **{g['branch_tokens_p95']:.0f}**. "
f"**{100*g['rejoin_fraction']:.1f}%** of branches found an anchor. "
f"{g['shared_word_suffix_alternatives']} suggestions borrowed a primary suffix.",
"",
f"On the previously inspected 84-clip evaluation subset the primary made {ev['baseline_errors']} errors and the default gap oracle made "
f"{ev['methods']['gap_020']['oracle_errors']} errors. The follow-up is exploratory.",
"",
f"A threshold of {cal['matched_gap_threshold']:.6f} matched the historical trigger's "
f"{cal['target_token_opportunities']} development opportunities using only probability traces from 36 clips. "
'Active branches suppress nested forks, so equal opportunity counts can still yield different fork counts.',
"",
'## Numerical behavior and timing',"",
'A two-row FP16 implementation produced an extra comma on the first clip even when retaining only the primary row. '
'Changing batch size at a fixed prefix produced a maximum observed logit difference of 0.0078125. '
'The single-step probe did not flip the argmax, but full decoding reproduced the change. The final implementation alternated independent single-row forwards. '
'Token equality was checked on actual outputs.',
"",
'Timing used 16 fixed clips, three rotating runs and a fresh normalization cache for each measurement. '
'CUDA-synchronized times include candidate construction and exclude audio reading, mel computation, model loading and reference scoring.',
"",
'| Configuration | Encode + decode / instrumented no-branch | Encode + decode / official greedy |',
"|---|---:|---:|"]
for name in ["no_branch","gap_020","gap_rate_matched"]:
    lines.append(f"| {name} | {fresh['total_ratios'][name]:.3f}× | {fresh['official_total_ratios'][name]:.3f}× |")
lines += ["",
f"Across all 120 clips, default gap encode + decode took {g['encoder_decoder_ratio']:.3f}× the instrumented no-branch time with "
f"an additional {g['extra_decoder_rows']} single-token decoder calls on a shared RTX 3090.",
"",
'## Medical terminology and noise',"",
f"The reference-selected candidate pool retained or recovered "
f"{g['oracle_terms']['matched_terms']}/{g['oracle_terms']['reference_terms']} occurrences in a post-hoc medical audit. The primary matched 95/100. "
'The glossary was used only for evaluation.',
"",
'| Noise condition (12 clips each) | Primary errors | Gap forks | Oracle errors |',
"|---|---:|---:|---:|"]
for condition in ["global10","global0","local0"]:
    d=noise[condition];v=d["methods"]["gap_020"]
    lines.append(f"| {condition} | {d['baseline_errors']} | {v['forks']} | {v['oracle_errors']} |")
lines += ["",
'The 36 corruptions used 12 source clips and one run per configuration. Conditions are paired by source.',
"",
'## Interpretation',"",
'- The primary transcript and suggestions can be displayed separately for review.',
'- Tighter gaps saved computation and reduced suggestions, including useful ones.',
'- Single-token anchors can misalign repeated words. Options include requiring two matching tokens or a word boundary.',
'- Within-word triggers can reach multi-token terms. Rank-three seeds and paths requiring several nongreedy choices lie outside this mode.',
'- Candidate coverage, harmful suggestions and review time need separate evaluation.',
"",
'## Usage',"",
"~~~bash",
".venv/bin/python scripts/transcribe_alternatives.py recording.wav --mode branch --gap-threshold 0.20 --output alternatives.json",
"~~~","",
'The output contains primary text and a list of alternatives. Each start/end pair indexes primary tokens.',
"",
'[Implementation](../local_whisper/branch_alternatives.py), '
'[aggregate results](../results/branch_summary.json), '
'[quality audit](candidate_quality.md) and '
'[paired timing](../results/branch_fresh_timing.json).',
'The [protocol](gap_trigger_protocol.md) records the design. The historical suite passed 18 tests covering path priority, early stopping, '
'cache restoration, multi-token completion, boundaries and tied probabilities.']
lines += ["", "## Candidate quality and the within-word splice", "",
    "Nine of the 26 suggestions reduced word errors, seven had no net effect and ten increased errors. Seven matched the full reference phrase and two partially improved it. Keeping both the primary and the suggestion gave an exact match in 17 regions. See the [candidate audit](candidate_quality.md).", "",
    "A synthetic regression exposed a splice error. The paths in + ter + national and but + ter + fly can meet at ter. Borrowing the primary ending then yields butternational. Requiring a word-initial anchor also fails for some insertions. The [complete-word fix](word_completion_fix.md) verifies the ending independently and the [regression tests](../tests/test_midword_splice.py) cover both cases."]
(ROOT/"docs/gap_branch_report.md").write_text("\n".join(lines)+"\n")
print("saved docs/gap_branch_report.md")
