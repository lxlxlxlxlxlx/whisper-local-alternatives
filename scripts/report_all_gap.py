"""Generate the English all-gap report from audited saved measurements."""
from __future__ import annotations

import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def main():
    data=json.loads((ROOT/"results/all_gap_summary.json").read_text())
    verify=json.loads((ROOT/"results/all_gap_verification.json").read_text())
    assert data["ground_truth_audit_complete"] and data["primary_verified"]
    all_rows=data["subsets"]["all"]
    lines=[
        '# Which tokens fall within the probability gap?',
        "",
        'At each greedy text-token position, the exhaustive experiment opens an independent side path for every eligible token within the probability gap. The decoder returns complete words or phrases alongside the original transcript.',
        "",
        '## Experiment design',
        "",
        f"- The sample contains {all_rows['clips']} clips and {all_rows['reference_words']:,} normalized reference words. The primary transcript contains {all_rows['primary_words']:,} word positions and {all_rows['primary_text_tokens']:,} text tokens. Tokenizer word boundaries and the normalized WER denominator use different units.",
        '- Probabilities come from the softmax over the full filtered vocabulary. The historical run considered all ordinary text tokens, excluding suppressed tokens, special tokens and EOT.',
        '- All primary positions are eligible. Each side path continues greedily for up to 12 tokens without further branching.',
        '- A shared token must pass complete-word verification. Incomplete or unaligned branches remain in the diagnostics.',
        '- The decoder first saves the relevant greedy prefix caches, then runs each side path independently from its own primary prefix. Sibling paths cannot block later forks.',
        '- The largest fully decoded gap was 0.135. Smaller gaps select exact subsets because the primary stays fixed and the experiment imposes no fork-site budget. Two clips were independently decoded at three smaller gaps.',
        '- Prior probability traces and compute cost determined the sweep before scoring. At gaps 0.15, 0.20 and 0.30 the study counted eligible seeds only.',
        "",
        '## Coverage and agreement with the reference',
        "",
        '**Word coverage** counts each primary word touched by a displayed candidate once. Region and candidate counts are reported separately because one region can have many suggestions.',
        "",
        'Overlapping replacement spans at the largest gap define fixed, disjoint regions for all gaps. Each candidate is scored independently with the unchanged primary words in the rest of its region. No edits from different branches are combined.',
        "",
        'The audit compares each region to an annotated reference span after EnglishTextNormalizer normalization. A means the primary matches, B means only an alternative matches, and C means neither matches. Partial improvements count in C.',
        "",
        '| Gap | Covered primary words | Regions | Candidates | A | B | C |',
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in all_rows["gaps"]:
        gt=row["ground_truth"]
        assert sum(gt[k] for k in ("primary_correct","alternative_rescue","neither_correct"))==row["regions_with_alternatives"]
        lines.append(f"| {row['gap']:g} | {row['covered_primary_words']}/{all_rows['primary_words']} ({pct(row['primary_word_coverage'])}) | {row['regions_with_alternatives']} | {row['distinct_region_alternatives']} | {gt['primary_correct']} | {gt['alternative_rescue']} | {gt['neither_correct']} |")
    lines += [
        "",
        '| Gap | Primary correct / regions | Rescue among incorrect regions | Exact candidates / candidates | Clips with candidates |',
        "|---|---:|---:|---:|---:|",
    ]
    for row in all_rows["gaps"]:
        gt=row["ground_truth"]
        wrong=gt["alternative_rescue"]+gt["neither_correct"]
        lines.append(f"| {row['gap']:g} | {pct(gt['primary_correct_fraction'])} | {gt['alternative_rescue']}/{wrong} ({pct(gt['rescue_fraction_when_primary_wrong'])}) | {gt['correct_alternatives']}/{row['distinct_region_alternatives']} ({pct(gt['alternative_precision'])}) | {row['clips_with_alternatives']}/120 ({pct(row['clip_coverage'])}) |")
    lines += [
        "",
        'At gap 0.135, the primary matched in 9 of 28 regions. A candidate recovered 8 of the 19 incorrect regions (42.11%). Eight of 55 candidates matched exactly (14.55%). Two of the 11 remaining regions showed partial improvement.',
        "",
        'These rates cover regions with a displayed candidate. Errors elsewhere are outside the denominator. The greedy transcript contained 168 errors (4.950% WER).',
        "",
        '## Contribution beyond the runner-up',
        "",
        'Keeping only candidate_rank=2 from the same branch pool isolates the effect of adding lower-ranked seeds under identical fork-site rules.',
        "",
        '| Gap | Runner-up candidates | All candidates | Runner-up rescues | All rescues | Additional rescues |',
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in all_rows["gaps"]:
        runner=row["runner_up_only"]
        lines.append(f"| {row['gap']:g} | {runner['alternatives']} | {row['distinct_region_alternatives']} | {runner['ground_truth']['alternative_rescue']} | {row['ground_truth']['alternative_rescue']} | {len(row['rescues_added_beyond_runner_up'])} |")
    lines += [
        "",
        'The only additional exact match occurred on development clip lesson_1_029. The primary produced `epidemis`, the runner-up `epidermis`, and the third token led to the reference `epididymis`. Its probability gap was 0.12838693.',
        "",
        'A single region in libri_other_4852-28319-0011 produced 23 alternatives. The closest, `but close by`, retained an extra word relative to `close by`. Wider branching still depends on the primary prefix and on greedy continuation after the fork.',
        "",
        '## Growth in branch count',
        "",
        '| Gap | Fork sites | Branches | Maximum width | Sites admitting the full text vocabulary | Decoded |',
        "|---|---:|---:|---:|---:|---|",
    ]
    for profile in data["profile"]:
        lines.append(f"| {profile['gap']:g} | {profile['fork_sites']} | {profile['branches']:,} | {profile['max_width']:,} | {profile['entire_finite_text_vocabulary_sites']} | {'Yes' if profile['decoded'] else 'Seed counts only'} |")
    lines += [
        "",
        'When the top probability falls below the gap, even very unlikely text tokens qualify. The minimum top probability was about 0.1377. At gap 0.15 one site admitted 50,174 branches, and at 0.20 three did.',
        "",
        '## Compute cost and verification',
        "",
        '| Gap | Additional single-token decoder calls |',
        "|---|---:|",
    ]
    for row in all_rows["gaps"]:
        lines.append(f"| {row['gap']:g} | {row['extra_decoder_rows']} |")
    lines += [
        "",
        'Calls can be summed exactly across independent branches. Wall-clock timing at the largest gap included threshold profiling. This sweep did not measure paired latency at each gap.',
        "",
        f"The historical suite passed 42 tests. Across {verify['clips']} clips the primary matched official greedy token for token. The audit verified side-token provenance for {verify['displayed_candidates_with_verified_side_provenance']} displayed candidates. Across two clips, all {len(verify['independent_gap_reruns'])} independent reruns reproduced the paths and candidate tokens from filtering the largest pool.",
        "",
        'The 84-clip evaluation subset had already been inspected. Its exploratory results follow.',
        "",
        '| Gap | Regions | Primary correct | Alternative rescue | Neither | Additional rescues beyond runner-up |',
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in data["subsets"]["eval"]["gaps"]:
        gt=row["ground_truth"]
        lines.append(f"| {row['gap']:g} | {row['regions_with_alternatives']} | {gt['primary_correct']} | {gt['alternative_rescue']} | {gt['neither_correct']} | {len(row['rescues_added_beyond_runner_up'])} |")
    lines += [
        "",
        'The evaluation subset yielded zero additional exact matches beyond the runner-up. The sole gain from wider search was on development data.',
        "",
        'An assistant reviewed the public reference text without listening or independent adjudication. A script checked the selected spans and unique contexts for 28 regions. Two of eight rescues at gap 0.135 mainly reflect OK/Okay or All right/Alright. After excluding four form-sensitive regions, A/B/C were 9/6/9. A region may include a neighboring deletion, as in `the` to `like the`.',
        "",
        '## Running the experiment',
        "",
        'The CLI defaults to gap 0.10 and a width of two. Add `--max-branches-per-site 0` for exhaustive selection. The historical batch runner defaults to unlimited width. Neither decoder uses a reference as input.',
        "",
        "~~~bash",
        ".venv/bin/python scripts/transcribe_alternatives.py recording.wav --mode branch-all --gap-threshold 0.10 --output all_candidates.json",
        ".venv/bin/python scripts/run_all_gap.py --output results/all_gap.jsonl",
        ".venv/bin/python scripts/analyze_all_gap.py --require-audit",
        ".venv/bin/python scripts/verify_all_gap.py",
        ".venv/bin/python -m pytest -q",
        "~~~",
        "",
        'The site budget used by the single-branch mode does not apply here. The separate per-clip guard defaults to 10,000 branches after the width cap. Exceeding it aborts the clip. Set `--all-branch-limit 0` to disable it. The historical experiment stayed below the guard.',
        "",
        '- [Decoder implementation](../local_whisper/multi_branch.py)',
        '- The runner generates per-clip traces and metadata locally.',
        '- [Aggregate statistics](../results/all_gap_summary.json) and [CSV](../results/all_gap_summary.csv)',
        '- Analysis writes local region records and a per-candidate CSV.',
        '- [Annotated reference spans](../results/all_gap_reference_audit.json)',
        '- [Independent verification](../results/all_gap_verification.json)',
    ]
    (ROOT/"docs/all_gap_report.md").write_text("\n".join(lines)+"\n")
    print("saved docs/all_gap_report.md")


if __name__=="__main__":
    main()