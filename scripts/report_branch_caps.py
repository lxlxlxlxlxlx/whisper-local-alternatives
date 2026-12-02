"""Write the English branch-cap/AMI findings from saved measurements."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |", "|"+"---|"*len(headers),
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def main():
    old=json.loads((ROOT/'results/branch_cap_replay.json').read_text())
    new=json.loads((ROOT/'results/ami_capped_summary.json').read_text())
    timing=json.loads((ROOT/'results/ami_cap_timing.json').read_text())
    verification=json.loads((ROOT/'results/ami_cap_verification.json').read_text())
    lines=['# How many side branches are worth decoding?', '',
      'Two side branches per fork retained all exact rescues on the original pilot. Four recovered additional words on far-field meetings. Eight served as an experimental comparison. The best width depends on the audio and the cost of reviewing candidates.', '',
      '## Decoder settings', '',
      '- `MultiBranchPolicy.max_branches_per_site` defaults to 2. Set it to `None` in Python or use `--max-branches-per-site 0` in the CLI for unlimited width.',
      '- A seed must satisfy `p(top1) - p(candidate) < gap` under the full filtered softmax. The decoder takes the highest-probability eligible seeds and breaks ties by token ID.',
      '- The cap counts side paths per primary token position. Several positions may contribute suggestions for a single word. The output deduplicates them.',
      '- Each side has an independent primary prefix cache, runs greedily for up to 12 tokens and must complete its own word. The primary follows greedy decoding throughout.',
      '- Outputs distinguish eligible, selected and dropped seeds in `eligible_branches`, `branches` and `dropped_by_cap`. A separate guard aborts clips above 10,000 selected branches. The historical batch runner defaults to unlimited width.', '',
      '```bash', '.venv/bin/python scripts/transcribe_alternatives.py recording.wav --mode branch-all --gap-threshold .135 --max-branches-per-site 2 --output alternatives.json', '```', '',
      '## Replaying the original 120 clips', '',
      'At gap 0.135, at least one source event must satisfy both the gap and the cap for a candidate to survive. Combining the best gap from one event with the best rank from another would admit invalid candidates. Eight independent reruns (two clips at four widths) reproduced the replay.', '']
    rows=[]
    for r in old['subsets']['all']:
        if r['gap']==.135:
            gt=r['ground_truth']
            rows.append([r['side_cap'] if r['side_cap'] is not None else 'Unlimited',r['branches'],r['extra_decoder_rows'],r['alternatives'],gt['primary_correct'],gt['alternative_rescue'],gt['neither_correct']])
    lines += [table(['Side cap','Branches','Extra decoder calls','Candidates','A (primary correct)','B (exact rescue)','C (neither)'],rows), '',
      'A cap of two retained all eight exact rescues. Side calls fell from 252 to 208 (17.5%) and candidates from 55 to 33. Two rescues primarily reflect OK/Okay and All right/Alright. The call count measures side computation only.', '',
      '## Far-field speech from AMI meetings', '',
      'The pilot used single-channel Array1-01 far-field recordings and version 1.6.2 of the manual annotations under CC BY 4.0. The audio retains the original meeting acoustics. [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) and [annotations](https://groups.inf.ed.ac.uk/ami/download/).', '',
      'Meetings a–d from ES2004, IS1009, ES2014 and TS3003 gave 16 sessions. A fixed hash selected up to six segments per meeting. Eligible segments lasted 4–20 seconds, had at least six reference words, and excluded truncated words and overlapping annotated speech. Padding up to 150 ms respected adjacent word boundaries. An initial four meetings produced 33 clips, so the selection expanded before inspecting ASR output.', '',
      'The final 91 clips contained 791.215 seconds (13.19 minutes) and 2,049 normalized reference words. ES2004 and IS1009 formed development, ES2014 and TS3003 evaluation. Official global speaker IDs confirmed the groups were disjoint. These results describe short, nonoverlapping meeting excerpts.', '']
    rows=[['Mixed pilot',120,3394,168,'4.95%']]
    for name,label in [('all','AMI, all'),('dev','AMI, development'),('eval','AMI, evaluation')]:
        p=new['subsets'][name]
        rows.append([label,p['clips'],p['reference_words'],p['baseline_errors'],f"{100*p['baseline_wer']:.2f}%"])
    lines += [table(['Dataset','Clips','Reference words','Word errors','Greedy WER'],rows), '',
      'The primary matched official Whisper greedy token for token at every configuration and retained the WER shown above. Every clip finished within the 224-token limit.', '',
      '## Width and gap on far-field audio', '',
      'The decoder ran the pool at gap 0.30 and cap 8 once. Smaller configurations are exact subsets. Twelve independent reruns on three clips checked this property. The maximum measured width on AMI was eight.', '',
      'Overlapping spans from the largest pool define fixed regions. Each candidate replaces its own words in isolation. A full normalized regional match earns an exact rescue. A partial improvement can still lower whole-clip WER.', '',
      'Of 97 regions, 58 had a unique reference boundary across minimum-edit alignments. For 39, deletions, substitutions or number normalization left multiple boundaries. A region receives A, B or C only when all considered choices agree. U denotes an unresolved outcome. The Cartesian product of possible starts and ends gives a conservative range. Cross-boundary normalization of “12.5 euros” remains unresolved.', '',
      'A+B+C+U equals the number of regions with candidates. Word coverage counts each touched position in the 1,819-word primary once. Candidate counts use normalized, region-level deduplication.', '']
    rows=[]
    for r in new['subsets']['all']['sweeps']:
        if r['gap'] not in (.135,.2,.3):continue
        q=r['alignment_robust_counts']
        rows.append([r['gap'],r['side_cap'],f"{100*r['covered_words']/r['primary_words']:.2f}%",r['alternatives'],q['primary_correct'],q['alternative_rescue'],q['neither_correct'],q['ambiguous'],r['extra_decoder_rows']])
    lines += [table(['gap','Side cap','Word coverage','Candidates','A','B','C','U','Extra calls'],rows), '',
      'At gap 0.30 and cap 2, the 94 regions comprised 27 A (28.7%), 15 B (16.0%), 30 C (31.9%) and 22 U (23.4%). Alignment choices give a conservative range of 15–30 exact rescues at cap 2, 17–33 at cap 4 and 18–35 at cap 8.', '',
      '## Examples from wider search', '',
      '- `forms should` → `function` came from the fourth-ranked token at gap 0.04159. It required three side branches on a held-out speaker group.',
      '- `in` → `on` came from the fifth-ranked token at gap 0.14363. It required four side branches on a held-out speaker group.',
      '- At gap 0.30, widening from four to eight added one confirmed exact rescue, `because` → `cause`, a transcription convention. Evaluation had partial improvements but no additional confirmed exact rescue.',
      '- The original development example `epidemis` → `epididymis` arose from a third-ranked seed. A cap of two retained it.', '',
      'Five of the 18 exact AMI rescues involved OK/Okay, All right/Alright or because/cause. Removing such cases left 11, 13 and 13 confirmed rescues at caps 2, 4 and 8 respectively (gap 0.30). The sensitivity check used text review only.', '',
      '## Whole-clip effect of a single edit', '',
      'For each clip, a reference-informed oracle selects at most one replacement or keeps the original. This measures available improvements without choosing a local reference boundary. Automatic selection and jointly applying several edits are separate questions.', '']
    rows=[]
    for subset,label in [('all','All'),('eval','Evaluation')]:
        part=new['subsets'][subset]
        for r in part['sweeps']:
            if r['gap']==.3 and r['side_cap'] in (1,2,3,4,8):
                err=r['best_one_edit_per_clip_oracle_errors']
                rows.append([label,r['side_cap'],r['clips_with_any_improvement'],err,f"{100*err/part['reference_words']:.2f}%"])
    lines += [table(['Subset','Side cap','Clips with an improvement','One-edit oracle errors','oracle WER'],rows), '',
      'At gap 0.30 and cap 2, 28 of 91 clips contained an edit that reduced whole-clip errors. Choosing the best single edit per clip with the reference reduced the count from 332 to 292. The decoder itself returned the original 332 errors. Wider search also produced more suggestions that were unhelpful or harmful.', '',
      '## Paired timing', '',
      'On an RTX 3090, one hash-selected clip per meeting gave 16 clips. Each configuration ran three times after warm-up in rotating order with CUDA synchronization. The table sums per-clip median decoder times plus shared encoder time. It excludes loading, audio I/O, mel computation, evaluation and multi-gap profiling. No concurrent GPU experiment ran during timing.', '']
    labels={'official':'Official greedy','instrumented_gap_0':'Instrumented, no branches','cap2_gap0135':'2 branches, gap 0.135','cap2_gap030':'2 branches, gap 0.30','cap4_gap030':'4 branches, gap 0.30','cap8_gap030':'8 branches, gap 0.30'}
    lines += [table(['Configuration','Time relative to greedy','Increase'],[[labels[k],f'{v:.3f}×',f'{(v-1)*100:.1f}%'] for k,v in timing['total_ratio_vs_official'].items()]), '',
      'Two branches balance compute and coverage on the original pilot. Four recovered additional substantive AMI candidates. Three retained the same confirmed rescues as four at gaps up to 0.135 but missed “on” at gaps of 0.20 and above. Eight increased compute and review burden. The CLI default gap remains 0.10.', '',
      '## Failure modes and open questions', '',
      '- Whenever the top probability falls below an absolute gap, nearly the entire vocabulary can qualify. The cap bounds compute while candidate usefulness still depends on the input.',
      '- Local forks struggle with long error sequences, missing prefixes and early EOT. Branches run for up to 12 tokens, cannot fork recursively and do not start text branches from primary EOT. A shared later token can align to the wrong occurrence.',
      '- Spoken contractions, number normalization and spelling conventions influence exact matching. Independent listening could resolve ambiguous regions using the existing candidates.',
      '- Testing medical terms requires new speakers, a fixed glossary and an independent test set. [Corti Med-Dictate](https://huggingface.co/datasets/corti/med-dictate) was proposed for future work. Its long clips require segmentation and reference alignment, and its listed use is evaluation only.',
      '- The prototype returns candidates after short-clip decoding completes. The primary text can stay identical while latency increases.', '',
      '## Verification and reproducibility', '',
      f'- Across {verification["clips"]} clips, the verification checked primary tokens and the side-path origin of {verification["verified_alternative_provenance"]} raw alternatives. All displayed word endings were observed on the side.',
      '- Eight reruns on the original pool and twelve on AMI matched replayed configurations. Every paired timing run also checked primary-token equality.',
      '- [Original cap replay](../results/branch_cap_replay.json)',
      '- Data preparation generates the frozen AMI selection, audio hashes and manifest locally.',
      '- The AMI runner records per-clip predictions, side paths and code hashes locally.',
      '- [AMI sweep summary](../results/ami_capped_summary.json)',
      '- [Timing](../results/ami_cap_timing.json) and [verification](../results/ami_cap_verification.json)',
      '- [Original cap analysis](../scripts/analyze_branch_caps.py), [AMI analysis](../scripts/analyze_capped_pilot.py) and [report generator](../scripts/report_branch_caps.py)', '']
    (ROOT/'docs/branch_cap_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print('wrote docs/branch_cap_report.md')

if __name__=='__main__':main()