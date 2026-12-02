# Local alternatives for Whisper

Whisper can be confident about most of a sentence and uncertain about one word. This project adds a short side path to Whisper large-v3-turbo at those uncertain positions. It returns the greedy transcript and a set of complete-word suggestions that a reviewer can inspect.

In one medical-lesson clip, greedy decoding produced **epidemis**. The second-ranked token led to **epidermis**. The third led to **epididymis**, the word in the reference. That was the only additional exact recovery beyond the runner-up in the original 120-clip sweep, and it occurred in the development set. [Probability-gap experiment](docs/all_gap_report.md).

## How the decoder works

1. At a primary token position, compare the most likely token with other text tokens using probabilities from Whisper's full filtered vocabulary.
2. When the probability difference falls below the threshold, fork from the saved prefix cache. Each side continues greedily and has a 12-token budget.
3. Display a suggestion only after the side has independently generated a complete word or phrase and reached a compatible boundary. Store its primary token span and discard the side cache.

The `branch-all` CLI mode defaults to a gap of 0.10 and at most two side paths per primary token position. The primary keeps its own cache throughout decoding. [Decoder implementation](local_whisper/multi_branch.py) · [Word-completion regression](docs/word_completion_fix.md).

## What the experiments found

| Sample | Greedy result | What the alternatives added |
|---|---|---|
| 120 clips from simulated consultations, medical lessons and read speech | 168 errors / 3,394 reference words (4.95% WER) | At gap 0.135, a cap of two retained all 8 exact regional rescues seen with unlimited width, with 33 suggestions versus 55. Two rescues mainly reflect spelling conventions. |
| 91 far-field AMI meeting clips | 332 errors / 2,049 reference words (16.20% WER) | At gap 0.30 and cap two, 28 clips contained a suggestion that lowered whole-clip errors. A reference-informed choice of at most one edit per clip yielded 292 errors. |

The branch decoder returned the original greedy tokens on both pilots. The 292-error result measures what a selector with access to the reference could recover. On AMI, gap 0.30 and cap two took **1.325×** official greedy encoder-plus-decoder time in a paired 16-clip RTX 3090 benchmark. The experiments exclude model loading and audio preprocessing from timing. [Cap and timing results](docs/branch_cap_report.md) · [Candidate precision and review burden](docs/candidate_quality.md).

## Try it on one clip

From the repository root on Linux or WSL, use Python 3.10+ and install FFmpeg so that `ffmpeg` is on your PATH. The single-clip CLI supports CPU and CUDA. Supply an English audio clip of up to 30 seconds.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m scripts.download_model
python -m scripts.transcribe_alternatives recording.wav --mode branch-all --output alternatives.json
```

Read `text` for the primary transcript. Each entry in `alternatives` includes the original phrase, suggested text and a half-open range `[start, end)` in primary **token** offsets. A clip can return an empty list. The CLI protects existing output files. It expects the caller to segment long recordings.

```bash
python -m pytest -q
```

## Explore the repository

| If you want to… | Start here |
|---|---|
| Inspect how the primary and side caches stay independent | [Single-branch implementation notes](docs/branch_implementation.md) |
| See a regression that catches a fabricated word ending | [Three-token splice tests](tests/test_midword_splice.py) |
| Compare search width, candidate quality and latency | [AMI pilot and original cap replay](docs/branch_cap_report.md) |
| Reproduce a study or locate its data sources | [Reproduction guide](docs/reproduce.md) · [Corpus provenance](docs/data.md) |
| Read the earlier beam, word and phrase rescoring study | [Research report](docs/research_report.md) · [Literature review](docs/literature.md) |

This repository includes the decoder, tests, data preparation scripts, English reports and selected measurements. Audio, model weights and full per-clip prediction traces are generated locally.
