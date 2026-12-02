# Reproducing the experiments

Run commands from the repository root with the environment activated. The [quick start](../README.md) installs the package for the single-clip CLI. The historical GPU runs used Linux, Python 3.12, CUDA and an RTX 3090. To use the recorded package versions, install `requirements-lock.txt`, then install this project with `python -m pip install --no-deps -e .`. FFmpeg must be on PATH. The batch runners use CUDA.

## Prepare the data

```bash
python -m scripts.download_model
python -m scripts.prepare_data
python -m scripts.prepare_noise
python -m scripts.prepare_ami
```

Each preparation step downloads or constructs the inputs for its own study. The original mixed pilot uses `data/manifest.jsonl`. The synthetic noise study uses `data/noise_manifest.jsonl`. The 16-meeting AMI pilot uses `data/ami_v2_manifest.jsonl`. AMI freezes the selection before decoding and protects an existing manifest. Preparation uses public sources and writes the local audio and references under `data/`. [Sampling and attribution](data.md) · [AMI selection](branch_cap_report.md).

## Reproduce a branch sweep

On a fresh checkout, generate the historical trace filenames for tools that expect them. The original mixed pilot used unlimited width in the batch runner. Saved summaries and reports can be inspected without a GPU.

```bash
python -m scripts.run_all_gap --output results/all_gap.jsonl
python -m scripts.analyze_all_gap --require-audit
python -m scripts.verify_all_gap
python -m scripts.analyze_branch_caps
python -m scripts.report_all_gap
```

For AMI, decode the largest pool once. Smaller gaps and caps select subsets of that pool. The empty `--profile-only-gaps` argument disables the separate profiling sweep.

```bash
python -m scripts.run_all_gap --manifest data/ami_v2_manifest.jsonl --gaps .05 .10 .135 .20 .30 --profile-only-gaps --max-branches-per-site 8 --output results/ami_capped.jsonl
python -m scripts.analyze_capped_pilot
python -m scripts.verify_ami_caps
python -m scripts.benchmark_caps --output results/ami_cap_timing_replication.json
```

The [cap report](branch_cap_report.md) uses the published timing file. Individual scripts that write canonical summary filenames can update the checked-in tables on a rerun. Keep a separate checkout for a replication if you want to compare outputs.

## Earlier experiments

```bash
python -m scripts.run_experiment --output results/replication.jsonl
python -m scripts.analyze --input results/replication.jsonl --prefix replication
python -m scripts.run_inline --output results/inline_replication.jsonl
python -m scripts.run_experiment --manifest data/noise_manifest.jsonl --output results/noise_replication.jsonl --repeats 1
python -m scripts.run_phrase --output results/phrase_left_replication.jsonl
python -m scripts.run_phrase --window right --anchor-eot --output results/phrase_right_replication.jsonl
python -m scripts.run_branch_alternatives --output results/branch_replication.jsonl
python -m scripts.analyze_branches --input results/branch_replication.jsonl --output results/branch_replication_summary.json
```

Historical helpers for the noise, terminology and word-completion comparisons refer to canonical filenames. Some comparisons also require pre-fix traces from the original implementation. The public files include aggregate results and the small reference-span annotations used by the all-gap audit. The original audio and per-clip traces are local artifacts. [Runner-up branch study](gap_branch_report.md) · [Complete-word comparison](word_completion_fix.md) · [Original study](research_report.md).
