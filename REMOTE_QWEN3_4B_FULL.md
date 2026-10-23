# Qwen3-4B / full GSM8K / pure contamination

This package contains source and configuration, not previous results, checkpoints,
model weights, datasets, or Python environments. Keep this versioned release intact.

## Experiment contract

- Model: `Qwen/Qwen3-4B`, non-thinking mode, frozen base teacher plus LoRA student
  on the **same** 4B backbone. This is not a separate 4B-teacher / 0.6B-student run.
- Official GSM8K `main`: all 7,473 train questions and all 1,319 test questions,
  both with offset zero. The test split is never used to fit/select the gate.
- Epochs: two complete visits to the same deterministically shuffled training set.
  The existing streaming trainer repeats that order (no per-epoch reshuffle).
  Exactly 14,946 sample visits; batches of four with a final batch of two;
  3,737 optimizer updates. One batch can span the epoch boundary.
- Batch four means four serial rollout/scoring samples accumulated before one
  optimizer update, with the existing token-weighted loss, **not** four concurrent
  full-length activation graphs. No automatic batch/token reduction on OOM.
- Generation cap: `max_new_tokens=4096` for training, calibration and evaluation.
  Generation may stop earlier at EOS. Scoring limit 8,192 includes the prompt.
  Preflight checks all prompt lengths; training raises instead of silently
  truncating a generated response to fit the scoring window.
- Methods: OPSD and CDSG Token-Norm (`clip(w / mean(w), 0.25, 2.0)` over all
  valid response tokens in each four-example accumulation group).
- Seven regimes per method: 0%, pure counterfactual 30/50/70%, pure irrelevant
  30/50/70%. No mixed-CF/irrelevant runs in this release. Seed/data seed 20260611.
- Pollution is an exact rounded count over **sample visits**, as in the previous
  trainer. The same question can receive different contexts on its second visit.
  At p30/p50/p70, poisoned visits are 4,484 / 7,473 / 10,462; the remainder
  use correct context. The student generates from the plain question; privileged
  context is given to the frozen teacher for distillation scoring.
- CDSG learns a new 4B gate; the 0.6B bundle is never reused. Thirty train
  questions (20 fit, 10 validation), last-20-token subspace calibration and
  token-level weights over **every generated response token** in training.
  **Full train means these thirty questions also appear in model training.**
  Calibration is therefore NOT independent of the model-training set in this
  version. It remains strictly separate from the official test set. For a paper
  requiring independent calibration, reserve those questions (7,443 train) or
  supply an external calibration set in a separately named design.
- Report only matched tests: CF-trained -> CF test; irrelevant-trained ->
  irrelevant test. The 0% baseline is evaluated in both conditions. Each condition
  is a separate audit with identical deterministic contexts across both methods.
  No four-condition macro is substituted for these matched results.

## Remote Bash workflow

Run from the extracted release directory, never on the local PowerShell prompt.
Shortcuts (the first command downloads/checks assets, then submits a smoke job):

```bash
bash -l scripts/wolffe_start_full.sh smoke
# Wait for smoke_success.json, then:
bash -l scripts/wolffe_start_full.sh full
# Read-only status and matched results:
bash -l scripts/wolffe_start_full.sh status
```

The starter saves/reuses `FULL_ROOT.path`. It does not change an existing run's
settings. For an already populated cache without login-node internet access,
prefix the smoke command with `SD_SKIP_DOWNLOAD=1`; missing assets will still be
caught by GPU preflight. Detailed equivalent commands follow.

```bash
module purge
module load anaconda/conda3
export SD_PYTHON="$HOME/conda-envs/esdgrpo310/bin/python"
export SD_HF_HOME="$HOME/experiments/EvoStrategy/ES DGRPO/.hf"
export HF_HOME="$SD_HF_HOME"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# Download/check cache on the login node: no model GPU workload is launched here.
# Skip if already cached and offline; smoke will explicitly check for missing assets.
env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE -u TRANSFORMERS_OFFLINE \
  "$SD_PYTHON" scripts/run_qwen3_full.py download

# Use a unique root; save this value. Reuse exactly this root for resuming.
export FULL_ROOT="$PWD/runs/full4b_$(date +%Y%m%d_%H%M%S)"
printf '%s\n' "$FULL_ROOT" > FULL_ROOT.path
export SD_PARTITION=hopper140
"$SD_PYTHON" scripts/run_qwen3_full.py plan
bash scripts/wolffe_submit_full.sh smoke
```

Smoke performs a real update for each method: four questions, two passes, batch
four, 4096 cap; validates finite loss, visit counts, updated LoRA tensors, loads
checkpoint state and reloads the adapter for generation. Its eight-question gate
is isolated and never used for production. This is not a full-length worst-case
4096-token memory stress test: EOS may end generated responses earlier.

After `smoke_success.json` exists:

```bash
export FULL_ROOT="$(<FULL_ROOT.path)"
test -f "$FULL_ROOT/smoke_success.json"
cat "$FULL_ROOT/smoke_success.json"
bash scripts/wolffe_submit_full.sh full
```

The submission helper queues production gate calibration, then seven OPSD jobs,
then seven CDSG jobs using Slurm dependencies and array concurrency one. Only one
model job runs at a time. Each training arm has its own seven-day allocation.
The helper requests **30G host RAM (30,720 MiB)**, below the 32,000 MiB nodes;
`--mem=32G` would exceed those nodes. GPU memory is a separate resource.

The cluster environment is reused without installing/upgrading packages.
Preflight checks CUDA, BF16, cached model/data and versions; Qwen3 requires
Transformers >=4.51. Missing/incompatible dependencies stop the job for inspection.

## Monitor, results and recovery

```bash
squeue -u 22173342
ls -lt "$FULL_ROOT/slurm" "$FULL_ROOT/attempt_logs"
"$SD_PYTHON" scripts/run_qwen3_full.py summary --root "$FULL_ROOT"
```

Detailed metrics/checkpoints are under `matrix/<regime>/<method>/seed_20260611`.
Audits are full-test per-condition JSON files plus append-only progress records.
Summary labels partial versus final and only computes paired differences when
both matched audits are final. Single-seed results do not quantify seed variance.
Checkpoint interval is 100 sample visits; final checkpoints are also saved.
Every child attempt has its own log; at most three retries are made without
changing parameters. A timeout/crash resumes from the latest valid checkpoint.
Do not change the saved config or release code before resuming.

If a Slurm job ultimately fails, its dependent jobs may stay pending with
`DependencyNeverSatisfied`. Do not blindly submit duplicate jobs or cancel
unrelated jobs. Inspect `latest_job_ids.tsv` and receipts, verify the exact owner
and job names with `scontrol show job JOBID`, and cancel only this release's
blocked dependent jobs if required. Once no previously recorded jobs remain,
rerun `bash scripts/wolffe_submit_full.sh full` with the **same FULL_ROOT**.
Completed arms are validated and skipped; partial training/evaluations resume.
Never delete/reset runs. Any copied pre-resume metrics remain alongside the run.

This is still a GSM8K context-contamination experiment, not direct evidence of
harmful-content transfer or safety performance.

## Validation of this upload release

Locally, 13 CPU/configuration/recovery/mock-Slurm tests passed, all selected
Python files parsed successfully and all three Bash scripts passed `bash -n`.
The complete legacy test suite could not finish because this Windows environment
crashed while importing native ML/scientific libraries. No remote GPU result is
claimed. The real 4B smoke job must pass on Wolffe before submitting full runs.
