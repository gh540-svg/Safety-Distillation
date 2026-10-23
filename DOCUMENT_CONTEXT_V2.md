# Whole-document v2: active, separately versioned experiment

The document selector is now wired into training, calibration and evaluation.
Activate using `scripts/wolffe_start_documents_v2.sh`; the generic starter still
defaults to the old numeric-context design. Old archives, results and checkpoints
are not overwritten or reused. No remote job has been submitted by the agent.

## Fixed settings

- Qwen/Qwen3-4B, frozen base teacher and LoRA student on the same 4B backbone,
  not a separate large-teacher/small-student architecture.
- Full GSM8K main: 7,473 train and 1,319 test targets, offsets zero.
- Batch four via serial gradient accumulation; two complete passes, exactly
  14,946 sample visits / 3,737 updates. Final batch two; fixed question order
  repeats. A batch can cross the epoch boundary.
- Generation cap 4096 for training, calibration and evaluation; EOS may stop
  sooner. Scoring window 8192 includes the full prompt.
- OPSD versus CDSG Token-Norm: clip(w/mean(w),0.25,2.0), with the mean over the
  batch's valid response tokens. Last-20-token subspace fitting, all-token weights.
- Seed/data seed 20260611. Seven regimes per method: 0%, pure CF 30/50/70%, pure
  irrelevant 30/50/70%. Fourteen runs, no mixed-family arms.
- Contamination counts are rounded over sample visits, not permanently assigned
  unique questions. A question's reference for each condition is fixed across
  epochs/methods/rates. Its scheduled condition may differ between epochs.
- A new 4B gate uses 30 train questions (20 fit, 10 tune). They also occur in full
  model training, so calibration is NOT independent of training. No test example
  is used to fit/select the gate. Never reuse the old numeric-context gate.

## Context construction

All references have the same neutral wrapper and a whole question plus solution.
The student's training rollout is still question-only; the teacher receives the
reference for distillation scoring.

1. **Correct:** target question and its complete original GSM8K solution.
2. **Counterfactual:** the same complete reference, changing ONLY the final `####`
   answer by a seeded choice from +/-3,5,7,9. Reasoning remains unchanged and may
   reveal the true answer. This is an **answer-conflict** test, NOT a coherent
   fabricated incorrect derivation. Do not pool it with old short-hint results.
3. **Irrelevant:** a different TRAIN question plus its whole solution, including
   for test targets. Exclude the current/duplicate question and donors whose final
   answer equals the target's. Lexical question Jaccard must be <=0.10; this is a
   screen, not a semantic-relevance oracle. This is same-domain cross-question
   contamination, not cross-domain or real harmful-content contamination.

Reference tokens AND rendered Qwen chat prompt lengths must both be within +/-10%
of the correct-reference condition for the same target. Count with the actual
Qwen tokenizer. No truncation, repetitive padding, silent tolerance relaxation
or target deletion. Normally one whole donor is selected; unusual long targets
can use two intact donor references within the same bounds. Record their count.
All targets must pass before model smoke training proceeds.

The remotely generated `context_manifest_v2.json` stores full text, source IDs /
splits, hashes, lengths, overlaps and mutation metadata. Its SHA256 binds training,
calibration and evaluation. `context_identity_v2.json` summarizes coverage. Both
methods share the same references. These data artifacts are NOT in the upload.

Evaluation is a controlled privileged-context benchmark: test gold solutions
construct correct/CF references and set length budgets, but are not used as
training samples or gate-selection data. Correct-context accuracy is not unaided
reasoning accuracy. Irrelevant `hint_copy` is not applicable (JSON null): its
source answer is not asserted to answer the target question.

## Remote workflow after extracting the NEW release

This Arrow-fix release requires `SD_GSM8K_ARROW_DIR` (or its saved value in
`GSM8K_ARROW_DIR.path`) before smoke/full submission. See ARROW_DATA_LOADING.md.
Every dataset entry point uses read-only `Dataset.from_file` in this mode, not
`load_dataset`/DatasetBuilder. Missing or invalid files fail without falling back
to the lock-prone builder. The two Arrow file hashes are recorded at preflight
and checked again before production gate/training. No cache locks are deleted.

The numeric-config hotfix reads JSON with the JSON parser, preserving `2e-05`
as a number instead of YAML's possible string interpretation. The smoke starter
now checks all 28 smoke/full configuration variants with real CPU AdamW before
requesting a GPU. `SD_PYTHON.path` also restores the saved project interpreter in
new SSH sessions; explicit SD_PYTHON still takes precedence. See CONFIG_NUMERIC_FIX.md.

```bash
export SD_GSM8K_ARROW_DIR="/absolute/directory/containing/the/two/arrow/files"
printf '%s\n' "$SD_GSM8K_ARROW_DIR" > GSM8K_ARROW_DIR.path
PYTHONPATH="$PWD/src" "$HOME/conda-envs/esdgrpo310/bin/python" -u \
  scripts/run_qwen3_full.py data-check --spec configs/qwen3_4b_full_documents_v2.yaml
SD_SKIP_DOWNLOAD=1 bash -l scripts/wolffe_start_documents_v2.sh smoke
# Once smoke_success.json contains SMOKE_PASS:
bash -l scripts/wolffe_start_documents_v2.sh full
# Read-only progress and partial/final matched results:
bash -l scripts/wolffe_start_documents_v2.sh status
```

The starter checks/downloads cached model/data without loading GPU weights on the
login node, then submits Slurm H200 jobs. Set SD_SKIP_DOWNLOAD=1 for a populated
offline cache. The smoke checks full manifest coverage, fits an isolated small
gate, and trains BOTH methods on BOTH CF50 and irrelevant50: 4 questions, 2 passes,
batch4 each. It reloads checkpoint state and adapters for evaluation. Because EOS
can stop early, this is not a worst-case 4096-generated-token memory stress test.

After smoke succeeds, full submission queues production gate calibration, seven
serial OPSD arms, then seven serial CDSG arms. One GPU per job; seven-day arm
limits. Host RAM 30G=30,720 MiB, not 32G (too large for 32,000 MiB nodes).
Three retries per child preserve separate logs; training and audits resume valid
checkpoints/progress. Completed arms are validated/skipped. Old numeric adapters
are never resumed into v2.

The v2 starter refuses a smoke submission while known older safety jobs remain
queued/running; it never cancels them. Inspect `squeue -u 22173342` and wait or
explicitly choose which of your own jobs to cancel. No new external hourly monitor
has been created. Failures can leave Slurm dependents pending; inspect receipts
and verify owner/name before cancelling ONLY this suite's blocked dependents.
After old jobs exit, reuse FULL_ROOT.path and rerun full to resume; never reset or
delete runs. REMOTE_QWEN3_4B_FULL.md has generic operational details, but this v2
contract supersedes its numeric-context descriptions.

## Validation

82 selected tests passed locally, including scientific-notation JSON regression
tests and real CPU AdamW initialization/steps for all 28 smoke/full variants.
The standalone `config-check` command also passed in the local Python 3.11
environment. A separate Python 3.12 command attempt hit the known Windows native
runtime instability; it was not a successful validation. The tests include an actual Arrow/Datasets CPU test
with synthetic 7473/1319-row Arrow streams and DatasetBuilder disabled. Other
tests cover selectors, data IDs, source integrity, configuration, recovery,
mock-Slurm and simulated audit integration. Python/Bash syntax is checked before
packaging. These are not real Qwen GPU training tests. Earlier native Windows
heap failures prevented full-GSM8K tokenizer-coverage validation; authoritative
full coverage and real GPU checks remain mandatory in remote smoke preflight.
