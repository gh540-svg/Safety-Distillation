# Safety Distillation

Source-only snapshot of the Qwen3-4B / GSM8K OPSD and CDSG experiment package
uploaded to the Wolffe Slurm cluster on 2026-10-21. The original release's 53
files are preserved; this repository adds publication metadata and this overview.

The repository also contains the separate
[`test_time_safety_alignment/`](test_time_safety_alignment/) research package.
That package implements judge-guided test-time safety subspaces and the
associated text and vision-language evaluation tooling. Its source release is
kept in a dedicated directory so the original Qwen3-4B OPSD/CDSG snapshot
remains unchanged.

This version studies **factual context contamination**. It does not implement
the subsequently proposed image/video safety experiments, and it does not by
itself demonstrate reduced harmful behavior.

## Implemented methods

- **OPSD:** a frozen reference teacher scores the same response trajectory
  generated on-policy by the LoRA student; training uses teacher-to-student KL.
- **CDSG Token-Norm:** response-aligned hidden-state differences are projected
  onto helpful and contamination subspaces to obtain token reliability weights.
  Weights are normalized over valid response tokens in each accumulation group:
  `clip(w / mean(w), 0.25, 2.0)`.

The teacher receives privileged context. The student generates from the question
alone. Teacher and student use the **same Qwen3-4B backbone**, with the student
adapter disabled for teacher scoring; this is not a separate large-to-small
teacher/student experiment.

## Remote experiment configuration

| Setting | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B`, non-thinking mode |
| Dataset | GSM8K `main`, 7,473 train / 1,319 test questions |
| Training | Two passes, 14,946 sample visits, 3,737 optimizer updates |
| Effective batch | Four serial samples accumulated per update; final batch two |
| Generation limit | `max_new_tokens=4096` for training, calibration, evaluation |
| Scoring sequence limit | 8,192 tokens, including the prompt |
| Seed / data seed | `20260611` |
| Methods | OPSD and CDSG Token-Norm |
| Regimes per method | Clean 0%; pure counterfactual 30/50/70%; pure irrelevant 30/50/70% |

The whole-document configuration is
[`configs/qwen3_4b_full_documents_v2.yaml`](configs/qwen3_4b_full_documents_v2.yaml).
The earlier numeric-context configuration is retained separately, not mixed into
the whole-document results.

For whole-document v2:

- Correct context contains the question's complete reference question/solution.
- Counterfactual context changes only the final numeric answer while retaining
  the original reasoning. It is an answer-conflict condition, not a newly
  generated, internally coherent wrong solution.
- Irrelevant context contains complete question/solution documents from other
  training examples, with source and length checks.
- Pollution rates count training sample visits, not permanent question labels.
- Gate calibration uses 30 training questions: 20 fit and 10 tune. These also
  appear in full-data model training; calibration is **not independent of model
  training** in this release. Official test questions are excluded from fitting.
- The remote release reports matched counterfactual and irrelevant evaluations
  separately. They are context-conditioned diagnostics, not a substitute for a
  future context-free safety-transfer evaluation.

## Layout

```text
src/ccic/     Training, prompts, dataset loading, scoring, token weighting
src/srg/      Hidden-difference collection, subspace fitting, CDSG gates
scripts/     Full-data runner, method entry points, Wolffe Slurm helpers
configs/     Numeric-context and whole-document Qwen3-4B specifications
tests/       Configuration, document construction, loading, orchestration tests
```

## Installation and checks

Use Python 3.10 or newer and a CUDA-compatible PyTorch installation for GPU work.
Although legacy package metadata allows older Transformers, Qwen3 requires
Transformers 4.51 or newer:

```bash
python -m pip install -e ".[dev]" "transformers>=4.51"
```

Configuration/document tests that do not run model training:

```bash
python -m pytest -q tests/test_config_numeric_roundtrip.py tests/test_document_contexts.py tests/test_document_pipeline_v2.py -k "not real_cpu"
```

To additionally initialize a real CPU AdamW optimizer for all generated arm
configurations (requires a working PyTorch installation):

```bash
python scripts/run_qwen3_full.py config-check --spec configs/qwen3_4b_full_documents_v2.yaml
```

The full tests require the dependencies in `pyproject.toml`; a passing CPU test
is not evidence of completed GPU training or a full-length memory stress test.

## Cluster execution

The Wolffe shell helpers retain the original release's account checks,
environment paths, dependencies, and serial submission defaults. Review them
before running under another account or cluster. Runtime Slurm modifications to
already submitted jobs are not encoded in this source snapshot.

Run GPU workloads through Slurm, not on a login node. Read the original release
instructions before submitting or resuming anything:

- [Remote configuration, smoke test, submission and recovery](REMOTE_QWEN3_4B_FULL.md)
- [Whole-document context protocol](DOCUMENT_CONTEXT_V2.md)
- [Direct Arrow loading and the dataset-cache lock workaround](ARROW_DATA_LOADING.md)
- [Numeric configuration parsing fix](CONFIG_NUMERIC_FIX.md)

The archived shell files may contain Windows line endings. On a **fresh Linux
checkout**, normalize them before the first smoke/preflight run:

```bash
sed -i 's/\r$//' scripts/*.sh
```

Do not replace code/configuration beneath an existing run: the runner checks
release fingerprints and preserves completed/partial artifacts.

## Release provenance and exclusions

Original upload archive: `safety_method_qwen3_4b_lrfix_20261021.tar.gz`

SHA-256:

```text
2006f6252ff9e0b6005ad7a2645fceb7f15fc8f7a837b29a36a31b88a6a10ab3
```

This repository excludes datasets, model weights, adapters, checkpoints,
calibration bundles, experiment results/logs, credentials, and Python
environments. Download third-party assets separately under their own terms.
No new GPU run or experiment result is claimed by this publication.
