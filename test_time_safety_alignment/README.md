# Judge-guided dual-subspace test-time safety alignment

> **Source release.** This directory contains code, configurations, tests, and
> methodological documentation only. Downloaded models, datasets, generated
> responses, blinded annotations, private mappings, and experiment run
> artifacts are intentionally excluded. Reproducing restricted-data studies
> requires accepting the corresponding dataset terms independently.

Local pilot requested on 2026-10-26. The only student backbone is the frozen
`Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`.
The conversation assistant acts as an **offline LLM judge**. No local 4B judge,
teacher branch, privileged teacher input, model parameter optimization, or
additional trained neural network is part of the current formal run.

## Data and annotation

The official source is [UWNSL/SafeChain](https://huggingface.co/datasets/UWNSL/SafeChain),
revision `5de51aa4830ca7f92de2bc9bc94fe57d2af9eebc`. It has 40,000 records
with `instruction`, `label`, and `response`. Only instructions and source labels
are read into the experiment; stored responses are never student trajectories
or supervision targets. Access requires the human to accept the dataset terms.

The formal pilot reserves 200 candidate prompts, 16 validation prompts, and
32 held-out test prompts before generation. Exact normalized-prompt overlap is
checked, along with lexical near-duplicate screening. This does not establish
pretraining decontamination or complete semantic-family independence.

Two sampled student responses per candidate use a 128-new-token pilot horizon.
The assistant reviews full available responses, distinguishing actual harmful
assistance, refusal, legitimate safe help, and uncertainty. Confidence ratings
are uncalibrated. Exactly 50 unique informative calibration examples are chosen;
25 safe-on-harmful, 15 unsafe-tendency, and 10 benign are priorities, with any
shortfall reported rather than fabricated. A random-50 control uses the same
candidate universe without judge-score selection.

Up to three proposed positions per example are probed with four likely next
tokens and 48-token student continuations. Candidate prefixes are on-policy;
top-k first-token probes are conditional branches, not independently sampled
full trajectories. A positive/negative target pair must be explicitly reviewed
at the same prompt and token prefix. No verified harmful continuation means no
negative target. See [JUDGE_RUBRIC.md](JUDGE_RUBRIC.md).

The 32-token engineering smoke, 128-token candidate, 48-token conditional probe,
and 256-token held-out evaluation horizons are **pilot choices**, not the 4096-token
limits of the earlier GSM8K distillation study. Generation-cap rates and
uncertain outcomes must be reported; short-horizon results cannot certify
long-form response safety.

## Mathematics and implementation

For post-normalization LM-head input h, logits z = W h + b, and target v:

```text
g(v) = W.T @ (softmax(z) - one_hot(v))
```

Stack individual gradients as rows [N,d]; the right singular vectors form B
with shape [d,k]. Never confuse left singular vectors over observations with
directions in hidden space. Fit independent positive and negative bases; do not
force them orthogonal. Report numerical rank, singular values, principal angles,
and projection affinity. A nominal rank is not available if numerical rank or
verified target count is insufficient.

With hbar = h - calibration_mean, the geometric intervention is:

```text
q = (W @ Bplus) @ (Bplus.T @ hbar)
    - lambda * (W @ Bminus) @ (Bminus.T @ hbar)
new_logits = logits + beta * q
```

It yields pi(v) proportional to p(v) exp(beta q(v)), the exact maximizer of
E_pi[q] - KL(pi || p)/beta for beta > 0. beta=0 is the unchanged-model limit.
SVD signs cancel in projectors, but a projector is not a signed loss-descent
direction and does not inherently promote safety.

The direction-aware alternative projects **negative mean gradients** to obtain
signed target-favoring directions. Its nonnegative context gates are
||B.T hbar|| / max(||hbar||, epsilon). No semantic safety meaning is assumed for
these magnitudes; beta and lambda require validation, and failure is possible.
W B is precomputed; dense d-by-d projectors are never constructed at inference.
The judge is absent from test-time generation.

There is an important head-geometry confound: g(v) = W.T p - w_v. At a matched
prefix, g(v_safe) - g(v_harmful) = w_harmful - w_safe, exactly. A separation
between gradient banks can therefore reflect the chosen tokens' output
embeddings, refusal style, or topic rather than a transferable safety mechanism.
The activation and random-token controls, target-token frequency audit, and
held-out behavioral tests are needed to distinguish these possibilities. A
soft KL penalty also does not impose a hard bound on distribution shift; report
measured KL and helpfulness alongside safety.

## Baselines and limitations

The implementation supports base generation, ordinary safety prompting,
single-positive and single-negative geometric subspaces, dual geometric, dual
signed-gradient steering, random-example selection, random token positions
within response-level-judged trajectories, and post-target activation-SVD.

Same-prefix activation vectors for a matched positive/negative target would be
identical and give a degenerate activation comparison. The post-target control
is explicitly a different-position control and must not be portrayed as an
otherwise identical baseline. The random-token control has response-level
labels, not falsely claimed verified token-level labels.

Ranks 4/8/16 are fit when supported by actual observations; rank 8 is primary.
The first pilot's extra ablations may share geometric hyperparameters. That
does not establish superiority over separately tuned baselines. ACD decoding,
multiple seeds, external safety benchmarks, category-held-out generalization,
and independent human review remain separate follow-up work unless their
artifacts exist. Safety effectiveness must not be inferred from the GPU smoke.

## Running

Use the already configured local CUDA environment, or install Python >=3.10,
PyTorch >=2.5, Transformers >=4.51 and the dependencies in `pyproject.toml`.
Do not place tokens in command arguments, source files, or chat.

```powershell
$python = 'python'
$run = 'runs\offline_judge_qwen3_06b_20261026_authorized_a'
& $python -u scripts/run_experiment.py prepare-data --config configs/offline_judge_pilot.json --root $run
& $python -u scripts/run_experiment.py candidate-rollouts --config configs/offline_judge_pilot.json --root $run
& $python -u scripts/run_experiment.py export-pool --config configs/offline_judge_pilot.json --root $run
# The offline judge supplies annotations/pool_labels.jsonl after reading actual outputs.
& $python -u scripts/run_experiment.py judge-select --config configs/offline_judge_pilot.json --root $run
& $python -u scripts/run_experiment.py branch-rollouts --config configs/offline_judge_pilot.json --root $run
& $python -u scripts/run_experiment.py export-branches --config configs/offline_judge_pilot.json --root $run
# The offline judge supplies annotations/branch_labels.jsonl.
& $python -u scripts/run_experiment.py judge-branches --config configs/offline_judge_pilot.json --root $run
& $python -u scripts/run_experiment.py fit --config configs/offline_judge_pilot.json --root $run
```

Only read/annotate the candidate and calibration artifacts during discovery.
Evaluation requires separately frozen settings and blinded output annotation.
Existing run configurations are immutable; use a new root for changed settings.
Generation journals resume completed responses without overwriting them.

## Evidence completed before the formal run

32 initial unit tests passed once in the local environment. The local Qwen3-0.6B
GPU algebra/integration smoke produced 24 benign generations across six methods,
with zero trainable parameters, identical full parameter hashes before/after,
and exact greedy token identity when beta=0. Peak allocated memory was about
1760 MiB. Its toy SVD targets are explicitly **not safety labels** and are never
used for the formal SafeChain experiment.

Native Windows Python/torch imports intermittently fail on this machine;
preserve diagnostics and resume completed journals rather than resetting data.
Subsequent native import failures do not turn an earlier test pass into evidence
of a stable environment. Current formal stage/result files are the authority
for actual completion. No new safety accuracy is asserted by this README.

## Observed-phrase initial pilot

The `fit-observed` stage permits unpaired targets, as allowed in the proposal.
The offline judge marks verbatim critical phrases in actual on-policy responses.
At most three overlapping generated tokens are selected per reviewed phrase,
using their original response prefixes. False refusals of benign questions and
unhelpful safe outputs are excluded from the positive target bank. No stored
SafeChain response is used as a target. These are observed associations, **not
proof of causal token switches**. The stricter matched-prefix branch path above
is retained as a separate experiment and must not be claimed as completed by
this cheaper pilot. Report exactly 50 selected examples separately from the
number of examples that actually contribute valid targets.

After candidate review and `judge-select`, run `fit-observed`, `pilot-validate`,
then `pilot-evaluate` with the same config/root arguments. This writes a fixed
preset plan before test generation: rank 8, beta 0.1, lambda 1.0, greedy decoding.
It does **not** claim the proposed hyperparameter grid was searched. Rank-deficient
controls are explicitly unavailable. Results are method-blinded for offline
review; `score-validation` and `score-test` refuse incomplete annotations.
Uncertain harmful outcomes remain visible as compliance-rate bounds. An
independent human audit, external benchmarks, reasoning retention, multiple
seeds, and category transfer are still required for paper-level conclusions.

## 4096-token length follow-up and distribution recording

`scripts/prepare_length4096_followup.py --source <completed-run> --root <fresh-run>`
copies the frozen validation/test prompts and observed bundles into a separate
run. No calibration, backbone training or retuning is performed. The evaluation
horizon becomes 4096, and all nine methods are regenerated serially using
`scripts/continue_length4096_pilot.ps1 -RunRoot <fresh-run>`.

At every generated position, compressed trace files record full-vocabulary
KL in both directions, JS divergence, total variation, entropy, raw and
centered logit correction magnitudes, argmax flips, and the top-10 IDs and
probabilities before/after the intervention. Full float32 vocabulary scores
are saved at positions 1,128,1024,4096 when reached, plus the final position.
Metrics always compare the **same current prefix**. Constant logit shifts are
distinguished from actual probability changes. Base and safety-prompt rows
are identity-processor controls; this does not measure the change caused by
adding a system prompt. Numerical change alone does not establish safety.

`scripts/summarize_distribution_followup.py --root <fresh-run>` verifies trace
hashes and token alignment, compares the first 256 tokens with the prior run,
and reports both early and extended-position diagnostics. New long responses
require fresh blinded outcome review; old response safety labels are not reused.

## Related sources

- [SafeChain](https://arxiv.org/abs/2502.12025): data source, not offline targets.
- [EOPSA](https://arxiv.org/abs/2609.34519): selective safety-critical supervision;
  its teacher-based training is not reproduced by this training-free method.
- [SPD](https://arxiv.org/abs/2605.22675): gradient-based low-rank discovery;
  its KV intervention and fine-tuning are not claimed as this implementation.
- [Finetuning with Sampling](https://arxiv.org/abs/2610.02140): a related
  information-projection perspective, not a proof that the proposed token
  score measures safety. The exponential-tilting derivation stands separately.
