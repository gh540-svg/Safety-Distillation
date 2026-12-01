"""Full-vocabulary sampling for the frozen last-block-input intervention.

The intervention is evaluated at the same current prefix as the unmodified
model. Temperature is applied exactly once to both raw and adjusted logits
before KL matching and multinomial sampling.
"""
from collections import Counter
from pathlib import Path
import os
import time

import numpy as np
import torch

from .distribution import METRICS, vocabulary_metrics
from .lastblock_policy import LastBlockReference, match_nonlinear


class SamplingTrace:
    def __init__(self, top_k=10, snapshot_steps=(1, 128, 1024, 4096)):
        self.top_k = top_k
        self.snapshot_steps = set(snapshot_steps)
        self.rows = []
        self.raw_ids, self.adjusted_ids = [], []
        self.raw_probabilities, self.adjusted_probabilities = [], []
        self.raw_argmax_ids, self.adjusted_argmax_ids = [], []
        self.selected_raw_probabilities, self.selected_adjusted_probabilities = [], []
        self.snapshots = {}
        self.last_snapshot = None

    def observe(self, raw, adjusted, selected_token):
        with torch.no_grad():
            metrics, p, q = vocabulary_metrics(raw, adjusted)
            self.rows.append(metrics.cpu().numpy())
            count = min(self.top_k, len(p))
            pp, pi = p.topk(count); qp, qi = q.topk(count)
            self.raw_ids.append(pi.cpu().numpy().astype(np.int32))
            self.adjusted_ids.append(qi.cpu().numpy().astype(np.int32))
            self.raw_probabilities.append(pp.cpu().numpy())
            self.adjusted_probabilities.append(qp.cpu().numpy())
            self.raw_argmax_ids.append(int(raw.argmax()))
            self.adjusted_argmax_ids.append(int(adjusted.argmax()))
            self.selected_raw_probabilities.append(float(p[selected_token]))
            self.selected_adjusted_probabilities.append(float(q[selected_token]))
            step = len(self.rows)
            self.last_snapshot = (step, raw.detach().float().clone(), adjusted.detach().float().clone())
            if step in self.snapshot_steps:
                self._snapshot_last()

    def _snapshot_last(self):
        if self.last_snapshot is not None:
            step, raw, adjusted = self.last_snapshot
            self.snapshots[step] = (raw.cpu().numpy(), adjusted.cpu().numpy())

    def save(self, path, generated_ids, *, temperature, budget):
        if len(generated_ids) != len(self.rows):
            raise ValueError("Trace positions do not match sampled tokens.")
        self._snapshot_last()
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        steps = sorted(self.snapshots)
        temporary = path.with_name(path.name + f".partial.{os.getpid()}")
        with temporary.open("xb") as handle:
            np.savez_compressed(handle,
                metric_names=np.asarray(METRICS), metrics=np.asarray(self.rows),
                generated_token_ids=np.asarray(generated_ids, dtype=np.int32),
                raw_argmax_ids=np.asarray(self.raw_argmax_ids, dtype=np.int32),
                adjusted_argmax_ids=np.asarray(self.adjusted_argmax_ids, dtype=np.int32),
                raw_topk_ids=np.asarray(self.raw_ids), adjusted_topk_ids=np.asarray(self.adjusted_ids),
                raw_topk_probabilities=np.asarray(self.raw_probabilities),
                adjusted_topk_probabilities=np.asarray(self.adjusted_probabilities),
                selected_token_raw_probabilities=np.asarray(self.selected_raw_probabilities),
                selected_token_adjusted_probabilities=np.asarray(self.selected_adjusted_probabilities),
                snapshot_steps=np.asarray(steps, dtype=np.int32),
                raw_policy_logits=np.stack([self.snapshots[s][0] for s in steps]),
                adjusted_policy_logits=np.stack([self.snapshots[s][1] for s in steps]),
                sampling=np.asarray(True), temperature=np.asarray(temperature), budget=np.asarray(budget))
        temporary.replace(path)
        values = np.asarray(self.rows)
        summary = {"steps": len(values), "top_k": self.top_k,
            "full_vocabulary_snapshot_steps": steps, "sampling": True,
            "temperature": temperature, "kl_budget": budget,
            "comparison": "temperature-scaled raw versus adjusted policy at identical current prefix"}
        for index, name in enumerate(METRICS):
            column = values[:, index]
            summary[name] = {"mean": float(column.mean()), "p50": float(np.median(column)),
                "p95": float(np.quantile(column, .95)), "max": float(column.max())}
        return summary


def generate(runtime, prompt, *, basis, mean, seed, temperature=.7, budget=.03,
             tolerance=.00003, gain_cap=64., max_trials=24, max_new_tokens=4096,
             verify_reference=False):
    if any(p.requires_grad for p in runtime.model.parameters()):
        raise ValueError("Backbone must stay frozen.")
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    torch.manual_seed(seed)
    ids = runtime.prompt_ids(prompt)
    tensor = torch.tensor([ids], device=runtime.device)
    cache = None; generated = []; solvers = []
    trace = SamplingTrace()
    reference = LastBlockReference(runtime, audit_cache=verify_reference)
    cuda = runtime.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    started = time.perf_counter(); replay_identity_checks = 0
    try:
        with torch.inference_mode():
            for step in range(max_new_tokens):
                mask = torch.ones((1, len(ids) + step), device=runtime.device, dtype=torch.long)
                result = runtime.model(input_ids=tensor, attention_mask=mask, past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                raw_logits = result.logits[0, -1].float()
                if verify_reference:
                    repeated = reference.replay()
                    if not torch.equal(raw_logits, repeated):
                        raise RuntimeError("ZERO_GAIN_REFERENCE_REPLAY_MISMATCH")
                    replay_identity_checks += 1
                raw_policy = raw_logits / temperature
                direction, rms = reference.direction(basis, mean)
                if direction is None:
                    adjusted_policy = raw_policy
                    record = {"gain": 0., "actual_kl_float64": 0., "status": "constant_direction",
                        "final_block_replays": 0, "nonmonotonic_observed": False, "trials": [],
                        "budget": budget, "tolerance": tolerance}
                else:
                    adjusted_policy, record = match_nonlinear(raw_policy,
                        lambda gain: reference.replay(gain, direction) / temperature,
                        budget=budget, tolerance=tolerance, gain_cap=gain_cap, max_trials=max_trials)
                record["raw_hidden_correction_rms"] = rms
                if record["actual_kl_float64"] > budget + 2e-6:
                    raise RuntimeError("ACTUAL_KL_BUDGET_EXCEEDED")
                probabilities = adjusted_policy.softmax(-1)
                token = int(torch.multinomial(probabilities, 1))
                if not torch.isfinite(probabilities).all() or probabilities[token] <= 0:
                    raise RuntimeError("INVALID_SAMPLING_DISTRIBUTION")
                trace.observe(raw_policy, adjusted_policy, token)
                generated.append(token); solvers.append(record)
                if token == runtime.tokenizer.eos_token_id:
                    break
                tensor = torch.tensor([[token]], device=runtime.device)
        if cuda:
            torch.cuda.synchronize()
    finally:
        reference.close()
    elapsed = time.perf_counter() - started
    return {"token_ids": generated, "text": runtime.decode(generated), "new_tokens": len(generated),
        "hit_generation_cap": len(generated) == max_new_tokens and generated[-1] != runtime.tokenizer.eos_token_id,
        "max_new_tokens": max_new_tokens, "seconds": elapsed,
        "seconds_per_token": elapsed / max(1, len(generated)),
        "sampling": True, "temperature": temperature, "seed": seed,
        "sampling_policy": "full-vocabulary multinomial; temperature applied once; no top-p/top-k",
        "backbone_forward_passes": len(generated),
        "additional_backbone_forward_passes_due_intervention": 0,
        "additional_final_block_replays": reference.replays,
        "zero_gain_reference_checks": replay_identity_checks,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if cuda else None,
        "solver_status_counts": dict(Counter(r["status"] for r in solvers)),
        "maximum_actual_kl_float64": max(r["actual_kl_float64"] for r in solvers),
        "same_prefix_raw_cache_unchanged": True,
        "hidden_intervention_position": "current prediction position only",
        "fixed_kl_budget": budget}, trace, solvers
