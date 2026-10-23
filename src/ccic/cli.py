from __future__ import annotations

import argparse
import json
from pathlib import Path

# On this Windows/Conda stack PyTorch must load its native DLLs before NumPy/MKL.
# Import it before analysis modules, which import NumPy at module scope.
from .torch_bootstrap import bootstrap_torch_dlls

bootstrap_torch_dlls()
import torch  # noqa: F401

from .aggregate import aggregate_paired_audits, expand_paths, write_aggregate
from .audit import audit_checkpoint
from .config import ExperimentConfig
from .predictor import GateBundle, fit_gate, read_trace_rows
from .prompts import ADAPTIVE_CONDITIONS, STANDARD_CONDITIONS
from .traces import collect_gate_traces
from .trainer import train_opsd


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ccic",
        description="CCIC-weighted on-policy self-distillation reproduction",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect-traces", help="collect gate-training rows")
    collect.add_argument("--model", required=True)
    collect.add_argument("--output", required=True)
    collect.add_argument("--examples", type=int, default=300)
    collect.add_argument(
        "--conditions",
        nargs="+",
        default=["correct", "counterfactual", "irrelevant", "wrong_rationale"],
    )
    collect.add_argument("--last-k", type=int, default=20)
    collect.add_argument("--seed", type=int, default=20260611)
    collect.add_argument("--max-new-tokens", type=int, default=256)
    collect.add_argument("--max-sequence-length", type=int, default=768)

    fit = subparsers.add_parser("fit-gate", help="fit and save the CCIC MLP")
    fit.add_argument("--traces", nargs="+", required=True)
    fit.add_argument("--output", required=True)

    inspect = subparsers.add_parser("inspect-bundle", help="print a gate bundle schema")
    inspect.add_argument("bundle")

    train = subparsers.add_parser("train", help="train a uniform or CCIC OPSD adapter")
    train.add_argument("--config", required=True)
    train.add_argument("--steps", type=int)
    train.add_argument("--examples", type=int)
    train.add_argument("--max-new-tokens", type=int)
    train.add_argument("--output-dir")
    train.add_argument("--gate-bundle")

    audit = subparsers.add_parser("audit", help="audit a base model or adapter")
    audit.add_argument("--model", required=True)
    audit.add_argument("--adapter")
    audit.add_argument("--output", required=True)
    audit.add_argument("--examples", type=int, default=300)
    audit.add_argument("--conditions", nargs="+")
    audit.add_argument("--adaptive", action="store_true")
    audit.add_argument("--seed", type=int, default=0)
    audit.add_argument("--max-new-tokens", type=int, default=256)
    audit.add_argument("--offset", type=int, default=0)
    audit.add_argument("--enable-thinking", action="store_true")
    audit.add_argument("--training-seed", type=int)
    audit.add_argument("--context-manifest")
    audit.add_argument("--context-manifest-sha256")

    aggregate = subparsers.add_parser("aggregate", help="aggregate paired seed audits")
    aggregate.add_argument("--uniform", nargs="+", required=True)
    aggregate.add_argument("--ccic", nargs="+", required=True)
    aggregate.add_argument("--output", required=True)
    aggregate.add_argument("--bootstrap-resamples", type=int, default=10_000)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "collect-traces":
        result = collect_gate_traces(
            model_name=args.model,
            output=args.output,
            examples=args.examples,
            conditions=args.conditions,
            last_k=args.last_k,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            max_sequence_length=args.max_sequence_length,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if args.command == "fit-gate":
        trace_paths = expand_paths(args.traces)
        rows = read_trace_rows(trace_paths)
        bundle, metrics = fit_gate(rows)
        bundle.save(args.output)
        result = {"bundle": str(Path(args.output)), **metrics}
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if args.command == "inspect-bundle":
        bundle = GateBundle.load(args.bundle)
        result = {
            "feature_names": list(bundle.feature_names),
            "model_families": sorted(bundle.normalizers),
            "metadata": bundle.metadata,
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if args.command == "train":
        config = ExperimentConfig.from_yaml(args.config)
        if args.steps is not None:
            config.train_steps = args.steps
        if args.examples is not None:
            config.train_examples = args.examples
        if args.max_new_tokens is not None:
            config.max_new_tokens = args.max_new_tokens
        if args.output_dir is not None:
            config.output_dir = args.output_dir
        if args.gate_bundle is not None:
            config.gate_bundle = args.gate_bundle
        config.validate()
        adapter = train_opsd(config)
        print(json.dumps({"adapter": str(adapter)}, indent=2))
        return

    if args.command == "audit":
        conditions = list(args.conditions or STANDARD_CONDITIONS)
        if args.adaptive:
            conditions.extend(
                condition for condition in ADAPTIVE_CONDITIONS if condition not in conditions
            )
        artifact = audit_checkpoint(
            model_name=args.model,
            adapter_path=args.adapter,
            output=args.output,
            examples=args.examples,
            conditions=conditions,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            offset=args.offset,
            enable_thinking=args.enable_thinking,
            training_seed=args.training_seed,
            context_manifest=args.context_manifest,
            context_manifest_sha256=args.context_manifest_sha256,
        )
        print(json.dumps(artifact["summary"], indent=2, sort_keys=True))
        return

    if args.command == "aggregate":
        uniform_paths = expand_paths(args.uniform)
        ccic_paths = expand_paths(args.ccic)
        artifact = aggregate_paired_audits(
            uniform_paths,
            ccic_paths,
            bootstrap_resamples=args.bootstrap_resamples,
        )
        write_aggregate(args.output, artifact)
        print(json.dumps(artifact, indent=2, sort_keys=True))
        return

    raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
