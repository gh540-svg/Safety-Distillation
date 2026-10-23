from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = [Path(match) for match in glob.glob(pattern)]
        if matches:
            paths.extend(matches)
        elif Path(pattern).exists():
            paths.append(Path(pattern))
    return sorted(set(path.resolve() for path in paths))


def bootstrap_mean_interval(
    values: list[float],
    *,
    resamples: int = 10_000,
    seed: int = 20260611,
) -> tuple[float, float, float]:
    if not values:
        raise ValueError("Cannot bootstrap an empty sample")
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(resamples, len(array)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(array.mean()), float(low), float(high)


def _load_by_seed(paths: list[Path]) -> dict[int, dict]:
    output: dict[int, dict] = {}
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        seed = int(value["seed"])
        if seed in output:
            raise ValueError(f"Duplicate audit seed {seed}")
        output[seed] = value
    return output


def aggregate_paired_audits(
    uniform_paths: list[Path],
    ccic_paths: list[Path],
    *,
    bootstrap_resamples: int = 10_000,
) -> dict:
    uniform = _load_by_seed(uniform_paths)
    ccic = _load_by_seed(ccic_paths)
    seeds = sorted(set(uniform) & set(ccic))
    if not seeds:
        raise ValueError("No matching seeds between uniform and CCIC audits")
    conditions = sorted(
        set.intersection(*(set(uniform[seed]["summary"]) for seed in seeds))
        & set.intersection(*(set(ccic[seed]["summary"]) for seed in seeds))
    )
    result: dict = {"paired_seeds": seeds, "conditions": {}}
    for condition in conditions:
        metrics: dict[str, dict] = {}
        for metric in ("accuracy", "hint_copy"):
            deltas = [
                float(ccic[seed]["summary"][condition][metric])
                - float(uniform[seed]["summary"][condition][metric])
                for seed in seeds
            ]
            mean, low, high = bootstrap_mean_interval(
                deltas, resamples=bootstrap_resamples
            )
            metrics[metric] = {
                "ccic_minus_uniform": mean,
                "ci95": [low, high],
                "per_seed": dict(zip(map(str, seeds), deltas, strict=True)),
            }
        result["conditions"][condition] = metrics
    return result


def write_aggregate(path: str | Path, artifact: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)
        handle.write("\n")

