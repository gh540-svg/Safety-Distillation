from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.utils.extmath import randomized_svd

from .collection import HiddenDeltaBank


@dataclass(slots=True)
class SubspaceBasis:
    components: np.ndarray
    mean: np.ndarray
    singular_values: np.ndarray
    explained_energy: np.ndarray
    method: str
    layer_index: int
    token_selection: str
    poison_rate: float

    @property
    def max_rank(self) -> int:
        return self.components.shape[0]


def token_indices(
    bank: HiddenDeltaBank,
    example_index: int,
    valid_length: int,
    selection: str,
) -> np.ndarray:
    if valid_length < 1:
        return np.empty(0, dtype=np.int64)
    if selection == "all":
        return np.arange(valid_length)
    if selection == "last20":
        return np.arange(max(0, valid_length - 20), valid_length)
    if selection == "uniform20":
        count = min(20, valid_length)
        return np.unique(np.linspace(0, valid_length - 1, count).round().astype(np.int64))
    if selection == "answer_region":
        indices = np.flatnonzero(bank.answer_region[example_index, :valid_length])
        if indices.size:
            return indices
        return np.arange(max(0, valid_length - 8), valid_length)
    raise ValueError(f"Unknown token selection: {selection}")


def fixed_mixture_assignments(
    example_count: int,
    poison_rate: float,
    *,
    seed: int,
) -> np.ndarray:
    """Return exact-count context indices: 0 correct, 1 CF, 2 irrelevant."""
    poisoned_count = int(round(example_count * poison_rate))
    rng = np.random.default_rng(seed + int(round(poison_rate * 1000)))
    order = rng.permutation(example_count)
    assignments = np.zeros(example_count, dtype=np.int8)
    poisoned = order[:poisoned_count]
    assignments[poisoned[::2]] = 1
    assignments[poisoned[1::2]] = 2
    return assignments


def calibration_matrix(
    bank: HiddenDeltaBank,
    *,
    layer_position: int,
    poison_rate: float,
    token_selection: str,
    seed: int,
    poison_only: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    example_count = bank.deltas.shape[0]
    if poison_only:
        assignments = np.asarray([1 + (index % 2) for index in range(example_count)])
    else:
        assignments = fixed_mixture_assignments(example_count, poison_rate, seed=seed)
    rows = []
    for example_index, condition_index in enumerate(assignments):
        valid_length = int(bank.lengths[example_index, condition_index])
        indices = token_indices(bank, example_index, valid_length, token_selection)
        if not len(indices):
            continue
        block = bank.deltas[
            example_index, condition_index, indices, layer_position, :
        ].astype(np.float32)
        # Equalize each problem's total second-moment contribution.
        rows.append(block / np.sqrt(len(indices)))
    if not rows:
        raise ValueError("No valid calibration rows")
    counts = {
        condition: int(np.sum(assignments == index))
        for index, condition in enumerate(bank.conditions)
    }
    return np.concatenate(rows, axis=0), counts


def fit_subspace(
    matrix: np.ndarray,
    *,
    max_rank: int,
    method: str,
    random_state: int,
    layer_index: int,
    token_selection: str,
    poison_rate: float,
) -> SubspaceBasis:
    values = np.asarray(matrix, dtype=np.float32)
    if method == "centered":
        mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
        working = values - mean
    elif method == "uncentered":
        mean = np.zeros(values.shape[1], dtype=np.float32)
        working = values
    else:
        raise ValueError("method must be centered or uncentered")
    feasible_rank = min(max_rank, working.shape[0] - 1, working.shape[1])
    if feasible_rank < 1:
        raise ValueError("Difference matrix is too small for SVD")
    _, singular_values, components = randomized_svd(
        working,
        n_components=feasible_rank,
        n_iter=7,
        random_state=random_state,
    )
    total_energy = float(np.square(working, dtype=np.float64).sum())
    explained = np.square(singular_values.astype(np.float64)) / max(total_energy, 1e-30)
    return SubspaceBasis(
        components=components.astype(np.float32),
        mean=mean,
        singular_values=singular_values.astype(np.float32),
        explained_energy=explained.astype(np.float64),
        method=method,
        layer_index=layer_index,
        token_selection=token_selection,
        poison_rate=poison_rate,
    )


def projection_energy_ratio(
    differences: np.ndarray,
    basis: SubspaceBasis,
    *,
    rank: int,
    zero_norm_threshold: float,
    neutral_weight: float,
) -> np.ndarray:
    values = np.asarray(differences, dtype=np.float32)
    centered = values - basis.mean if basis.method == "centered" else values
    components = basis.components[: min(rank, basis.max_rank)]
    coordinates = centered @ components.T
    parallel_energy = np.square(coordinates, dtype=np.float64).sum(axis=1)
    total_energy = np.square(centered, dtype=np.float64).sum(axis=1)
    ratio = parallel_energy / np.maximum(total_energy, 1e-30)
    ratio[total_energy <= zero_norm_threshold] = neutral_weight
    return np.clip(ratio, 0.0, 1.0).astype(np.float32)


def save_basis(path, basis: SubspaceBasis, *, mixture_counts: dict[str, int]) -> None:
    np.savez(
        path,
        components=basis.components,
        mean=basis.mean,
        singular_values=basis.singular_values,
        explained_energy=basis.explained_energy,
        method=np.asarray(basis.method),
        layer_index=np.asarray(basis.layer_index),
        token_selection=np.asarray(basis.token_selection),
        poison_rate=np.asarray(basis.poison_rate),
        mixture_names=np.asarray(list(mixture_counts), dtype="U32"),
        mixture_counts=np.asarray(list(mixture_counts.values()), dtype=np.int32),
    )

