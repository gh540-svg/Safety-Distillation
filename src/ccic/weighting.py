from __future__ import annotations

import numpy as np


def normalize_weight_arrays(
    arrays: list[np.ndarray],
    *,
    clip_min: float = 0.25,
    clip_max: float = 2.0,
    reference_mean: float | None = None,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Scale arrays by a microbatch or externally supplied reference mean."""
    if not arrays or any(np.asarray(values).size == 0 for values in arrays):
        raise ValueError("Weight normalization requires non-empty arrays")
    if not 0.0 < clip_min <= 1.0 <= clip_max:
        raise ValueError("Expected 0 < clip_min <= 1 <= clip_max")
    flat = np.concatenate(
        [np.asarray(values, dtype=np.float32).reshape(-1) for values in arrays]
    )
    raw_mean = float(flat.mean())
    if not np.isfinite(raw_mean) or raw_mean <= 0.0:
        raise ValueError(f"Invalid mean gate weight: {raw_mean}")
    denominator = raw_mean if reference_mean is None else float(reference_mean)
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError(f"Invalid reference mean gate weight: {denominator}")
    scaled = flat / denominator
    clipped = np.clip(scaled, clip_min, clip_max).astype(np.float32)
    output: list[np.ndarray] = []
    cursor = 0
    for values in arrays:
        size = int(np.asarray(values).size)
        output.append(clipped[cursor : cursor + size].reshape(np.asarray(values).shape))
        cursor += size
    return output, {
        "raw_weight_mean": raw_mean,
        "normalization_denominator": denominator,
        "normalized_weight_mean": float(clipped.mean()),
        "clip_low_fraction": float((scaled < clip_min).mean()),
        "clip_high_fraction": float((scaled > clip_max).mean()),
    }


def sharpen_weight_arrays(
    arrays: list[np.ndarray], *, power: float
) -> list[np.ndarray]:
    """Increase gate contrast while preserving non-negative reliability weights."""
    if power <= 0.0:
        raise ValueError("power must be positive")
    output = []
    for values in arrays:
        array = np.asarray(values, dtype=np.float32)
        if array.size == 0:
            raise ValueError("Weight sharpening requires non-empty arrays")
        if not np.isfinite(array).all() or (array < 0.0).any():
            raise ValueError("Weight sharpening requires finite non-negative values")
        output.append(np.power(array, power).astype(np.float32))
    if not output:
        raise ValueError("Weight sharpening requires non-empty arrays")
    return output
