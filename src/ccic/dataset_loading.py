"""One GSM8K source for training, calibration, evaluation and preflight.

SD_GSM8K_ARROW_DIR opts into read-only HF Arrow access, without DatasetBuilder
or its cache-construction locks. Never silently fall back when it is configured.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


SPLIT_SIZES = {"train": 7473, "test": 1319}


def _arrow_directory() -> Path | None:
    value = os.environ.get("SD_GSM8K_ARROW_DIR")
    if not value:
        return None
    directory = Path(value).expanduser()
    if not directory.is_absolute():
        raise ValueError("SD_GSM8K_ARROW_DIR must be an absolute directory")
    if not directory.is_dir():
        raise FileNotFoundError(f"GSM8K Arrow directory does not exist: {directory}")
    return directory.resolve()


def load_gsm8k_split(split: str, *, hub_loader=None):
    if split not in SPLIT_SIZES:
        raise ValueError(f"Expected GSM8K train or test split, got {split!r}")
    directory = _arrow_directory()
    if directory is None:
        if hub_loader is None:
            from datasets import load_dataset

            hub_loader = load_dataset
        return hub_loader("openai/gsm8k", "main", split=split)

    path = directory / f"gsm8k-{split}.arrow"
    if not path.is_file():
        raise FileNotFoundError(f"Missing GSM8K Arrow file: {path}")
    from datasets import Dataset

    dataset = Dataset.from_file(str(path))
    if len(dataset) != SPLIT_SIZES[split]:
        raise ValueError(f"Expected full {split}={SPLIT_SIZES[split]}; got {len(dataset)}")
    if not {"question", "answer"}.issubset(dataset.column_names):
        raise ValueError(f"GSM8K {split} Arrow file lacks question/answer columns")
    return dataset


def gsm8k_source_identity() -> dict:
    """Bind later Slurm processes to the same files, including their contents."""
    identity = {"repository": "openai/gsm8k", "configuration": "main"}
    directory = _arrow_directory()
    if directory is None:
        return dict(identity, mode="huggingface_builder")
    files = {}
    for split in SPLIT_SIZES:
        path = directory / f"gsm8k-{split}.arrow"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        files[split] = {"name": path.name, "bytes": path.stat().st_size,
                        "sha256": digest.hexdigest()}
    return dict(identity, mode="local_arrow_read_only", directory=str(directory), files=files)
