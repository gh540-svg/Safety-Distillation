"""Real Arrow/Datasets CPU integration; no model downloads or GPU work."""
from pathlib import Path

import pytest


def test_real_arrow_files_load_without_dataset_builder(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("datasets")
    from datasets.builder import DatasetBuilder
    from ccic.dataset_loading import load_gsm8k_split, gsm8k_source_identity, SPLIT_SIZES
    from ccic.data import load_gsm8k_problems

    for split, count in SPLIT_SIZES.items():
        table = pa.table({"question": [f"Question {i}" for i in range(count)],
                          "answer": [f"Calculation\n#### {i}" for i in range(count)]})
        with pa.OSFile(str(tmp_path / f"gsm8k-{split}.arrow"), "wb") as sink:
            with pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)

    def forbid_builder(*args, **kwargs):
        raise AssertionError("Arrow-only path unexpectedly used DatasetBuilder")

    monkeypatch.setattr(DatasetBuilder, "__init__", forbid_builder)
    monkeypatch.setenv("SD_GSM8K_ARROW_DIR", str(tmp_path))
    identity = gsm8k_source_identity()
    for split, count in SPLIT_SIZES.items():
        dataset = load_gsm8k_split(split)
        assert len(dataset) == count
        assert dataset[count - 1]["question"] == f"Question {count - 1}"
        problems = load_gsm8k_problems(split, seed=20260611)
        assert len(problems) == count and len({p.example_id for p in problems}) == count
        assert all(p.gold == int(p.example_id) for p in problems)
    assert identity == gsm8k_source_identity()
    assert {p.name for p in Path(tmp_path).iterdir()} == {"gsm8k-train.arrow", "gsm8k-test.arrow"}
