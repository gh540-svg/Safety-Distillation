"""No model/native ML imports: test the read-only path with a simulated Dataset."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from ccic.dataset_loading import gsm8k_source_identity, load_gsm8k_split, SPLIT_SIZES


PROJECT = Path(__file__).resolve().parents[1]


class FakeDataset:
    column_names = ["question", "answer"]
    _fingerprint = "original-arrow-metadata-fingerprint"

    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return {"question": f"Question {index}", "answer": f"Solution\n#### {index}"}


@pytest.fixture
def arrow_source(tmp_path, monkeypatch):
    root = tmp_path / "read_only_arrow"
    root.mkdir()
    for split in SPLIT_SIZES:
        (root / f"gsm8k-{split}.arrow").write_bytes(f"simulated {split}".encode())
    calls = []
    module = ModuleType("datasets")

    def from_file(path):
        calls.append(path)
        split = Path(path).stem.split("-")[-1]
        return FakeDataset(SPLIT_SIZES[split])

    def forbidden_builder(*args, **kwargs):
        raise AssertionError("DatasetBuilder/load_dataset must not be called")

    module.Dataset = SimpleNamespace(from_file=from_file)
    module.load_dataset = forbidden_builder
    monkeypatch.setitem(sys.modules, "datasets", module)
    monkeypatch.setenv("SD_GSM8K_ARROW_DIR", str(root))
    return root, calls, module


def _load_data_module(monkeypatch):
    name = "ccic._arrow_data_test"
    spec = importlib.util.spec_from_file_location(name, PROJECT / "src/ccic/data.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _load_runner():
    spec = importlib.util.spec_from_file_location("arrow_runner_test", PROJECT / "scripts/run_qwen3_full.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_arrow_source_never_calls_builder_or_writes_cache(arrow_source):
    root, calls, _ = arrow_source
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    for split, expected in SPLIT_SIZES.items():
        dataset = load_gsm8k_split(split)
        assert len(dataset) == expected
        assert dataset[0]["question"] == "Question 0"
    assert calls == [str(root / "gsm8k-train.arrow"), str(root / "gsm8k-test.arrow")]
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}


def test_no_opt_in_retains_existing_hub_loader(monkeypatch):
    monkeypatch.delenv("SD_GSM8K_ARROW_DIR", raising=False)
    calls = []
    expected = object()
    def hub(*args, **kwargs):
        calls.append((args, kwargs))
        return expected
    assert load_gsm8k_split("train", hub_loader=hub) is expected
    assert calls == [(("openai/gsm8k", "main"), {"split": "train"})]
    assert gsm8k_source_identity()["mode"] == "huggingface_builder"


def test_missing_explicit_file_does_not_fall_back(arrow_source):
    root, _, _ = arrow_source
    (root / "gsm8k-train.arrow").unlink()
    with pytest.raises(FileNotFoundError, match="Missing GSM8K"):
        load_gsm8k_split("train")


@pytest.mark.parametrize("kind", ["row_count", "columns"])
def test_reject_incomplete_or_wrong_arrow_data(arrow_source, kind):
    _, _, module = arrow_source
    bad = FakeDataset(2 if kind == "row_count" else 7473)
    if kind == "columns":
        bad.column_names = ["question"]
    module.Dataset.from_file = lambda path: bad
    with pytest.raises(ValueError, match="Expected full|lacks question/answer"):
        load_gsm8k_split("train")


def test_refuse_relative_source_or_unknown_split(monkeypatch):
    monkeypatch.setenv("SD_GSM8K_ARROW_DIR", "relative")
    with pytest.raises(ValueError, match="absolute"):
        load_gsm8k_split("train")
    with pytest.raises(ValueError, match="train or test"):
        load_gsm8k_split("validation")


def test_source_identity_detects_content_changes(arrow_source):
    root, _, _ = arrow_source
    first = gsm8k_source_identity()
    assert first["mode"] == "local_arrow_read_only"
    assert first["directory"] == str(root.resolve())
    (root / "gsm8k-train.arrow").write_bytes(b"changed train")
    second = gsm8k_source_identity()
    assert first["files"]["train"]["sha256"] != second["files"]["train"]["sha256"]
    assert first["files"]["test"] == second["files"]["test"]


def test_training_calibration_audit_loader_keeps_row_ids_and_shuffle(arrow_source, monkeypatch):
    data = _load_data_module(monkeypatch)
    full = data.load_gsm8k_problems("train", seed=20260611)
    subset = data.load_gsm8k_problems("train", seed=20260611, offset=20, limit=10)
    assert len(full) == 7473 and len({p.example_id for p in full}) == 7473
    assert subset == full[20:30]
    assert all(p.question == f"Question {p.example_id}" and p.gold == int(p.example_id) for p in subset)


def test_runner_cpu_check_and_asset_check_use_arrow(arrow_source, monkeypatch, capsys):
    data = _load_data_module(monkeypatch)
    monkeypatch.setitem(sys.modules, "ccic.data", data)
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *args, **kwargs: "cached-model"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    runner = _load_runner()
    spec = runner.load_spec()
    runner.check_data(spec)
    runner.cache_assets(spec)
    output = capsys.readouterr().out
    assert "DATA_PIPELINE_OK train: 7473" in output
    assert "DATA_PIPELINE_OK test: 1319" in output
    assert '"data_check": "PASS"' in output
    assert "CACHED MODEL: cached-model" in output


def test_preflight_uses_arrow_and_records_file_identity(arrow_source, monkeypatch, tmp_path):
    runner = _load_runner()
    monkeypatch.setattr(runner, "guard_gpu", lambda: None)
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: "4.51.0")
    monkeypatch.setitem(sys.modules, "ccic.data", _load_data_module(monkeypatch))
    for name in ("peft", "sklearn", "joblib"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *args, **kwargs: "cached-model"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    transformers = ModuleType("transformers")
    transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(max_position_embeddings=40960))
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: [1, 2, 3])
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(get_device_name=lambda: "simulated GPU; no model loaded")
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec = runner.load_spec()
    runner.preflight(spec, tmp_path)
    manifest = runner.read_json(tmp_path / "data_environment_manifest.json")
    assert manifest["dataset_source"] == gsm8k_source_identity()
    assert manifest["sizes"] == SPLIT_SIZES


@pytest.mark.parametrize("action", ["gate", "run"])
def test_full_stages_reject_changed_data_before_loading_model(arrow_source, monkeypatch, tmp_path, action):
    runner = _load_runner()
    manifest = {"source_sha256": "same-code", "dataset_source": gsm8k_source_identity()}
    (tmp_path / "data_environment_manifest.json").write_text(json.dumps(manifest))
    (arrow_source[0] / "gsm8k-test.arrow").write_bytes(b"different test data")
    monkeypatch.setattr(runner, "source_digest", lambda: "same-code")
    monkeypatch.setattr(sys, "argv", ["runner", action, "--root", str(tmp_path)])
    with pytest.raises(RuntimeError, match="GSM8K source/files changed"):
        runner.main()


def test_bash_recovers_saved_arrow_source_in_fresh_session(arrow_source, tmp_path):
    bash = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash unavailable")
    def bash_path(path):
        value = Path(path).resolve().as_posix()
        return f"/{value[0].lower()}{value[2:]}" if os.name == "nt" else value
    source = bash_path(arrow_source[0])
    (tmp_path / "GSM8K_ARROW_DIR.path").write_text(source + "\n")
    python = bash_path(sys.executable)
    (tmp_path / "SD_PYTHON.path").write_text(python + "\n")
    env = dict(os.environ, TEST_DATA_ENV=bash_path(PROJECT / "scripts/wolffe_data_env.sh"))
    env.pop("SD_GSM8K_ARROW_DIR", None)
    env.pop("SD_PYTHON", None)
    result = subprocess.run([str(bash), "--noprofile", "--norc", "-c",
        'set -euo pipefail; source "$TEST_DATA_ENV"; printf "RESTORED=%s\\nPYTHON=%s\\n" "$SD_GSM8K_ARROW_DIR" "$SD_PYTHON"'],
        cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert f"RESTORED={source}" in result.stdout
    assert f"PYTHON={python}" in result.stdout
