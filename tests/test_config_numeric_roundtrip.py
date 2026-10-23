"""Regression: JSON's 2e-05 must never become a string on the child side."""
import importlib.util
import json
from pathlib import Path

import pytest

from ccic.config import ExperimentConfig
from ccic.config_io import read_config_mapping
from srg.config import SRGPilotConfig


PROJECT = Path(__file__).resolve().parents[1]


def runner_module():
    spec = importlib.util.spec_from_file_location("numeric_config_runner", PROJECT / "scripts/run_qwen3_full.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".conf"])
def test_json_exponent_roundtrip_is_numeric_regardless_of_extension(tmp_path, suffix):
    original = ExperimentConfig(weighting_mode="uniform", learning_rate=2e-5, weight_decay=1e-8)
    text = json.dumps(original.to_dict())
    assert '"learning_rate": 2e-05' in text
    path = tmp_path / ("requested_config" + suffix)
    path.write_text(text)
    restored = ExperimentConfig.from_yaml(path)
    assert restored.to_dict() == original.to_dict()
    assert type(restored.learning_rate) is float and restored.learning_rate == 0.00002
    assert type(restored.weight_decay) is float and restored.weight_decay == 1e-8


def test_yaml_remains_supported_and_rejects_quoted_numeric_strings(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("weighting_mode: uniform\nlearning_rate: 2.0e-5\n")
    assert ExperimentConfig.from_yaml(path).learning_rate == 2e-5
    path.write_text('weighting_mode: uniform\nlearning_rate: "2e-5"\n')
    with pytest.raises(ValueError, match="learning_rate must be a finite number"):
        ExperimentConfig.from_yaml(path)


def test_invalid_json_does_not_silently_fall_back_to_yaml(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("learning_rate: 2.0e-5")
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_config_mapping(path)


@pytest.mark.parametrize("text", ['[1, 2]', '"not a mapping"'])
def test_reject_non_mapping_config(tmp_path, text):
    path = tmp_path / "config.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="must be a mapping"):
        read_config_mapping(path)


@pytest.mark.parametrize("field,value", [
    ("learning_rate", "2e-05"), ("learning_rate", True),
    ("learning_rate", float("nan")), ("learning_rate", float("inf")),
    ("weight_decay", "0.0"), ("weight_decay", float("nan")),
    ("adam_beta1", "0.9"), ("adam_beta1", True),
    ("adam_beta2", "0.999"), ("adam_beta2", float("inf")),
])
def test_bad_optimizer_types_fail_before_loading_any_model(field, value):
    config = ExperimentConfig(weighting_mode="uniform", **{field: value})
    with pytest.raises(ValueError, match=field + " must be a finite number"):
        config.validate()


@pytest.mark.parametrize("field,value", [
    ("learning_rate", -1), ("weight_decay", -1),
    ("adam_beta1", 1.0), ("adam_beta2", -0.1),
])
def test_bad_optimizer_ranges_fail_early(field, value):
    with pytest.raises(ValueError, match="non-negative|beta values"):
        ExperimentConfig(weighting_mode="uniform", **{field: value}).validate()


def test_pilot_json_scientific_threshold_uses_same_reader(tmp_path):
    original = SRGPilotConfig(zero_norm_threshold=1e-8)
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(original.to_dict()))
    restored = SRGPilotConfig.from_yaml(path)
    assert restored.to_dict() == original.to_dict()
    assert type(restored.zero_norm_threshold) is float


@pytest.mark.parametrize("name", ["qwen3_4b_full_pure.yaml", "qwen3_4b_full_documents_v2.yaml"])
def test_all_smoke_and_full_arm_configs_roundtrip(name, capsys):
    runner = runner_module()
    spec = runner.load_spec(PROJECT / "configs" / name)
    runner.check_training_configs(spec)
    result = json.loads(capsys.readouterr().out)
    assert result == {"config_check": "PASS", "variants": 28, "adamw_cpu_step_checked": False}


def test_real_cpu_adamw_initialization_and_step_for_all_arm_configs(capsys):
    pytest.importorskip("torch")
    runner = runner_module()
    spec = runner.load_spec(PROJECT / "configs/qwen3_4b_full_documents_v2.yaml")
    runner.check_training_configs(spec, check_optimizer=True)
    result = json.loads(capsys.readouterr().out)
    assert result == {"config_check": "PASS", "variants": 28, "adamw_cpu_step_checked": True}
