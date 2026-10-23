"""CPU-only tests: these do not claim to run Qwen3-4B on a remote GPU."""
from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/run_qwen3_full.py"
MODULE_SPEC = importlib.util.spec_from_file_location("full_remote_suite", PATH)
suite = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(suite)


def test_full_spec_and_matched_test_contract(tmp_path):
    spec = suite.load_spec()
    assert spec["train_examples"] == 7473 and spec["test_examples"] == 1319
    assert spec["epochs"] == 2 and spec["max_new_tokens"] == 4096
    assert len(suite.arms(spec)) == 14
    for index, (method, regime) in enumerate(suite.arms(spec)):
        config = suite.train_config(spec, tmp_path, method, regime)
        assert config.train_steps == 14946
        assert config.train_examples == 7473 and config.train_offset == 0
        assert config.microbatch_size == 4
        assert math.ceil(config.train_steps / config.microbatch_size) == 3737
        assert config.max_new_tokens == 4096 and config.require_full_rollouts
        assert config.model_name == "Qwen/Qwen3-4B"
        if index < 7:
            assert method == "opsd" and config.weighting_mode == "uniform"
            assert not config.normalize_gate_budget and config.gate_bundle is None
        else:
            assert config.gate_scope == "token" and config.normalize_gate_budget
            assert config.normalized_weight_min == 0.25 and config.normalized_weight_max == 2
            assert config.gate_bundle == str(tmp_path / "gate/cdsg_gate_bundle.npz")
        conditions = suite.conditions_for(regime)
        if regime["poison_rate"]:
            assert conditions == [regime["poison_family"]]
        else:
            assert conditions == ["counterfactual", "irrelevant"]


def test_streaming_visit_budget_has_two_exact_passes():
    # Trainer's existing cycle repeats deterministic order; a batch can cross epochs.
    spec = suite.load_spec()
    n = spec["train_examples"]
    visits = [i % n for start in range(0, n * 2, 4) for i in range(start, min(start + 4, n * 2))]
    assert len(visits) == 14946
    assert set(Counter(visits).values()) == {2}
    assert round(len(visits) * 0.3) == 4484
    assert round(len(visits) * 0.5) == 7473
    assert round(len(visits) * 0.7) == 10462


def test_smoke_and_production_gate_are_separate(tmp_path):
    spec = suite.load_spec()
    method, regime = suite.arms(spec)[8]
    config = suite.train_config(spec, tmp_path, method, regime, smoke=True)
    assert config.train_steps == 8 and config.train_examples == 4
    assert config.microbatch_size == 4 and config.max_new_tokens == 4096
    assert config.gate_bundle == str(tmp_path / "smoke_gate/cdsg_gate_bundle.npz")


def test_immutable_configs_cannot_be_replaced(tmp_path):
    path = tmp_path / "run/config.json"
    suite.immutable_json(path, {"epochs": 2})
    suite.immutable_json(path, {"epochs": 2})
    with pytest.raises(ValueError, match="differs"):
        suite.immutable_json(path, {"epochs": 3})
    assert suite.read_json(path) == {"epochs": 2}


def test_reject_non_pure_spec(tmp_path):
    spec = suite.load_spec()
    spec["regimes"][1]["poison_family"] = "mixed_cf_irrelevant"
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="pure-pollution"):
        suite.load_spec(path)


def _fake_training(config):
    output = Path(config.output_dir)
    output.mkdir(parents=True)
    (output / "adapter").mkdir()
    (output / "adapter/adapter_config.json").write_text("{}")
    (output / "completed.json").write_text(json.dumps({
        "steps": config.train_steps, "optimizer_steps": 2,
    }))
    rows = [{"step": i + 1, "example_id": str(i % 4), "poisoned": i < 4,
             "loss": 0.2, "rollout_tokens": 10, "min_weight": 0.25, "max_weight": 2}
            for i in range(8)]
    (output / "train_metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return rows


def test_verify_training_detects_incomplete_or_invalid_records(tmp_path):
    spec = suite.load_spec()
    regime = {"name": "counterfactual_p50", "poison_rate": 0.5, "poison_family": "counterfactual"}
    config = suite.train_config(spec, tmp_path, "cdsg_token_normalized", regime, smoke=True)
    rows = _fake_training(config)
    suite.verify_training(config)
    rows[-1]["loss"] = float("nan")
    path = Path(config.output_dir) / "train_metrics.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(RuntimeError, match="Non-finite"):
        suite.verify_training(config)


def test_summary_is_read_only_and_does_not_report_macro(tmp_path, capsys):
    spec = suite.load_spec()
    root = tmp_path / "nonexistent"
    suite.summarize(spec, root)
    result = json.loads(capsys.readouterr().out)
    assert result["complete_arms"] == 0 and result["total_arms"] == 14
    assert result["matched_final_comparisons"] == []
    assert all(row["status"] == "PENDING" for row in result["rows"])
    assert not root.exists()


def test_audit_rejects_mismatching_existing_artifact(tmp_path):
    spec = suite.load_spec()
    method, regime = suite.arms(spec)[1]
    config = suite.train_config(spec, tmp_path, method, regime)
    output = Path(config.output_dir)
    output.mkdir(parents=True)
    path = output / "audit_test1319_counterfactual_max4096.json"
    path.write_text(json.dumps({"conditions": ["irrelevant"], "examples": 1319, "offset": 0}))
    with pytest.raises(RuntimeError, match="metadata"):
        suite.audit_one(spec, tmp_path, config, "counterfactual", 1319)


def test_retry_keeps_distinct_logs_and_preserves_metrics(tmp_path, monkeypatch):
    output = tmp_path / "arm"
    output.mkdir()
    metrics = output / "train_metrics.jsonl"
    metrics.write_text('{"step": 1}\n')
    config = output / "requested.json"
    config.write_text(json.dumps({"output_dir": str(output)}))
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        return type("Result", (), {"returncode": 1 if len(calls) == 1 else 0})()
    monkeypatch.setattr(suite.subprocess, "run", fake_run)
    monkeypatch.setattr(suite.time, "sleep", lambda seconds: None)
    suite.run_child(["python", "scripts/minimal_opsd_train.py", "--config", str(config)], tmp_path, "test")
    assert len(calls) == 2
    assert len(list((tmp_path / "attempt_logs").glob("*.log"))) == 2
    assert len(list(output.glob("train_metrics_before_attempt_*.jsonl"))) == 2
    assert metrics.read_text() == '{"step": 1}\n'


def test_submit_script_serializes_stages_and_limits_host_memory():
    script = (PATH.parent / "wolffe_submit_full.sh").read_text()
    assert "--mem=30G" in script
    assert "--array=0-6%1" in script and "--array=7-13%1" in script
    assert '--dependency="afterok:$opsd_job"' in script
    assert "smoke_success.json" in script
    assert "scancel" not in script


def _bash_path(path):
    value = Path(path).resolve().as_posix()
    return f"/{value[0].lower()}{value[2:]}" if len(value) > 1 and value[1] == ":" else value


def _mock_submission(root, action, scenario="ok"):
    bash = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash is unavailable")
    env = dict(os.environ, FULL_ROOT=_bash_path(root), TEST_SCENARIO=scenario,
               TEST_SUBMIT=_bash_path(PATH.parent / "wolffe_submit_full.sh"), TEST_ACTION=action)
    # These shell functions replace the cluster commands. No real remote/Slurm call is made.
    code = r'''
id() { printf '22173342\n'; }
squeue() { return 0; }
sbatch() {
    printf '%s %s\n' "$FULL_ACTION" "$*" >> "$FULL_ROOT/mock_calls.txt"
    if [[ "$TEST_SCENARIO" == fail ]]; then printf 'MOCK submission rejected\n' >&2; return 1; fi
    local count
    count="$(wc -l < "$FULL_ROOT/mock_calls.txt")"
    printf '%s\n' "$((1000 + count))"
}
export -f id squeue sbatch
bash "$TEST_SUBMIT" "$TEST_ACTION"
'''
    return subprocess.run([str(bash), "--noprofile", "--norc", "-c", code], env=env,
                          text=True, capture_output=True)


def test_mock_slurm_submission_dependencies_and_exports(tmp_path):
    (tmp_path / "smoke_success.json").write_text('{"status":"SMOKE_PASS"}')
    result = _mock_submission(tmp_path, "full")
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "mock_calls.txt").read_text().splitlines()
    assert len(calls) == 3 and calls[0].startswith("gate ")
    assert calls[1].startswith("run ") and "--dependency=afterok:1001" in calls[1]
    assert "--array=0-6%1" in calls[1]
    assert "--dependency=afterok:1002" in calls[2] and "--array=7-13%1" in calls[2]
    assert len(list((tmp_path / "receipts").glob("*.tsv"))) == 3


def test_mock_slurm_refuses_full_before_smoke(tmp_path):
    result = _mock_submission(tmp_path, "full")
    assert result.returncode != 0
    assert not (tmp_path / "mock_calls.txt").exists()


def test_mock_rejected_sbatch_does_not_print_fake_job_or_receipt(tmp_path):
    result = _mock_submission(tmp_path, "smoke", scenario="fail")
    assert result.returncode != 0
    assert "Submitted job" not in result.stdout
    assert not list((tmp_path / "receipts").glob("*.tsv"))
