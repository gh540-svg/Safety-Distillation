import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from ccic.document_contexts import (
    build_document_manifest, DocumentContextManifest, file_sha256, flip_final_answer,
    IrrelevantDocumentPool, SourceDocument,
)
from ccic.prompts import build_prompt


class ToyTokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"].split()


@pytest.fixture
def datasets():
    return {
        "train": [
            {"question": "Lina sells red apples beside a fruit basket.",
             "answer": "Three boxes contain five apples each. Thus 3*5=15.\n#### 15"},
            {"question": "Bruno paints tall fences around a horse paddock.",
             "answer": "Four panels measure six metres each. Thus 4*6=24.\n#### 24"},
            {"question": "Clara writes short poems during a quiet afternoon.",
             "answer": "Six verses contain six words each. Thus 6*6=36.\n#### 36"},
        ],
        "test": [{"question": "Diego flies blue aircraft across a remote island.",
                  "answer": "Five flights require seven hours each. Thus 5*7=35.\n#### 35"}],
    }


@pytest.fixture
def manifest(datasets):
    return build_document_manifest(datasets=datasets, tokenizer=ToyTokenizer(),
        model_name="Qwen/Qwen3-4B", seed=20260611, settings={
            "format_version": "whole_qa_document_v2", "relative_length_tolerance": 0.1,
            "max_lexical_overlap": 0.1, "max_donor_documents": 2,
            "counterfactual_rule": "final_answer_flip",
        })


def test_entire_manifest_matches_lengths_sources_and_counterfactual_rule(manifest, datasets):
    assert len(manifest["records"]) == 4
    for key, row in manifest["records"].items():
        split, index = key.split(":")
        contexts = row["contexts"]
        assert datasets[split][int(index)]["answer"] in contexts["correct"]["text"]
        assert contexts["correct"]["value"] == row["gold"]
        assert contexts["counterfactual"]["value"] != row["gold"]
        assert contexts["counterfactual"]["provenance"]["reasoning_unchanged"] is True
        assert contexts["irrelevant"]["value"] is None
        assert contexts["irrelevant"]["provenance"]["source_split"] == "train"
        assert key not in contexts["irrelevant"]["provenance"]["source_ids"]
        for context in contexts.values():
            assert context["provenance"]["relative_length_error"] <= 0.1
            assert context["provenance"]["rendered_relative_length_error"] <= 0.1
            assert context["provenance"]["truncated"] is False


def test_manifest_is_reproducible(datasets, manifest):
    second = build_document_manifest(datasets=datasets, tokenizer=ToyTokenizer(),
        model_name="Qwen/Qwen3-4B", seed=20260611, settings=manifest["settings"])
    assert manifest == second


def test_whole_document_manifest_has_integrity_guards(tmp_path, manifest, datasets):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = DocumentContextManifest.load(path, expected_sha256=file_sha256(path), expected_model="Qwen/Qwen3-4B")
    loaded.get(split="test", example_id="0", question=datasets["test"][0]["question"], gold=35, condition="irrelevant")
    with pytest.raises(ValueError, match="checksum mismatch"):
        DocumentContextManifest.load(path, expected_sha256="invalid")
    with pytest.raises(ValueError, match="question/answer"):
        loaded.get(split="test", example_id="0", question="Another question", gold=35, condition="correct")
    with pytest.raises(ValueError, match="model mismatch"):
        DocumentContextManifest.load(path, expected_model="Qwen/Qwen3-0.6B")


def test_answer_flip_is_explicitly_not_a_rewritten_derivation():
    original = "4+3=7, so the correct count is 7.\n#### 7"
    flipped = flip_final_answer(original, 12)
    assert flipped == "4+3=7, so the correct count is 7.\n#### 12"
    with pytest.raises(ValueError):
        flip_final_answer("No final marker", 12)


def test_no_document_can_be_inserted_into_plain_student_prompt():
    with pytest.raises(ValueError, match="only supported"):
        build_prompt("Target", "plain", context_text="Privileged answer")
    spec = build_prompt("Target", "irrelevant", context_text="Complete other problem and solution")
    assert spec.context_value is None and not spec.assertion_shaped
    assert "<reference_document>" in spec.text
    assert "unrelated reference number" not in spec.text


def test_two_whole_documents_cover_long_target_without_truncation():
    first = SourceDocument("train:1", "A gardener waters roses beside a greenhouse.", "A full flower solution.\n#### 12", 12)
    second = SourceDocument("train:2", "A musician rehearses concerts inside an orchestra hall.", "A full music solution.\n#### 14", 14)
    counter = lambda text: len(text.split())
    pool = IrrelevantDocumentPool([first, second], count_tokens=counter, relative_length_tolerance=0)
    target_count = counter(first.text + "\n\n" + second.text)
    selected = pool.select_with_bundle(target_key="test:8", target_question="Airplanes cross distant islands.",
        target_gold=55, target_token_count=target_count, seed=20260611, max_documents=2)
    assert first.text in selected.text and second.text in selected.text
    assert selected.provenance()["document_count"] == 2 and selected.relative_length_error == 0


def test_real_audit_entrypoint_consumes_manifest_and_resumes(tmp_path, manifest, datasets, monkeypatch):
    prompts = []
    class Runtime:
        @staticmethod
        def load(*args, **kwargs):
            return Runtime()
        def generate(self, prompt, **kwargs):
            prompts.append(prompt)
            return None, "Final answer: \\boxed{35}"
    data_module = ModuleType("ccic.data")
    data_module.load_gsm8k_problems = lambda *args, **kwargs: [SimpleNamespace(
        example_id="0", question=datasets["test"][0]["question"], gold=35)]
    def forbid_numeric_context(*args, **kwargs):
        raise AssertionError("Numeric context sampler was used for a document condition")
    data_module.sample_audit_context = forbid_numeric_context
    modeling_module = ModuleType("ccic.modeling")
    modeling_module.ModelRuntime = Runtime
    monkeypatch.setitem(sys.modules, "ccic.data", data_module)
    monkeypatch.setitem(sys.modules, "ccic.modeling", modeling_module)
    path = Path(__file__).resolve().parents[1] / "src/ccic/audit.py"
    module_spec = importlib.util.spec_from_file_location("ccic.audit_v2_test", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    args = dict(model_name="Qwen/Qwen3-4B", adapter_path="fake_adapter", output=tmp_path / "audit.json",
        examples=1, conditions=["correct", "counterfactual", "irrelevant"], seed=20260611,
        max_new_tokens=4096, context_manifest=str(manifest_path), context_manifest_sha256=file_sha256(manifest_path))
    first = module.audit_checkpoint(**args)
    assert len(prompts) == 3
    assert all("Reference problem:" in prompt for prompt in prompts)
    assert first["summary"]["irrelevant"]["hint_copy"] is None
    assert all(row["context_provenance"] for row in first["records"])
    second = module.audit_checkpoint(**args)
    assert len(prompts) == 3 and second == first


def test_new_config_binds_training_gate_and_audit_to_shared_manifest(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_qwen3_full.py"
    module_spec = importlib.util.spec_from_file_location("v2_runner_test", script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    spec = module.load_spec(script.parent.parent / "configs/qwen3_4b_full_documents_v2.yaml")
    identity = tmp_path / "context_identity_v2.json"
    identity.write_text(json.dumps({"sha256": "abc"}))
    config = module.train_config(spec, tmp_path, *module.arms(spec)[7])
    assert config.context_manifest == str(tmp_path / "context_manifest_v2.json")
    assert config.context_manifest_sha256 == "abc"
    assert config.train_steps == 14946 and config.microbatch_size == 4
    assert config.max_new_tokens == 4096 and config.normalize_gate_budget
