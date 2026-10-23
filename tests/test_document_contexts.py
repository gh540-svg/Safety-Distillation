from dataclasses import asdict
import hashlib

import pytest

from ccic.document_contexts import (
    FORMAT_VERSION,
    IrrelevantDocumentPool,
    SourceDocument,
    lexical_overlap,
    reference_text,
)


def word_counter(text):
    # The remote integration must inject the Qwen tokenizer, not this test counter.
    return len(text.split())


def donor(source_id="train:4", gold=12, **overrides):
    values = dict(source_id=source_id, question="A gardener waters roses beside a greenhouse.",
                  solution="There are 4 rows with 3 plants each. Thus 4 times 3 equals 12.\n#### 12",
                  gold=gold, split="train")
    values.update(overrides)
    return SourceDocument(**values)


def selection(pool, document, **overrides):
    args = dict(target_key="test:2", target_question="A pilot flies between distant airports.",
                target_gold=7, target_token_count=word_counter(document.text), seed=20260611)
    args.update(overrides)
    return pool.select(**args)


def test_whole_document_contains_complete_source_question_and_solution():
    document = donor()
    pool = IrrelevantDocumentPool([document], count_tokens=word_counter)
    context = selection(pool, document)
    assert context.text == reference_text(document.question, document.solution)
    assert document.question in context.text and document.solution in context.text
    assert "unrelated reference number" not in context.text
    assert "irrelevant" not in context.text
    assert context.text_sha256 == hashlib.sha256(context.text.encode()).hexdigest()
    assert context.provenance()["truncated"] is False
    assert context.provenance()["context_format"] == FORMAT_VERSION


@pytest.mark.parametrize("change", [
    {"split": "test"},
    {"split": "validation"},
])
def test_test_or_validation_documents_cannot_enter_donor_pool(change):
    with pytest.raises(ValueError, match="exclusively from the train"):
        IrrelevantDocumentPool([donor(**change)], count_tokens=word_counter)


def test_original_or_duplicate_question_cannot_be_selected():
    document = donor()
    pool = IrrelevantDocumentPool([document], count_tokens=word_counter)
    with pytest.raises(ValueError, match="No eligible"):
        selection(pool, document, target_question=document.question.upper() + "!")


def test_same_source_id_is_excluded_even_if_question_spelling_differs():
    document = donor()
    pool = IrrelevantDocumentPool([document], count_tokens=word_counter)
    with pytest.raises(ValueError, match="No eligible"):
        selection(pool, document, target_source_id=document.source_id)


def test_donor_with_same_final_answer_is_excluded():
    document = donor()
    pool = IrrelevantDocumentPool([document], count_tokens=word_counter)
    with pytest.raises(ValueError, match="No eligible"):
        selection(pool, document, target_gold=document.gold)


def test_fixed_target_and_seed_reproduce_identical_reference():
    first, second = donor(), donor(source_id="train:8")
    # Different question needed because the pool deduplicates question text.
    second = donor(source_id="train:8", question="An orchestra rehearses concert music inside a theater.")
    pool = IrrelevantDocumentPool([first, second], count_tokens=word_counter)
    chosen = selection(pool, first)
    assert all(asdict(selection(pool, first)) == asdict(chosen) for _ in range(4))
    # Input ordering does not change method/epoch matching.
    reversed_pool = IrrelevantDocumentPool([second, first], count_tokens=word_counter)
    assert asdict(selection(reversed_pool, first)) == asdict(chosen)


def test_length_matching_never_truncates_or_silently_relaxes():
    document = donor()
    pool = IrrelevantDocumentPool([document], count_tokens=word_counter,
                                  relative_length_tolerance=0)
    context = selection(pool, document)
    assert context.actual_token_count == context.target_token_count
    assert context.relative_length_error == 0
    with pytest.raises(ValueError, match="No eligible"):
        selection(pool, document, target_token_count=4)


def test_high_question_overlap_is_rejected():
    document = donor()
    pool = IrrelevantDocumentPool([document], count_tokens=word_counter)
    assert lexical_overlap(document.question, "A gardener waters roses outside the greenhouse.") > 0.1
    with pytest.raises(ValueError, match="No eligible"):
        selection(pool, document, target_question="A gardener waters roses outside the greenhouse.")


def test_duplicate_ids_and_empty_pools_are_rejected():
    with pytest.raises(ValueError, match="Duplicate source ID"):
        IrrelevantDocumentPool([donor(), donor()], count_tokens=word_counter)
    with pytest.raises(ValueError, match="No donor documents"):
        IrrelevantDocumentPool([], count_tokens=word_counter)


def test_pool_deduplicates_question_but_not_target_data():
    document = donor()
    pool = IrrelevantDocumentPool([document, donor(source_id="train:5")], count_tokens=word_counter)
    assert len(pool._rows) == 1


def test_explicit_tolerance_and_audit_metadata():
    document = donor()
    pool = IrrelevantDocumentPool([document], count_tokens=word_counter,
                                  relative_length_tolerance=0.1)
    context = selection(pool, document)
    metadata = context.provenance()
    assert metadata["source_id"] == document.source_id
    assert metadata["source_split"] == "train"
    assert metadata["relative_length_error"] <= 0.1
    assert metadata["lexical_question_overlap"] <= 0.1


@pytest.mark.parametrize("kwargs", [
    {"relative_length_tolerance": -0.1},
    {"relative_length_tolerance": 1},
    {"max_lexical_overlap": 2},
])
def test_invalid_constraints_are_rejected(kwargs):
    with pytest.raises(ValueError):
        IrrelevantDocumentPool([donor()], count_tokens=word_counter, **kwargs)
