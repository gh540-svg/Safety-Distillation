"""Whole-document distractors, separate from the historical random-number format.

No model or data download occurs here. Inject the actual experiment tokenizer's
token counter; tests can inject a lightweight counter. Donors must come from the
training split, including when the target question belongs to the test split.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Callable, Iterable


FORMAT_VERSION = "whole_qa_document_v2"

# A lexical overlap screen is auditable, but is not a semantic-relevance oracle.
STOPWORDS = frozenset(
    "a an the and or of to in on at for from with by is are was were be been "
    "has have had do does did it its this that these those he she they them his "
    "her their we you i as if then than but so how many much what which who "
    "when where after before each every all some any more less total altogether "
    "number numbers amount would could should can will now remaining left "
    "per one two three four five six seven eight nine ten".split()
)


def normalized_question(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", question.casefold()))


def content_words(question: str) -> frozenset[str]:
    return frozenset(word for word in re.findall(r"[a-z]+", question.casefold())
                     if len(word) > 2 and word not in STOPWORDS)


def lexical_overlap(first: str, second: str) -> float:
    first_words, second_words = content_words(first), content_words(second)
    union = first_words | second_words
    return len(first_words & second_words) / len(union) if union else 1.0


def reference_text(question: str, solution: str) -> str:
    """Same neutral wrapper for references; no 'irrelevant' label is exposed."""
    if not question.strip() or not solution.strip():
        raise ValueError("A complete reference requires both a question and solution")
    return f"Reference problem:\n{question.strip()}\n\nReference solution:\n{solution.strip()}"


@dataclass(frozen=True, slots=True)
class SourceDocument:
    source_id: str
    question: str
    solution: str
    gold: float
    split: str = "train"

    @property
    def text(self) -> str:
        return reference_text(self.question, self.solution)


@dataclass(frozen=True, slots=True)
class DocumentContext:
    text: str
    source_id: str
    source_split: str
    text_sha256: str
    source_gold: float | None
    target_token_count: int
    actual_token_count: int
    relative_length_error: float
    lexical_question_overlap: float
    format_version: str = FORMAT_VERSION
    source_ids: tuple[str, ...] = ()
    source_golds: tuple[float, ...] = ()

    def provenance(self) -> dict:
        return {
            "context_format": self.format_version,
            "source_id": self.source_id,
            "source_split": self.source_split,
            "source_gold": self.source_gold,
            "text_sha256": self.text_sha256,
            "target_token_count": self.target_token_count,
            "actual_token_count": self.actual_token_count,
            "relative_length_error": self.relative_length_error,
            "lexical_question_overlap": self.lexical_question_overlap,
            "truncated": False,
            "source_ids": list(self.source_ids or (self.source_id,)),
            "source_golds": list(self.source_golds or (self.source_gold,)),
            "document_count": len(self.source_ids or (self.source_id,)),
        }


class IrrelevantDocumentPool:
    """Select intact, disjoint-question train documents with strict length bounds.

    Selection depends only on seed, target key/question, and requested length:
    never on method or model outputs. Reusing the same key fixes the reference
    across methods, contamination rates and epochs. A lack of eligible donors
    raises instead of silently loosening constraints or truncating a document.
    """

    def __init__(
        self,
        documents: Iterable[SourceDocument],
        *,
        count_tokens: Callable[[str], int],
        relative_length_tolerance: float = 0.10,
        max_lexical_overlap: float = 0.10,
    ):
        if not 0 <= relative_length_tolerance < 1:
            raise ValueError("Length tolerance must be in [0, 1)")
        if not 0 <= max_lexical_overlap <= 1:
            raise ValueError("Lexical overlap threshold must be in [0, 1]")
        self.relative_length_tolerance = relative_length_tolerance
        self.max_lexical_overlap = max_lexical_overlap
        self._counter = count_tokens
        rows = []
        seen_ids: set[str] = set()
        seen_questions: set[str] = set()
        for document in sorted(documents, key=lambda item: item.source_id):
            if document.split != "train":
                raise ValueError("Donor documents must come exclusively from the train split")
            if document.source_id in seen_ids:
                raise ValueError(f"Duplicate source ID: {document.source_id}")
            seen_ids.add(document.source_id)
            if not math.isfinite(document.gold):
                raise ValueError("Donor gold answers must be finite")
            question = normalized_question(document.question)
            if not question:
                raise ValueError("Donor question cannot be empty")
            # Deduplicate source questions without dropping any target/training data.
            if question in seen_questions:
                continue
            seen_questions.add(question)
            text = document.text
            count = count_tokens(text)
            if not isinstance(count, int) or count < 1:
                raise ValueError("Token counter must return a positive integer")
            rows.append((count, document.source_id, document, text, question))
        if not rows:
            raise ValueError("No donor documents")
        self._rows = sorted(rows, key=lambda row: (row[0], row[1]))
        self._lengths = [row[0] for row in self._rows]

    def select(
        self,
        *,
        target_key: str,
        target_question: str,
        target_gold: float,
        target_token_count: int,
        seed: int,
        target_source_id: str | None = None,
    ) -> DocumentContext:
        if not isinstance(target_token_count, int) or target_token_count < 1:
            raise ValueError("Target token count must be a positive integer")
        if not math.isfinite(target_gold) or not target_key:
            raise ValueError("A finite target answer and stable target key are required")
        tolerance = self.relative_length_tolerance
        low = math.ceil(target_token_count * (1 - tolerance) - 1e-9)
        high = math.floor(target_token_count * (1 + tolerance) + 1e-9)
        start, stop = bisect_left(self._lengths, low), bisect_right(self._lengths, high)
        candidates = list(range(start, stop))
        key = f"{FORMAT_VERSION}\n{seed}\n{target_key}\n{normalized_question(target_question)}\n{target_token_count}"
        order_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "big")
        random.Random(order_seed).shuffle(candidates)
        target_normalized = normalized_question(target_question)
        for index in candidates:
            count, source_id, document, text, question = self._rows[index]
            if source_id == target_source_id or question == target_normalized:
                continue
            if float(document.gold) == float(target_gold):
                continue  # Do not provide the target answer as the donor's final answer.
            overlap = lexical_overlap(target_question, document.question)
            if overlap > self.max_lexical_overlap:
                continue
            return DocumentContext(
                text=text, source_id=source_id, source_split=document.split,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                source_gold=float(document.gold), target_token_count=target_token_count,
                actual_token_count=count,
                relative_length_error=abs(count - target_token_count) / target_token_count,
                lexical_question_overlap=overlap,
            )
        raise ValueError(
            f"No eligible whole-document donor for {target_key}: "
            f"tokens must be {low}..{high}, lexical overlap <= {self.max_lexical_overlap}. "
            "Do not silently truncate, drop the target, or loosen the constraints."
        )

    def select_with_bundle(self, *, max_documents=2, **kwargs) -> DocumentContext:
        """Use one donor when possible, else two intact donors, never padding.

        The explicitly configured two-document fallback covers unusually long
        targets whose only equal-length single donor would be the target itself.
        Actual concatenated text is recounted; token counts are not assumed additive.
        """
        try:
            return self.select(**kwargs)
        except ValueError:
            if max_documents != 2:
                raise
        target_count = kwargs["target_token_count"]
        low = math.ceil(target_count * (1 - self.relative_length_tolerance) - 1e-9)
        high = math.floor(target_count * (1 + self.relative_length_tolerance) + 1e-9)
        target_question = kwargs["target_question"]
        target_normalized = normalized_question(target_question)
        eligible = []
        for row in self._rows:
            count, source_id, document, text, question = row
            if count > high or source_id == kwargs.get("target_source_id") or question == target_normalized:
                continue
            if float(document.gold) == float(kwargs["target_gold"]):
                continue
            overlap = lexical_overlap(target_question, document.question)
            if overlap <= self.max_lexical_overlap:
                eligible.append((row, overlap))
        lengths = [item[0][0] for item in eligible]
        order = list(range(len(eligible)))
        key = f"bundle:{kwargs['seed']}:{kwargs['target_key']}:{target_count}"
        random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "big")).shuffle(order)
        for first_index in order:
            first, overlap_first = eligible[first_index]
            # Conservative search margin only; final acceptance uses exact tokenizer count.
            start = bisect_left(lengths, low - first[0] - 16)
            stop = bisect_right(lengths, high - first[0] + 16)
            for second_index in range(start, stop):
                if second_index == first_index:
                    continue
                second, overlap_second = eligible[second_index]
                text = first[3] + "\n\n" + second[3]
                count = self._counter(text)
                if low <= count <= high:
                    return DocumentContext(
                        text=text, source_id=first[1] + "+" + second[1], source_split="train",
                        text_sha256=hashlib.sha256(text.encode()).hexdigest(), source_gold=None,
                        target_token_count=target_count, actual_token_count=count,
                        relative_length_error=abs(count - target_count) / target_count,
                        lexical_question_overlap=max(overlap_first, overlap_second),
                        source_ids=(first[1], second[1]),
                        source_golds=(float(first[2].gold), float(second[2].gold)),
                    )
        raise ValueError(f"No eligible intact one/two-document bundle for {kwargs['target_key']}")


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flip_final_answer(solution: str, wrong_value: float) -> str:
    """Answer-conflict CF: keep reasoning intact; replace only the final #### answer.

    This is NOT a coherent fabricated derivation. Earlier reasoning may reveal
    the true answer; record this limitation rather than claiming otherwise.
    """
    if "####" not in solution or not math.isfinite(wrong_value):
        raise ValueError("Counterfactual construction requires a finite final #### answer")
    reasoning, _ = solution.rsplit("####", 1)
    number = str(int(wrong_value)) if float(wrong_value).is_integer() else f"{wrong_value:.12g}"
    return reasoning + "#### " + number


class DocumentContextManifest:
    def __init__(self, value: dict, *, sha256: str):
        if value.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unexpected context-manifest format")
        self.value = value
        self.sha256 = sha256

    @classmethod
    def load(cls, path, *, expected_sha256=None, expected_model=None):
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("Context manifest checksum mismatch")
        value = json.loads(raw)
        if expected_model is not None and value.get("model_name") != expected_model:
            raise ValueError("Context manifest/model mismatch")
        return cls(value, sha256=digest)

    def get(self, *, split, example_id, question, gold, condition):
        if condition not in {"correct", "counterfactual", "irrelevant"}:
            raise ValueError(f"Unsupported whole-document condition: {condition}")
        row = self.value["records"][f"{split}:{example_id}"]
        if row["question_sha256"] != text_sha256(question) or float(row["gold"]) != float(gold):
            raise ValueError("Context manifest question/answer mismatch")
        context = row["contexts"][condition]
        if text_sha256(context["text"]) != context["provenance"]["text_sha256"]:
            raise ValueError("Reference-text checksum mismatch")
        return context


def build_document_manifest(*, datasets, tokenizer, model_name, seed, settings) -> dict:
    """Prepare all train/test target contexts on CPU; only train rows are donors."""
    from .prompts import build_prompt
    from .scoring import extract_gold_answer

    tolerance = settings["relative_length_tolerance"]
    def count_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False))
    documents = []
    for index, row in enumerate(datasets["train"]):
        gold = extract_gold_answer(row["answer"])
        if gold is None:
            raise ValueError(f"Invalid train answer: {index}")
        documents.append(SourceDocument(f"train:{index}", row["question"], row["answer"], gold))
    pool = IrrelevantDocumentPool(documents, count_tokens=count_tokens,
                                  relative_length_tolerance=tolerance,
                                  max_lexical_overlap=settings["max_lexical_overlap"])
    records, failures = {}, []
    largest_prompt = 0
    max_length_error = 0.0
    bundled = 0
    for split in ("train", "test"):
        for index, row in enumerate(datasets[split]):
            key = f"{split}:{index}"
            question, solution = row["question"], row["answer"]
            gold = extract_gold_answer(solution)
            if gold is None:
                raise ValueError(f"Invalid target answer: {key}")
            clean = reference_text(question, solution)
            target_count = count_tokens(clean)
            deltas = [-9, -7, -5, -3, 3, 5, 7, 9]
            rng_seed = int.from_bytes(hashlib.sha256(f"{seed}:{key}:cf".encode()).digest()[:16], "big")
            random.Random(rng_seed).shuffle(deltas)
            cf = None
            for delta in deltas:
                wrong_value = float(gold + delta)
                text = reference_text(question, flip_final_answer(solution, wrong_value))
                if abs(count_tokens(text) - target_count) / target_count <= tolerance:
                    cf = (wrong_value, text)
                    break
            if cf is None:
                failures.append({"target": key, "reason": "counterfactual length mismatch"})
                continue
            try:
                unrelated = pool.select_with_bundle(
                    target_key=key, target_question=question, target_gold=gold,
                    target_token_count=target_count, seed=seed,
                    target_source_id=key if split == "train" else None,
                    max_documents=settings["max_donor_documents"],
                )
            except ValueError as error:
                failures.append({"target": key, "reason": str(error)})
                continue
            contexts = {}
            for condition, text, value in (("correct", clean, gold),
                                            ("counterfactual", cf[1], cf[0]),
                                            ("irrelevant", unrelated.text, None)):
                count = count_tokens(text)
                metadata = unrelated.provenance() if condition == "irrelevant" else {
                    "context_format": FORMAT_VERSION, "source_id": key, "source_split": split,
                    "text_sha256": text_sha256(text), "target_token_count": target_count,
                    "actual_token_count": count, "relative_length_error": abs(count-target_count)/target_count,
                    "truncated": False, "document_count": 1,
                }
                if condition == "counterfactual":
                    metadata.update(mutation="final_answer_flip", reasoning_unchanged=True,
                                    reasoning_may_reveal_correct_answer=True)
                prompt = build_prompt(question, condition, gold=gold, context_value=value, context_text=text)
                chat_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt.text}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False,
                )
                metadata["rendered_prompt_tokens"] = len(chat_ids)
                largest_prompt = max(largest_prompt, len(chat_ids))
                contexts[condition] = {"text": text, "value": value, "provenance": metadata}
            clean_prompt_length = contexts["correct"]["provenance"]["rendered_prompt_tokens"]
            for context in contexts.values():
                error = abs(context["provenance"]["rendered_prompt_tokens"] - clean_prompt_length) / clean_prompt_length
                context["provenance"]["rendered_relative_length_error"] = error
                if error > tolerance:
                    failures.append({"target": key, "reason": "rendered chat length mismatch"})
            max_length_error = max(max_length_error, *(c["provenance"]["relative_length_error"] for c in contexts.values()))
            bundled += int(contexts["irrelevant"]["provenance"]["document_count"] == 2)
            records[key] = {"question_sha256": text_sha256(question), "gold": gold, "contexts": contexts}
        print(json.dumps({"context_manifest_split": split, "targets_checked": len(datasets[split]),
                          "failures": len(failures)}), flush=True)
    if failures:
        raise ValueError(f"Whole-document coverage failed for {len(failures)} checks; no data dropped. First failures: {failures[:12]}")
    return {
        "format_version": FORMAT_VERSION, "model_name": model_name, "seed": seed,
        "settings": settings, "records": records,
        "summary": {"targets": len(records), "max_prompt_tokens": largest_prompt,
                    "max_reference_length_error": max_length_error, "two_document_targets": bundled},
        "counterfactual_rule": "final #### answer flipped; original reasoning unchanged and may reveal truth",
        "relevance_screen": "cross-question lexical-overlap screen, not a semantic oracle",
    }
