from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any
import warnings

from .torch_bootstrap import bootstrap_torch_dlls

bootstrap_torch_dlls()
import torch
import torch.nn.functional as functional
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ExperimentConfig
from .prompts import encode_prompt


@dataclass(slots=True)
class ScoredResponse:
    logits: torch.Tensor
    hidden: torch.Tensor


@dataclass(slots=True)
class LayerScoredResponse:
    hidden_by_layer: dict[int, torch.Tensor]


def response_prediction_slice(prompt_length: int, response_length: int) -> slice:
    """Positions whose causal states predict each generated response token."""
    if prompt_length < 1 or response_length < 0:
        raise ValueError("Invalid prompt or response length")
    start = prompt_length - 1
    return slice(start, start + response_length)


def forward_kl_per_token(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    token_chunk_size: int = 128,
) -> torch.Tensor:
    """Compute full-vocabulary forward KL with bounded temporary memory.

    Checkpoint each token chunk so backward recomputes its probabilities instead
    of keeping several float32 [all response tokens, vocabulary] tensors alive.
    No tokens or vocabulary entries are dropped, and the loss stays float32.
    """
    if teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"Teacher/student logits differ: {teacher_logits.shape} vs {student_logits.shape}"
        )
    if token_chunk_size < 1:
        raise ValueError("token_chunk_size must be positive")

    def chunk_kl(teacher: torch.Tensor, student: torch.Tensor) -> torch.Tensor:
        teacher_log_prob = functional.log_softmax(teacher.float(), dim=-1)
        student_log_prob = functional.log_softmax(student.float(), dim=-1)
        teacher_prob = teacher_log_prob.exp()
        return (teacher_prob * (teacher_log_prob - student_log_prob)).sum(dim=-1)

    teacher_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1])
    student_flat = student_logits.reshape(-1, student_logits.shape[-1])
    values = []
    for start in range(0, teacher_flat.shape[0], token_chunk_size):
        teacher_chunk = teacher_flat[start : start + token_chunk_size]
        student_chunk = student_flat[start : start + token_chunk_size]
        if torch.is_grad_enabled() and (
            teacher_chunk.requires_grad or student_chunk.requires_grad
        ):
            value = checkpoint(
                chunk_kl,
                teacher_chunk,
                student_chunk,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            value = chunk_kl(teacher_chunk, student_chunk)
        values.append(value)
    if not values:
        return teacher_logits.float().sum(dim=-1) * 0.0
    return torch.cat(values).reshape(teacher_logits.shape[:-1])


class ModelRuntime:
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        model_family: str,
        enable_thinking: bool | None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model_family = model_family
        self.enable_thinking = enable_thinking

    @classmethod
    def load(
        cls,
        model_name: str,
        *,
        config: ExperimentConfig | None = None,
        attach_lora: bool = False,
        adapter_path: str | None = None,
        enable_thinking: bool | None = None,
    ) -> "ModelRuntime":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = bool(config.bf16 if config else True) and device.type == "cuda"
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        except Exception as fast_tokenizer_error:
            warnings.warn(
                "Fast tokenizer failed to load; falling back to the compatible "
                f"slow tokenizer: {fast_tokenizer_error}",
                RuntimeWarning,
                stacklevel=2,
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            # torch_dtype also supports Qwen3's minimum Transformers 4.51;
            # the newer dtype alias is not understood by every 4.x release.
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)

        if attach_lora:
            if config is None:
                raise ValueError("attach_lora requires an ExperimentConfig")
            if adapter_path:
                from peft import PeftModel

                model = PeftModel.from_pretrained(
                    model, adapter_path, is_trainable=True
                ).to(device)
            else:
                lora = LoraConfig(
                    task_type="CAUSAL_LM",
                    r=config.lora_rank,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    target_modules=list(config.lora_targets),
                    bias="none",
                )
                model = get_peft_model(model, lora)
            if config.gradient_checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                model.enable_input_require_grads()
            model.config.use_cache = False
        elif adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path).to(device)

        model_family = model_name.split("/")[-1]
        resolved_thinking = (
            config.enable_thinking if config is not None else enable_thinking
        )
        return cls(model, tokenizer, device, model_family, resolved_thinking)

    def adapter_context(self, enabled: bool):
        if enabled or not hasattr(self.model, "disable_adapter"):
            return nullcontext()
        return self.model.disable_adapter()

    def prompt_ids(self, prompt: str) -> torch.Tensor:
        return encode_prompt(
            self.tokenizer,
            prompt,
            device=self.device,
            enable_thinking=self.enable_thinking,
        )

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        adapter_enabled: bool = True,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int | None = None,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, str]:
        input_ids = self.prompt_ids(prompt)
        attention_mask = torch.ones_like(input_ids)
        was_training = self.model.training
        self.model.eval()
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if greedy:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
            )
            if top_k is not None:
                kwargs["top_k"] = top_k
        with torch.no_grad(), self.adapter_context(adapter_enabled):
            generated = self.model.generate(**kwargs)
        if was_training:
            self.model.train()
        response_ids = generated[:, input_ids.shape[1] :]
        text = self.tokenizer.decode(response_ids[0], skip_special_tokens=True)
        return response_ids.detach(), text

    def score_response(
        self,
        prompt: str,
        response_ids: torch.Tensor,
        *,
        max_sequence_length: int,
        adapter_enabled: bool,
        require_grad: bool,
    ) -> ScoredResponse:
        prompt_ids = self.prompt_ids(prompt)
        available = max_sequence_length - prompt_ids.shape[1]
        if available < 1:
            raise ValueError("Prompt is too long for max_sequence_length")
        response = response_ids[:, :available].to(self.device)
        full_ids = torch.cat((prompt_ids, response), dim=1)
        attention_mask = torch.ones_like(full_ids)
        response_slice = response_prediction_slice(prompt_ids.shape[1], response.shape[1])

        grad_context = nullcontext() if require_grad else torch.no_grad()
        was_training = self.model.training
        if not require_grad:
            self.model.eval()
        with grad_context, self.adapter_context(adapter_enabled):
            outputs = self.model(
                input_ids=full_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        if was_training and not require_grad:
            self.model.train()
        logits = outputs.logits[:, response_slice, :].squeeze(0)
        hidden = outputs.hidden_states[-1][:, response_slice, :].squeeze(0)
        return ScoredResponse(logits=logits, hidden=hidden)

    def score_response_layers(
        self,
        prompt: str,
        response_ids: torch.Tensor,
        *,
        max_sequence_length: int,
        layer_indices: list[int] | tuple[int, ...],
        adapter_enabled: bool = False,
    ) -> LayerScoredResponse:
        """Score rollout-aligned causal states without materializing vocabulary logits.

        Layer 0 is the embedding output and layer ``num_hidden_layers`` is the
        final normalized hidden state. Returned position ``t`` is the state
        whose logits would predict rollout token ``y_t``.
        """
        prompt_ids = self.prompt_ids(prompt)
        available = max_sequence_length - prompt_ids.shape[1]
        if available < 1:
            raise ValueError("Prompt is too long for max_sequence_length")
        response = response_ids[:, :available].to(self.device)
        full_ids = torch.cat((prompt_ids, response), dim=1)
        attention_mask = torch.ones_like(full_ids)
        response_slice = response_prediction_slice(prompt_ids.shape[1], response.shape[1])

        base_model = (
            self.model.get_base_model()
            if hasattr(self.model, "get_base_model")
            else self.model
        )
        backbone = getattr(base_model, "model", None)
        if backbone is None:
            raise TypeError("Model does not expose a transformer backbone as .model")

        was_training = self.model.training
        self.model.eval()
        with torch.no_grad(), self.adapter_context(adapter_enabled):
            outputs = backbone(
                input_ids=full_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        if was_training:
            self.model.train()
        hidden_states = outputs.hidden_states
        selected: dict[int, torch.Tensor] = {}
        for layer_index in layer_indices:
            if not 0 <= layer_index < len(hidden_states):
                raise IndexError(
                    f"Layer {layer_index} outside hidden-state range 0..{len(hidden_states)-1}"
                )
            selected[layer_index] = hidden_states[layer_index][
                :, response_slice, :
            ].squeeze(0)
        return LayerScoredResponse(hidden_by_layer=selected)
