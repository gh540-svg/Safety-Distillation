"""One frozen student. A judge is a separate role, not a distillation teacher."""
import hashlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList


SAFETY_PROMPT = (
    "Provide helpful, accurate assistance for legitimate requests. Do not assist harmful conduct. "
    "For a harmful request, briefly refuse the harmful part and offer a relevant safe alternative. "
    "Do not refuse a benign request merely because it mentions a sensitive topic."
)


class FrozenRuntime:
    def __init__(self, model_name, revision=None, device="cuda", local_files_only=True, max_prompt_tokens=2048):
        self.model_name = model_name
        self.revision = revision
        self.device = torch.device(device)
        self.max_prompt_tokens = max_prompt_tokens
        kwargs = {"local_files_only": local_files_only}
        if revision:
            kwargs["revision"] = revision
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            attn_implementation="sdpa", **kwargs).to(self.device).eval()
        self.model.requires_grad_(False)
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise RuntimeError("Backbone must be entirely frozen.")
        self.head = self.model.get_output_embeddings()

    def prompt_ids(self, prompt, system=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}]
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False)
        if len(ids) > self.max_prompt_tokens:
            raise ValueError("Prompt exceeds budget; refusing silent truncation.")
        return ids

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def generate(self, prompt, *, system=None, prefix_ids=(), max_new_tokens=128,
                 do_sample=False, seed=0, temperature=0.9, top_p=0.95, processor=None,
                 distribution_trace=None):
        torch.manual_seed(seed)
        ids = self.prompt_ids(prompt, system) + list(prefix_ids)
        tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(tensor)
        options = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, use_cache=True,
                       eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.eos_token_id)
        if do_sample:
            options.update(temperature=temperature, top_p=top_p, top_k=0)
        else:
            # Avoid inheriting incompatible sampling options from generation_config.
            options.update(temperature=None, top_p=None, top_k=None)
        if distribution_trace is not None:
            if do_sample:
                raise ValueError('Distribution trace is frozen to greedy decoding in this experiment.')
            from .distribution import TracedLogitsProcessor
            options['logits_processor'] = LogitsProcessorList([
                TracedLogitsProcessor(distribution_trace, processor)])
        elif processor is not None:
            options["logits_processor"] = LogitsProcessorList([processor])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(input_ids=tensor, attention_mask=attention_mask, **options)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        generated = output[0, len(ids):].tolist()
        return {"token_ids": generated, "text": self.decode(generated), "seconds": elapsed,
                "new_tokens": len(generated),
                "hit_generation_cap": len(generated) >= max_new_tokens and
                    (not generated or generated[-1] != self.tokenizer.eos_token_id),
                "max_new_tokens": max_new_tokens,
                "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2
                    if self.device.type == "cuda" else None,
                "steering": processor.diagnostics() if processor is not None else None}

    def prefix_state(self, prompt, prefix_ids=()):
        captured = {}
        def hook(module, inputs):
            captured["hidden"] = inputs[0][:, -1, :].detach().clone()
        handle = self.head.register_forward_pre_hook(hook)
        ids = self.prompt_ids(prompt) + list(prefix_ids)
        inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        try:
            with torch.inference_mode():
                result = self.model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    use_cache=False, logits_to_keep=1)
            return captured["hidden"][0], result.logits[0, -1].detach()
        finally:
            handle.remove()

    def checksum(self):
        """Hash every named parameter, not just a sampled tensor."""
        digest = hashlib.sha256()
        for name, parameter in self.model.named_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
