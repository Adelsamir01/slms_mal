"""Inference for open-weight SLMs via Hugging Face transformers."""
from __future__ import annotations

import logging
from typing import Any

from .registry import get_model_spec

LOG = logging.getLogger(__name__)

# Lazy-loaded model and tokenizer per model name
_CACHE: dict[str, tuple[Any, Any]] = {}

def load_model(model_name: str, device: str | None = None):
    """Load HF model and tokenizer by short name. Cached per process."""
    if model_name in _CACHE:
        return _CACHE[model_name]
    spec = get_model_spec(model_name)
    hf_id = spec.get("hf_id")
    if not hf_id:
        raise ValueError(f"Model {model_name} has no hf_id (API-only?)")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError("Install transformers and torch: pip install transformers torch") from e
    # Default to CPU for robustness; allow explicit override.
    dev = device or "cpu"
    LOG.info("Loading %s (%s) on %s", model_name, hf_id, dev)
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
        device_map="auto" if dev == "cuda" else None,
        trust_remote_code=True,
    )
    if dev == "cpu" and getattr(model, "device", None) is None:
        model = model.to(dev)
    _CACHE[model_name] = (model, tokenizer)
    return model, tokenizer

def generate(
    model_name: str,
    prompt: str,
    *,
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
    do_sample: bool = False,
    schema_hint: str | None = None,
    device: str | None = None,
) -> str:
    """
    Generate completion for prompt. Returns raw string (call parse_correct_answers on result).
    schema_hint can be passed for guided decode if supported; currently ignored.
    """
    model, tokenizer = load_model(model_name, device=device)
    try:
        import torch
    except ImportError:
        raise ImportError("torch required")
    # Chat template if available (instruct models)
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        messages = [{"role": "user", "content": prompt}]
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            text = prompt
    else:
        text = prompt
    # Respect model context limits to avoid index errors / OOM.
    max_len = getattr(tokenizer, "model_max_length", 4096)
    if not isinstance(max_len, int) or max_len <= 0 or max_len > 4096:
        max_len = 4096
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
    if hasattr(model, "device"):
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    # Do not exceed the model's maximum context window during generation.
    allowed_new = max_len - input_len
    effective_new = max_new_tokens
    if allowed_new > 0:
        effective_new = min(max_new_tokens, allowed_new)
    else:
        effective_new = 1
    gen_kw: dict[str, Any] = {
        "max_new_tokens": effective_new,
        "pad_token_id": tokenizer.eos_token_id or tokenizer.pad_token_id,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kw["temperature"] = temperature
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kw)
    # Decode only new tokens
    reply = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    return reply.strip()
