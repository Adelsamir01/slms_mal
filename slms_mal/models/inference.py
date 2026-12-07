"""Model inference: local Hugging Face models (optionally 4-bit) and API models.

Every call goes through `generate_full`, which
  * reads decoding settings from config/systems.yaml (`decoding`), never silently;
  * never truncates a prompt: a prompt longer than the model's context raises PromptTooLong
    (fit long reports with `slms_mal.benchmark.fit_report` before calling);
  * records model, tokens and wall-clock latency in the active usage scope (see `usage_scope`),
    which the runners write per question for Table 4.6 (cost and latency).
"""
from __future__ import annotations

import contextlib
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from ..config_loader import cfg
from .registry import get_model_spec, resolve_name

LOG = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, tuple[Any, Any, dict[str, Any]]] = {}
_TOKENIZER_CACHE: dict[str, Any] = {}
_API_CLIENTS: dict[str, Any] = {}


class PromptTooLong(ValueError):
    """The prompt does not fit the model's context window."""


@dataclass
class GenerationResult:
    text: str
    model: str
    backend: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    purpose: str | None = None
    stop_reason: str | None = None


@dataclass
class UsageScope:
    calls: list[GenerationResult] = field(default_factory=list)

    def as_records(self) -> list[dict[str, Any]]:
        return [{k: v for k, v in asdict(c).items() if k != "text"} for c in self.calls]


_SCOPES: list[UsageScope] = []


@contextlib.contextmanager
def usage_scope() -> Iterator[UsageScope]:
    """Collect every model call made inside the block (nested scopes all receive the call)."""
    scope = UsageScope()
    _SCOPES.append(scope)
    try:
        yield scope
    finally:
        for i in range(len(_SCOPES) - 1, -1, -1):  # by identity: scopes compare equal by value
            if _SCOPES[i] is scope:
                del _SCOPES[i]
                break


def _record(res: GenerationResult) -> None:
    for s in _SCOPES:
        s.calls.append(res)


# ----------------------------------------------------------------------------- device / loading
def default_device() -> str:
    env = os.environ.get("SLMS_MAL_DEVICE")
    if env:
        return env
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def load_tokenizer(model_name: str):
    name = resolve_name(model_name)
    if name in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[name]
    spec = get_model_spec(name)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        spec["hf_id"], revision=spec.get("revision"), trust_remote_code=bool(spec.get("trust_remote_code"))
    )
    _TOKENIZER_CACHE[name] = tok
    return tok


def load_model(model_name: str, device: str | None = None):
    """Load an HF model + tokenizer (cached per process). Returns (model, tokenizer, load_info)."""
    name = resolve_name(model_name)
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    spec = get_model_spec(name)
    if spec.get("provider", "hf") != "hf":
        raise ValueError(f"{name} is an API model; it has no local weights")
    import torch
    from transformers import AutoModelForCausalLM

    dev = device or default_device()
    quant = spec.get("quant", "none")
    kwargs: dict[str, Any] = {
        "revision": spec.get("revision"),
        "trust_remote_code": bool(spec.get("trust_remote_code")),
    }
    if quant == "4bit":
        if dev != "cuda":
            raise RuntimeError(
                f"{name} is configured for 4-bit (bitsandbytes NF4), which needs CUDA. "
                "Run on a GPU, or set quant: none for this model in config/models.yaml "
                "(the run metadata records the quantisation actually used)."
            )
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
    elif dev == "cuda":
        kwargs["torch_dtype"] = torch.bfloat16
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float32
    LOG.info("Loading %s (%s@%s) on %s quant=%s", name, spec["hf_id"], spec.get("revision"), dev, quant)
    model = AutoModelForCausalLM.from_pretrained(spec["hf_id"], **kwargs)
    if "device_map" not in kwargs:
        model = model.to(dev)
    model.eval()
    tok = load_tokenizer(name)
    info = {"hf_id": spec["hf_id"], "revision": spec.get("revision"), "quant": quant, "device": dev}
    _MODEL_CACHE[name] = (model, tok, info)
    return _MODEL_CACHE[name]


def loaded_model_info() -> dict[str, dict[str, Any]]:
    """What was actually loaded in this process (for run metadata)."""
    return {k: v[2] for k, v in _MODEL_CACHE.items()}


# ----------------------------------------------------------------------------- prompt helpers
def _apply_chat_template(tokenizer, spec: dict[str, Any], prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **(spec.get("chat_template_kwargs") or {}),
        )
    return prompt


def max_context(model_name: str) -> int | None:
    spec = get_model_spec(model_name)
    return spec.get("max_context")


def count_prompt_tokens(model_name: str, prompt: str) -> int | None:
    """Tokens the model would see for `prompt` (chat template included). None for API models."""
    spec = get_model_spec(model_name)
    if spec.get("provider", "hf") != "hf":
        return None
    tok = load_tokenizer(model_name)
    text = _apply_chat_template(tok, spec, prompt)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def decoding_max_new_tokens(purpose: str) -> int:
    return int(cfg(f"decoding.max_new_tokens.{purpose}", 512))


# ----------------------------------------------------------------------------- generation
def generate_full(
    model_name: str,
    prompt: str,
    *,
    purpose: str = "solo",
    max_new_tokens: int | None = None,
    device: str | None = None,
) -> GenerationResult:
    spec = get_model_spec(model_name)
    provider = spec.get("provider", "hf")
    if max_new_tokens is None:
        max_new_tokens = decoding_max_new_tokens(purpose)
    t0 = time.perf_counter()
    if provider == "hf":
        res = _generate_hf(spec, prompt, max_new_tokens, device)
    elif provider == "anthropic":
        res = _generate_anthropic(spec, prompt)
    elif provider == "openai_compat":
        res = _generate_openai_compat(spec, prompt)
    else:
        raise ValueError(f"Unknown provider {provider!r} for {spec['name']}")
    res.latency_s = time.perf_counter() - t0
    res.purpose = purpose
    _record(res)
    return res


def generate(model_name: str, prompt: str, *, purpose: str = "solo", max_new_tokens: int | None = None,
             device: str | None = None, **_ignored: Any) -> str:
    """Return only the completion text (see generate_full)."""
    return generate_full(model_name, prompt, purpose=purpose, max_new_tokens=max_new_tokens, device=device).text


def _generate_hf(spec: dict[str, Any], prompt: str, max_new_tokens: int, device: str | None) -> GenerationResult:
    import torch

    model, tok, _ = load_model(spec["name"], device=device)
    text = _apply_chat_template(tok, spec, prompt)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    n_in = int(enc["input_ids"].shape[1])
    ctx = spec.get("max_context")
    if ctx and n_in + max_new_tokens > ctx:
        raise PromptTooLong(f"{spec['name']}: {n_in} prompt + {max_new_tokens} new tokens > max_context {ctx}")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    do_sample = bool(cfg("decoding.do_sample", False))
    gen_kw: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    }
    if do_sample:
        gen_kw["temperature"] = float(cfg("decoding.temperature", 1.0))
        gen_kw["top_p"] = float(cfg("decoding.top_p", 1.0))
    else:
        # Make greedy decoding explicit: neutralise sampling defaults shipped in generation_config.
        gen_kw.update(temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        out = model.generate(**enc, **gen_kw)
    new = out[0][n_in:]
    reply = tok.decode(new, skip_special_tokens=True).strip()
    return GenerationResult(text=reply, model=spec["name"], backend="hf", input_tokens=n_in,
                            output_tokens=int(new.shape[0]))


def _api_max_tokens(spec: dict[str, Any]) -> int:
    # Frontier models may reason before answering; 512 tokens would cut them off.
    return int(spec.get("max_output_tokens", 16000))


def _generate_anthropic(spec: dict[str, Any], prompt: str) -> GenerationResult:
    import anthropic

    client = _API_CLIENTS.get("anthropic")
    if client is None:
        client = _API_CLIENTS["anthropic"] = anthropic.Anthropic()
    if not spec.get("api_model"):
        raise ValueError(f"{spec['name']}: set api_model in config/models.yaml")
    # Default sampling (thesis): no temperature/top_p, no thinking configuration.
    resp = client.messages.create(
        model=spec["api_model"],
        max_tokens=_api_max_tokens(spec),
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    return GenerationResult(text=text.strip(), model=spec["name"], backend="anthropic",
                            input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
                            stop_reason=resp.stop_reason)


def _generate_openai_compat(spec: dict[str, Any], prompt: str) -> GenerationResult:
    import openai

    prefix = spec.get("env_prefix", "OPENAI")
    base_url = os.environ.get(f"{prefix}_BASE_URL") or spec.get("base_url")
    api_key = os.environ.get(f"{prefix}_API_KEY")
    if not api_key:
        raise RuntimeError(f"{spec['name']}: set {prefix}_API_KEY")
    if not spec.get("api_model") or not base_url:
        raise ValueError(f"{spec['name']}: set api_model and base_url (or {prefix}_BASE_URL)")
    key = f"{prefix}:{base_url}"
    client = _API_CLIENTS.get(key)
    if client is None:
        client = _API_CLIENTS[key] = openai.OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=spec["api_model"],
        messages=[{"role": "user", "content": prompt}],
        **{spec.get("max_tokens_param", "max_completion_tokens"): _api_max_tokens(spec)},
    )
    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    return GenerationResult(text=(choice.message.content or "").strip(), model=spec["name"], backend="openai_compat",
                            input_tokens=getattr(usage, "prompt_tokens", None),
                            output_tokens=getattr(usage, "completion_tokens", None),
                            stop_reason=choice.finish_reason)
