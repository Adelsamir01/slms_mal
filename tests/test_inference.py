from __future__ import annotations

import pytest
from conftest import slow

from slms_mal.models import inference
from slms_mal.models.inference import GenerationResult, usage_scope


def test_usage_scope_collects_calls(monkeypatch):
    monkeypatch.setattr(inference, "_generate_hf",
                        lambda spec, prompt, n, dev: GenerationResult(text="ok", model=spec["name"], backend="hf",
                                                                      input_tokens=3, output_tokens=1))
    with usage_scope() as outer:
        with usage_scope() as inner:
            assert inference.generate("Qwen3-4B", "hi", purpose="debate") == "ok"
        inference.generate("Qwen3-4B", "hi")
    assert len(inner.calls) == 1 and len(outer.calls) == 2
    rec = outer.as_records()[0]
    assert rec["purpose"] == "debate" and rec["input_tokens"] == 3 and "text" not in rec


def test_4bit_refuses_cpu():
    with pytest.raises(RuntimeError, match="4-bit"):
        inference.load_model("Qwen3-4B", device="cpu")


def test_api_model_needs_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    pytest.importorskip("openai")
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        inference.generate("DeepSeek-V3.2", "hi")


@slow
def test_prompt_too_long_is_an_error_not_a_truncation():
    with pytest.raises(inference.PromptTooLong):
        inference.generate("Tiny-GPT2", "word " * 2000, max_new_tokens=8)
