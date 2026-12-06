import asyncio

import pytest

from llm_lens.models.base import ModelAdapterError
from llm_lens.models.fake import FakeModelAdapter
from llm_lens.schemas.generation_config import GenerationConfig


def test_returns_configured_response() -> None:
    adapter = FakeModelAdapter({"Say hello": "Hello!"})

    result = asyncio.run(adapter.generate("Say hello", GenerationConfig()))

    assert result.content == "Hello!"
    assert result.provider == "fake"
    assert result.model == "fake-model"
    assert result.latency_ms == 0


def test_raises_error_when_prompt_is_missing() -> None:
    adapter = FakeModelAdapter({})

    with pytest.raises(ModelAdapterError, match="No fake response"):
        asyncio.run(adapter.generate("Unknown prompt", GenerationConfig()))
