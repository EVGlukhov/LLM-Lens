import asyncio
from unittest.mock import AsyncMock

import pytest
from gigachat.exceptions import GigaChatException
from gigachat.models import ChatCompletionResponse, ChatMessage, ChatUsage

from llm_lens.models.base import ModelAdapterError
from llm_lens.models.gigachat import GigaChatAdapter
from llm_lens.schemas.generation_config import GenerationConfig


def test_sends_config_and_maps_response() -> None:
    client = AsyncMock()
    client.achat.create.return_value = ChatCompletionResponse(
        model="GigaChat-2",
        messages=[ChatMessage(role="assistant", content="Hello!")],
        usage=ChatUsage(input_tokens=5, output_tokens=2),
    )
    adapter = GigaChatAdapter(model="GigaChat-2", client=client)

    result = asyncio.run(
        adapter.generate(
            "Say hello",
            GenerationConfig(temperature=0.25, max_output_tokens=48),
        )
    )

    assert result.content == "Hello!"
    assert result.provider == "gigachat"
    assert result.model == "GigaChat-2"
    assert result.input_tokens == 5
    assert result.output_tokens == 2
    assert result.latency_ms >= 0

    client.achat.create.assert_awaited_once()
    request = client.achat.create.await_args.args[0]
    assert request.model == "GigaChat-2"
    assert request.messages[0].content[0].text == "Say hello"
    assert request.model_options.temperature == 0.25
    assert request.model_options.max_tokens == 48
    assert request.stream is False


def test_converts_gigachat_error_to_adapter_error() -> None:
    client = AsyncMock()
    client.achat.create.side_effect = GigaChatException("simulated failure")
    adapter = GigaChatAdapter(model="GigaChat-2", client=client)

    with pytest.raises(ModelAdapterError, match="simulated failure"):
        asyncio.run(adapter.generate("Say hello", GenerationConfig()))
