import asyncio
from unittest.mock import AsyncMock

from ollama import ChatResponse

from llm_lens.models.ollama import OllamaAdapter
from llm_lens.schemas.generation_config import GenerationConfig


def test_sends_config_and_maps_ollama_response() -> None:
    client = AsyncMock()
    client.chat.return_value = ChatResponse(
        model="qwen3:4b",
        message={"role": "assistant", "content": "Hello!"},
        total_duration=25_000_000,
        prompt_eval_count=3,
        eval_count=2,
    )
    adapter = OllamaAdapter(model="qwen3:4b", client=client)

    result = asyncio.run(
        adapter.generate(
            "Say hello",
            GenerationConfig(temperature=0.2, max_output_tokens=64),
        )
    )

    assert result.content == "Hello!"
    assert result.provider == "ollama"
    assert result.model == "qwen3:4b"
    assert result.latency_ms == 25
    assert result.input_tokens == 3
    assert result.output_tokens == 2

    client.chat.assert_awaited_once_with(
        model="qwen3:4b",
        messages=[{"role": "user", "content": "Say hello"}],
        options={"temperature": 0.2, "num_predict": 64},
        stream=False,
    )
