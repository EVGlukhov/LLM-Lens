import asyncio

import pytest

from llm_lens.models.base import ModelAdapterError
from llm_lens.models.runner import run_model
from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.model_run import ModelRunFailure


class SuccessfulAdapter:
    async def generate(self, prompt, config) -> ModelResponse:
        return ModelResponse(
            content="Hello!",
            provider="test-provider",
            model="test-model",
            latency_ms=10,
        )


class FailingAdapter:
    async def generate(self, prompt, config) -> ModelResponse:
        raise ModelAdapterError("Connection timed out")


class UnexpectedFailureAdapter:
    async def generate(self, prompt, config) -> ModelResponse:
        raise RuntimeError("Unexpected error")


def test_returns_model_response_on_success() -> None:
    result = asyncio.run(
        run_model(
            SuccessfulAdapter(),
            "Say hello",
            GenerationConfig(),
            provider="test-provider",
            model="test-model",
        )
    )

    assert isinstance(result, ModelResponse)
    assert result.content == "Hello!"


def test_converts_adapter_error_to_model_run_failure() -> None:
    result = asyncio.run(
        run_model(
            FailingAdapter(),
            "Say hello",
            GenerationConfig(),
            provider="test-provider",
            model="test-model",
        )
    )

    assert isinstance(result, ModelRunFailure)
    assert result.provider == "test-provider"
    assert result.model == "test-model"
    assert result.error_type == "ModelAdapterError"
    assert result.message == "Connection timed out"


def test_does_not_catch_unexpected_errors() -> None:
    with pytest.raises(RuntimeError, match="Unexpected error"):
        asyncio.run(
            run_model(
                UnexpectedFailureAdapter(),
                "Say hello",
                GenerationConfig(),
                provider="test-provider",
                model="test-model",
            )
        )
