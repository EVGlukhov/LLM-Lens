import asyncio

import pytest

from llm_lens.models.base import ModelAdapterError
from llm_lens.models.runner import ModelTarget, run_benchmark, run_model
from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.model_run import ModelRunFailure
from llm_lens.schemas.test_case import TestCase as DatasetTestCase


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


class RecordingAdapter:
    def __init__(
        self, model: str, provider: str, calls: list[tuple[str, str]]
    ) -> None:
        self._model = model
        self._provider = provider
        self._calls = calls

    async def generate(
        self, prompt: str, config: GenerationConfig
    ) -> ModelResponse:
        self._calls.append((self._model, prompt))
        return ModelResponse(
            content=f"Answer from {self._model}",
            provider=self._provider,
            model=self._model,
            latency_ms=0,
        )


class SlowAdapter:
    async def generate(self, prompt, config) -> ModelResponse:
        await asyncio.sleep(0.1)
        return ModelResponse(
            content="Slow response",
            provider="slow-provider",
            model="slow-model",
            latency_ms=100,
        )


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


def test_runs_each_case_on_each_model_in_order() -> None:
    calls: list[tuple[str, str]] = []
    model_a = RecordingAdapter("model-a", "provider-a", calls)
    model_b = RecordingAdapter("model-b", "provider-b", calls)

    cases = [
        DatasetTestCase(
            id="rag-1",
            category="rag",
            input="Where is the company located?",
            context="The company is located in Berlin.",
        ),
        DatasetTestCase(
            id="qa-1", category="factual-qa", input="What is Python?"
        ),
    ]
    models = [
        ModelTarget(provider="provider-a", model="model-a", adapter=model_a),
        ModelTarget(provider="provider-b", model="model-b", adapter=model_b),
    ]

    results = asyncio.run(
        run_benchmark(
            test_cases=cases, models=models, config=GenerationConfig()
        )
    )

    rag_prompt = (
        "Context:\nThe company is located in Berlin.\n\n"
        "Question:\nWhere is the company located?"
    )
    assert calls == [
        ("model-a", rag_prompt),
        ("model-b", rag_prompt),
        ("model-a", "What is Python?"),
        ("model-b", "What is Python?"),
    ]
    assert [
        (result.test_case_id, result.provider, result.model)
        for result in results
    ] == [
        ("rag-1", "provider-a", "model-a"),
        ("rag-1", "provider-b", "model-b"),
        ("qa-1", "provider-a", "model-a"),
        ("qa-1", "provider-b", "model-b"),
    ]


def test_records_runner_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([10.0, 10.025])
    monkeypatch.setattr(
        "llm_lens.models.runner.perf_counter", lambda: next(ticks)
    )

    results = asyncio.run(
        run_benchmark(
            test_cases=[
                DatasetTestCase(
                    id="qa-1", category="factual-qa", input="What is Python?"
                )
            ],
            models=[
                ModelTarget(
                    provider="test-provider",
                    model="test-model",
                    adapter=SuccessfulAdapter(),
                )
            ],
            config=GenerationConfig(),
        )
    )

    assert results[0].latency_ms == pytest.approx(25.0)
    assert isinstance(results[0].result, ModelResponse)
    assert results[0].result.latency_ms == 10


def test_continues_after_timeout() -> None:
    results = asyncio.run(
        run_benchmark(
            test_cases=[
                DatasetTestCase(
                    id="qa-1", category="factual-qa", input="What is Python?"
                )
            ],
            models=[
                ModelTarget(
                    provider="slow-provider",
                    model="slow-model",
                    adapter=SlowAdapter(),
                ),
                ModelTarget(
                    provider="test-provider",
                    model="test-model",
                    adapter=SuccessfulAdapter(),
                ),
            ],
            config=GenerationConfig(),
            timeout_seconds=0.01,
        )
    )

    assert len(results) == 2
    assert isinstance(results[0].result, ModelRunFailure)
    assert results[0].result.error_type == "TimeoutError"
    assert isinstance(results[1].result, ModelResponse)
    assert results[1].result.content == "Hello!"


def test_continues_after_adapter_error() -> None:
    results = asyncio.run(
        run_benchmark(
            test_cases=[
                DatasetTestCase(
                    id="qa-1", category="factual-qa", input="What is Python?"
                )
            ],
            models=[
                ModelTarget(
                    provider="test-provider",
                    model="failing-model",
                    adapter=FailingAdapter(),
                ),
                ModelTarget(
                    provider="test-provider",
                    model="working-model",
                    adapter=SuccessfulAdapter(),
                ),
            ],
            config=GenerationConfig(),
        )
    )

    assert len(results) == 2

    assert isinstance(results[0].result, ModelRunFailure)
    assert results[0].result.error_type == "ModelAdapterError"

    assert isinstance(results[1].result, ModelResponse)
    assert results[1].result.content == "Hello!"
