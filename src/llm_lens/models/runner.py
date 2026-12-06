from dataclasses import dataclass
from time import perf_counter

from llm_lens.models.base import ModelAdapter, ModelAdapterError
from llm_lens.schemas.benchmark_result import BenchmarkResult
from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.model_run import ModelRunFailure
from llm_lens.schemas.test_case import TestCase


@dataclass(frozen=True)
class ModelTarget:
    provider: str
    model: str
    adapter: ModelAdapter


async def run_model(
    adapter: ModelAdapter,
    prompt: str,
    config: GenerationConfig,
    provider: str,
    model: str,
) -> ModelResponse | ModelRunFailure:
    try:
        return await adapter.generate(prompt, config)
    except ModelAdapterError as error:
        return ModelRunFailure(
            provider=provider,
            model=model,
            error_type=type(error).__name__,
            message=str(error),
        )


async def run_benchmark(
    test_cases: list[TestCase],
    models: list[ModelTarget],
    config: GenerationConfig,
) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []

    for test_case in test_cases:
        if test_case.context:
            prompt = (
                f"Context:\n{test_case.context}\n\n"
                f"Question:\n{test_case.input}"
            )
        else:
            prompt = test_case.input

        for target in models:
            started_at = perf_counter()
            result = await run_model(
                target.adapter,
                prompt,
                config,
                provider=target.provider,
                model=target.model,
            )
            latency_ms = (perf_counter() - started_at) * 1000
            results.append(
                BenchmarkResult(
                    test_case_id=test_case.id,
                    provider=target.provider,
                    model=target.model,
                    result=result,
                    latency_ms=latency_ms,
                )
            )

    return results
