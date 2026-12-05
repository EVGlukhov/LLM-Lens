from llm_lens.models.base import ModelAdapter, ModelAdapterError
from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.model_run import ModelRunFailure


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
