from ollama import AsyncClient

from llm_lens.models.base import ModelAdapterError
from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse


class OllamaAdapter:
    def __init__(self, model: str, client: AsyncClient | None = None) -> None:
        self._model = model
        self._client = client if client is not None else AsyncClient()

    async def generate(
        self, prompt: str, config: GenerationConfig
    ) -> ModelResponse:
        options: dict[str, int | float] = {
            "temperature": config.temperature,
        }
        if config.max_output_tokens is not None:
            options["num_predict"] = config.max_output_tokens

        response = await self._client.chat(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            options=options,
            stream=False,
        )

        content = response.message.content
        duration = response.total_duration
        if content is None or duration is None:
            raise ModelAdapterError(
                "Ollama response is missing content or duration"
            )

        return ModelResponse(
            content=content,
            provider="ollama",
            model=self._model,
            latency_ms=duration / 1_000_000,
            input_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
        )
