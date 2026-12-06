from llm_lens.models.base import ModelAdapterError
from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse


class FakeModelAdapter:
    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses

    async def generate(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> ModelResponse:
        try:
            content = self._responses[prompt]
        except KeyError as error:
            raise ModelAdapterError(
                f"No fake response configured for prompt: {prompt}"
            ) from error

        return ModelResponse(
            content=content, provider="fake", model="fake-model", latency_ms=0
        )
