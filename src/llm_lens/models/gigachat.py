from time import perf_counter

from gigachat import GigaChat
from gigachat.exceptions import GigaChatException
from gigachat.models import (
    ChatCompletionRequest,
    ChatContentPart,
    ChatMessage,
    ChatModelOptions,
)

from llm_lens.models.base import ModelAdapterError
from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse


class GigaChatAdapter:
    def __init__(self, model: str, client: GigaChat | None = None) -> None:
        self._model = model
        self._client = client if client is not None else GigaChat(model=model)

    async def generate(
        self, prompt: str, config: GenerationConfig
    ) -> ModelResponse:
        request = ChatCompletionRequest(
            model=self._model,
            messages=[
                ChatMessage(
                    role="user", content=[ChatContentPart(text=prompt)]
                )
            ],
            model_options=ChatModelOptions(
                temperature=config.temperature,
                max_tokens=config.max_output_tokens,
            ),
            stream=False,
        )

        started_at = perf_counter()
        try:
            response = await self._client.achat.create(request)
        except GigaChatException as error:
            raise ModelAdapterError(
                f"GigaChat request failed: {error}"
            ) from error

        if not response.messages:
            raise ModelAdapterError("GigaChat response has no messages")

        parts = response.messages[0].content or []
        content = "".join(part.text for part in parts if part.text is not None)
        if not content:
            raise ModelAdapterError("GigaChat response has no text content")

        usage = response.usage
        return ModelResponse(
            content=content,
            provider="gigachat",
            model=self._model,
            latency_ms=(perf_counter() - started_at) * 1000,
            input_tokens=usage.input_tokens if usage is not None else None,
            output_tokens=usage.output_tokens if usage is not None else None,
        )
