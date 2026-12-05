from typing import Protocol

from llm_lens.schemas.generation_config import GenerationConfig
from llm_lens.schemas.model_response import ModelResponse


class ModelAdapterError(Exception):
    pass


class ModelAdapter(Protocol):
    async def generate(
        self, prompt: str, config: GenerationConfig
    ) -> ModelResponse: ...
