from typing import Protocol

from llm_lens.schemas.evaluation_result import EvaluationResult
from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.test_case import TestCase


class Metric(Protocol):
    async def evaluate(
        self, test_case: TestCase, response: ModelResponse
    ) -> EvaluationResult: ...
