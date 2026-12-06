from llm_lens.schemas.evaluation_result import EvaluationResult
from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.test_case import TestCase


class AnswerCorrectness:
    async def evaluate(
        self, test_case: TestCase, response: ModelResponse
    ) -> EvaluationResult:
        if test_case.expected_output is None:
            raise ValueError("AnswerCorrectness requires expected_output")

        expected = " ".join(test_case.expected_output.casefold().split())
        actual = " ".join(response.content.casefold().split())
        matches = actual == expected

        return EvaluationResult(
            name="answer_correctness",
            score=1.0 if matches else 0.0,
            reason=(
                "Normalized answer matches the expected output."
                if matches
                else "Normalized answer differs from the expected output."
            ),
            details={"comparison": "casefolded_whitespace_exact_match"},
        )
