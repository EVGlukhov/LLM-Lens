import asyncio

import pytest

from llm_lens.evaluation.answer_correctness import AnswerCorrectness
from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.test_case import TestCase as DatasetTestCase


def test_matches_case_and_whitespace_normalized_answer() -> None:
    test_case = DatasetTestCase(
        id="qa-1",
        category="factual-qa",
        input="What is Python?",
        expected_output="A programming language.",
    )
    response = ModelResponse(
        content="  A PROGRAMMING\n language. ",
        provider="test",
        model="test-model",
        latency_ms=10,
    )

    result = asyncio.run(AnswerCorrectness().evaluate(test_case, response))

    assert result.name == "answer_correctness"
    assert result.score == 1.0
    assert "matches" in result.reason


def test_returns_zero_for_different_answer() -> None:
    test_case = DatasetTestCase(
        id="qa-1",
        category="factual-qa",
        input="What is Python?",
        expected_output="A programming language.",
    )
    response = ModelResponse(
        content="A snake.",
        provider="test",
        model="test-model",
        latency_ms=10,
    )

    result = asyncio.run(AnswerCorrectness().evaluate(test_case, response))

    assert result.score == 0.0
    assert "differs" in result.reason


def test_requires_expected_answer() -> None:
    test_case = DatasetTestCase(
        id="qa-1",
        category="factual-qa",
        input="What is Python?",
    )
    response = ModelResponse(
        content="A programming language.",
        provider="test",
        model="test-model",
        latency_ms=10,
    )

    with pytest.raises(ValueError, match="expected_output"):
        asyncio.run(AnswerCorrectness().evaluate(test_case, response))
