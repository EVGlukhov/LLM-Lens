import pytest
from pydantic import ValidationError

from llm_lens.schemas.evaluation_result import EvaluationResult


def _result_data() -> dict[str, object]:
    return {
        "name": "Latency",
        "score": 125.0,
        "reason": "The model responded in 125 milliseconds.",
        "details": {"unit": "ms", "samples": 1, "passed": True, "note": None},
    }


def test_accepts_valid_result() -> None:
    result = EvaluationResult.model_validate(_result_data())

    assert result.name == "Latency"
    assert result.score == 125.0
    assert result.details["unit"] == "ms"
    assert result.details["samples"] == 1
    assert result.details["passed"] is True


def test_defaults_details_to_an_empty_dict() -> None:
    data = _result_data()
    data.pop("details")

    result = EvaluationResult.model_validate(data)

    assert result.details == {}


@pytest.mark.parametrize("field", ["name", "reason"])
def test_rejects_empty_required_text(field: str) -> None:
    data = _result_data()
    data[field] = ""

    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(data)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_score(score: float) -> None:
    data = _result_data()
    data["score"] = score

    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(data)


def test_rejects_unknown_field() -> None:
    data = _result_data()
    data["unexpected"] = "value"

    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(data)
