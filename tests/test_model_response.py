import pytest
from pydantic import ValidationError

from llm_lens.schemas.model_response import ModelResponse


def _response_data() -> dict[str, object]:
    return {
        "content": "The answer is 42.",
        "provider": "test-provider",
        "model": "test-model",
        "latency_ms": 125.0,
        "input_tokens": 10,
        "output_tokens": 5,
    }


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
def test_rejects_negative_token_counts(field: str) -> None:
    data = _response_data()
    data[field] = -1

    with pytest.raises(ValidationError):
        ModelResponse.model_validate(data)


def test_accepts_complete_response() -> None:
    response = ModelResponse.model_validate(_response_data())

    assert response.content == "The answer is 42."
    assert response.provider == "test-provider"
    assert response.model == "test-model"
    assert response.latency_ms == 125.0
    assert response.input_tokens == 10
    assert response.output_tokens == 5


def test_accepts_response_without_token_usage() -> None:
    data = _response_data()
    data.pop("input_tokens")
    data.pop("output_tokens")

    response = ModelResponse.model_validate(data)

    assert response.input_tokens is None
    assert response.output_tokens is None


def test_rejects_negative_latency() -> None:
    data = _response_data()
    data["latency_ms"] = -1

    with pytest.raises(ValidationError):
        ModelResponse.model_validate(data)


def test_rejects_unknown_field() -> None:
    data = _response_data()
    data["unexpected"] = "value"

    with pytest.raises(ValidationError):
        ModelResponse.model_validate(data)
