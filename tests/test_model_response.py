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
