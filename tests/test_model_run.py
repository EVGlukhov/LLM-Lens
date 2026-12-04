import pytest
from pydantic import ValidationError

from llm_lens.schemas.model_run import ModelRunFailure


def _failure_data() -> dict[str, object]:
    return {
        "provider": "test-provider",
        "model": "test-model",
        "error_type": "timeout",
        "message": "The request timed out.",
    }


def test_accepts_failure_result() -> None:
    failure = ModelRunFailure.model_validate(_failure_data())

    assert failure.status == "failed"
    assert failure.provider == "test-provider"
    assert failure.model == "test-model"
    assert failure.error_type == "timeout"
    assert failure.message == "The request timed out."


@pytest.mark.parametrize(
    "field", ["provider", "model", "error_type", "message"]
)
def test_rejects_empty_required_fields(field: str) -> None:
    data = _failure_data()
    data[field] = ""

    with pytest.raises(ValidationError):
        ModelRunFailure.model_validate(data)


def test_rejects_invalid_status() -> None:
    data = _failure_data()
    data["status"] = "success"

    with pytest.raises(ValidationError):
        ModelRunFailure.model_validate(data)
