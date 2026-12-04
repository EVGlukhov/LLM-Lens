import pytest
from pydantic import ValidationError

from llm_lens.schemas.test_case import TestCase as DatasetCase


def _case_data() -> dict[str, object]:
    return {
        "id": "test_001",
        "category": "factual_qa",
        "input": "Когда основана компания",
    }


def test_accepts_case_with_expected_output_and_context() -> None:
    data = _case_data()
    data["expected_output"] = "В 2015 году."
    data["context"] = "Компания была основана в 2015 году."

    case = DatasetCase.model_validate(data)

    assert case.expected_output == "В 2015 году."
    assert case.context == "Компания была основана в 2015 году."


def test_accepts_case_without_expected_output_and_context() -> None:
    case = DatasetCase.model_validate(_case_data())

    assert case.expected_output is None
    assert case.context is None


@pytest.mark.parametrize("field", ["id", "input"])
def test_rejects_empty_required_fields(field: str) -> None:
    data = _case_data()
    data[field] = ""

    with pytest.raises(ValidationError):
        DatasetCase.model_validate(data)


def test_rejects_unknown_field() -> None:
    data = _case_data()
    data["unexpected"] = "value"

    with pytest.raises(ValidationError):
        DatasetCase.model_validate(data)


def test_rejects_invalid_difficulty() -> None:
    data = _case_data()
    data["difficulty"] = "impossible"

    with pytest.raises(ValidationError):
        DatasetCase.model_validate(data)


def test_metadata_is_independent_between_instances() -> None:
    first = DatasetCase.model_validate(_case_data())
    second = DatasetCase.model_validate(_case_data())

    first.metadata["source"] = "unit_test"

    assert first.metadata == {"source": "unit_test"}
    assert second.metadata == {}
