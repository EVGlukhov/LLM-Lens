import pytest

from llm_lens.datasets.validation import (
    DatasetValidationError,
    validate_dataset,
)


def _record(record_id: str) -> dict[str, object]:
    return {
        "id": record_id,
        "category": "factual-qa",
        "input": "What is Python?",
    }


def test_validates_dataset_records() -> None:
    data = [_record("case-1"), _record("case-2")]

    result = validate_dataset(data)

    assert len(result) == 2
    assert result[0].id == "case-1"
    assert result[1].id == "case-2"


def test_reports_record_number_and_id_when_invalid() -> None:
    data = [_record("case-1"), _record("case-2")]
    data[1]["category"] = ""

    with pytest.raises(DatasetValidationError, match=r"record 2.*case-2"):
        validate_dataset(data)
