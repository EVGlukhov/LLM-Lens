from pydantic import ValidationError

from llm_lens.schemas.test_case import TestCase


class DatasetValidationError(ValueError):
    pass


def validate_dataset(data: object) -> list[TestCase]:
    if not isinstance(data, list):
        raise DatasetValidationError("Dataset must be a list of records")

    test_cases = []

    for index, record in enumerate(data, start=1):
        record_id = record.get("id") if isinstance(record, dict) else None
        label = f" (id={record_id!r})" if record_id is not None else ""

        try:
            test_case = TestCase.model_validate(record)
        except ValidationError as error:
            raise DatasetValidationError(
                f"Dataset record {index}{label} is invalid: {error}"
            ) from error

        test_cases.append(test_case)

    return test_cases
