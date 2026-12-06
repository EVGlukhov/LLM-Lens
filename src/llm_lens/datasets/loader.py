import json
from pathlib import Path

from llm_lens.datasets.validation import (
    DatasetValidationError,
    validate_dataset,
)
from llm_lens.schemas.test_case import TestCase


class DatasetLoadError(ValueError):
    pass


def load_dataset(path: Path) -> list[TestCase]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise DatasetLoadError(f"Dataset file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise DatasetLoadError(
            f"Invalid JSON in dataset file {path}: {error}"
        ) from error
    except OSError as error:
        raise DatasetLoadError(f"Cannot read dataset file {path}") from error

    try:
        return validate_dataset(data)
    except DatasetValidationError as error:
        raise DatasetLoadError(str(error)) from error
