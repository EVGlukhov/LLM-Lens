import json
from pathlib import Path

import pytest

from llm_lens.datasets.loader import DatasetLoadError, load_dataset


def test_loads_json_dataset(tmp_path: Path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "case-1",
                    "category": "factual-qa",
                    "input": "What is Python?",
                }
            ]
        ),
        encoding="utf-8",
    )

    result = load_dataset(path)

    assert len(result) == 1
    assert result[0].id == "case-1"


def test_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="Invalid JSON"):
        load_dataset(path)


def test_rejects_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    with pytest.raises(DatasetLoadError, match="not found"):
        load_dataset(path)


DEMO_DATASET = (
    Path(__file__).parents[1] / "src" / "llm_lens" / "datasets" / "demo.json"
)


def test_loads_demo_dataset() -> None:
    result = load_dataset(DEMO_DATASET)

    assert len(result) == 3
    assert {test_case.category for test_case in result} == {
        "factual-qa",
        "rag",
        "instruction-following",
    }
