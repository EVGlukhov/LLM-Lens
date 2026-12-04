from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    input: str = Field(min_length=1)
    expected_output: str | None = None
    context: str | None = None
    difficulty: Literal["easy", "medium", "hard"] | None = None
    metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
