from pydantic import BaseModel, ConfigDict, Field


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    score: float = Field(allow_inf_nan=False)
    reason: str = Field(min_length=1)
    details: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
