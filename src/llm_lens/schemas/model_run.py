from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelRunFailure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["failed"] = "failed"
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    error_type: str = Field(min_length=1)
    message: str = Field(min_length=1)
