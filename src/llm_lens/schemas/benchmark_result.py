from pydantic import BaseModel, ConfigDict, Field

from llm_lens.schemas.model_response import ModelResponse
from llm_lens.schemas.model_run import ModelRunFailure


class BenchmarkResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_case_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    result: ModelResponse | ModelRunFailure
    latency_ms: float = Field(ge=0)
