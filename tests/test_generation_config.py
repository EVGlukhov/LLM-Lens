import pytest
from pydantic import ValidationError

from llm_lens.schemas.generation_config import GenerationConfig


def test_uses_default_generation_settings() -> None:
    config = GenerationConfig()

    assert config.temperature == 0.0
    assert config.max_output_tokens is None


def test_rejects_negative_temperature() -> None:
    with pytest.raises(ValidationError):
        GenerationConfig(temperature=-0.1)


def test_rejects_zero_max_output_tokens() -> None:
    with pytest.raises(ValidationError):
        GenerationConfig(max_output_tokens=0)
