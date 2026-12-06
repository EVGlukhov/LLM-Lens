# LLM-Lens

LLM-Lens is a Python project for evaluating and comparing large language
models. It is currently under development.

## Current features

- Typed schemas for test cases, generation settings, model responses,
  failures, and evaluation results.
- An asynchronous model adapter contract and a runner that converts
  expected adapter errors into structured failures.
- JSON dataset loading and validation with record-level error messages.
- A small demo dataset covering factual QA, RAG, and instruction following.
- A metric protocol for future evaluators.

The project does not yet include real provider integrations, a benchmark
CLI, or implemented evaluation metrics.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
```

## Run checks

```bash
make check
```

## Project structure

```text
src/llm_lens/
  datasets/     JSON loading, validation, and demo data
  evaluation/   Metric contracts
  models/       Model adapter contract and runner
  schemas/      Typed data models
tests/          Automated tests
examples/       Example configuration
```

The project includes a local Ollama adapter. It does not yet include a
GigaChat adapter, benchmark CLI, or implemented evaluation metrics.
