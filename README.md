# LLM-Lens

![LLM-Lens evaluation dashboard](assets/llm-lens-dashboard.png)

> **See beyond the answer. Measure how your LLMs really perform.**

LLM-Lens is an extensible evaluation workbench for comparing large language
models—with consistent test sets, transparent measurements, and an evaluation
core designed to grow. It is currently under development.

## Current features

- Typed schemas for test cases, generation settings, model responses,
  failures, and evaluation results.
- An asynchronous model adapter contract and a runner that converts
  expected adapter errors into structured failures.
- Provider adapters for local Ollama and GigaChat, with normalized responses
  and token usage when available.
- JSON dataset loading and validation with record-level error messages.
- A small demo dataset covering factual QA, RAG, and instruction following.
- A metric protocol and a deterministic `AnswerCorrectness` first slice using
  normalized exact text matching.

A benchmark CLI, judge-based metrics, and report generation are not yet
implemented. The current correctness metric compares normalized text; it does
not recognize paraphrases or semantic equivalence. GigaChat credentials are
read from `GIGACHAT_CREDENTIALS`; keep the key out of source code and version
control.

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
  models/       Provider adapters and runner
  schemas/      Typed data models
tests/          Automated tests
examples/       Example configuration
```
