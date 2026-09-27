# Project: Agentic AI Data Center Load Generator

## Objective

Build a Python system that generates electrical load time series for AI data centers.

The architecture combines:

1. HumanEvalComm-style requirements clarification, programmer, and test designer
2. GrowthHacker / ope-agent-style analyzer → coder → executor iterative optimization
3. Deterministic feasibility, objective evaluation, selection, summarization, and final packaging

LLMs propose and narrate. Deterministic Python executes, validates, selects, and packages.

## Current status

- **M1** — deterministic electrical load simulator (`electrical/`)
- **M2** — deterministic ElectricalValidator (`validation/`)
- **M3** — OptimizationOrchestrator + CandidateSelector
- **Summarizer + Finalizer** — narrative + authoritative `final/` package
- **Objective / Feasibility / Simple output** — `ObjectiveSpec`, `FeasibilityChecker`, primary total/IT/cooling/auxiliary CSV

## Engineering rules

- Python 3.11+, type hints, Pydantic, NumPy/pandas, pytest
- Keep electrical equations separate from agent code
- No LLM for deterministic electrical validation or objective scoring
- Never silently invent engineering assumptions; defaults live in YAML with provenance
- Never allow LLM narrative to override deterministic electrical truth
- Primary user output stays simple: total / IT / cooling / auxiliary power

## Package layout (high level)

```
electrical/   validation/   requirements/   programmer/   designer/
executor/     judge/        analyzer/       pcoder/
optimization/ selection/    summarizer/     finalization/
objectives/   feasibility/  candidates/     experiments/
pipeline/     config/       llm/            tests/        main.py
```

See [README.md](README.md) for architecture and primary output contract.
