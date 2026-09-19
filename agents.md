# Project: Agentic AI Data Center Load Generator

## Objective

Build a Python system that generates electrical load time series for AI data centers.

The final architecture will combine ideas from:

1. HumanEvalComm
   - requirements clarification
   - programmer
   - test designer

2. GrowthHacker / ope-agent
   - analyzer agent
   - coder agent
   - code executor
   - iterative optimization

Do NOT implement the agents yet.

## Current milestone

Milestone 1 is a deterministic electrical load simulator.

Build:

workload
→ GPU utilization
→ GPU power
→ server power
→ IT power
→ facility power
→ active/reactive electrical load profile

The output must be a pandas DataFrame and CSV.

## Engineering rules

- Python 3.11+
- Use type hints.
- Use Pydantic for configuration.
- Use NumPy for numerical calculations.
- Use pandas for time-series output.
- Use pytest for tests.
- Keep electrical equations separate from agent code.
- Do not use an LLM for deterministic electrical validation.
- Never silently invent engineering assumptions.
- Put configurable assumptions in YAML.
- Every physical quantity must include its unit in variable names when practical.
- All electrical functions must have unit tests.

## Initial package structure

electrical/
    schema.py
    workload.py
    gpu.py
    server.py
    facility.py
    load_generator.py

validation/
    validator.py

config/
    datacenter.yaml

tests/

outputs/

main.py

## Development order

M1: deterministic simulator
M2: deterministic validator
M3: GrowthHacker-style analyzer/coder agent loop
M4: HumanEvalComm-style requirements clarification

Do not proceed to the next milestone until tests for the current milestone pass.