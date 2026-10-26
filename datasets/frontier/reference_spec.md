# Frontier reference specification

Deterministic calibration package for measured validation. **Not** injected into Programmer/PCoder prompts.

## Published (architecture / facility)

| Field | Value | Source |
|-------|-------|--------|
| Nodes | ~9,408 | OLCF Frontier system pages / architecture brief |
| GPUs per node | 4× AMD Instinct MI250X (8 GCDs) | OLCF |
| Site capacity (rated) | ~29 MW | OLCF architecture materials |
| Cabinets | 74 compute racks | OLCF / Scientific Data 2024 |

## Published (2023 telemetry paper)

| Field | Value | Source |
|-------|-------|--------|
| Sampling | 10 min (600 s) | Scientific Data 2024 |
| Mean total power | ~12.2 MW | Scientific Data 2024 |
| Peak total power | ~28.5 MW | Scientific Data 2024 |
| Idle-ish floor | ~8.5 MW | Scientific Data 2024 |
| Accessory mean | ~0.6 MW | Scientific Data 2024 |
| Mean PUE | ~1.05 | Scientific Data 2024 |

Paper: *Energy dataset of Frontier supercomputer for waste heat recovery* (Scientific Data, 2024). Dataset: Figshare `10.6084/m9.figshare.24391240`.

## Inferred / caveats

- Per-GPU idle/max watts are **not** published in the telemetry release; leave null unless derived elsewhere.
- Manifest maps `Overall_WasteHeat` → `cooling_power_mw` as a **thermal proxy**, not metered electrical cooling.
- Train-derived numeric fields in `reference_spec.yaml` under `train_derived` are filled by `python -m engine.measured derive-spec` from the chronological train split (before 2023-10-01).

## How the agent uses this

- Scale ratio vs user `site_capacity_mw` decides whether absolute MW gates apply.
- Behavioral metrics (load factor, PUE proxy, ramps, normalized series) always compare to holdout.
- Analyzer receives scale + realism report for repair; generation remains driven by the user spec.
