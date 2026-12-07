# Frontier reference specification

Deterministic calibration package for measured validation. **Not** injected into Programmer/PCoder prompts.

Local paper PDF: [`s41597-024-03913-w.pdf`](s41597-024-03913-w.pdf)  
DOI: [10.1038/s41597-024-03913-w](https://doi.org/10.1038/s41597-024-03913-w)  
Figshare dataset: [10.6084/m9.figshare.24391240](https://doi.org/10.6084/m9.figshare.24391240)

## Published (architecture / facility)

| Field | Value | Source |
|-------|-------|--------|
| Nodes | ~9,408 (OLCF); paper text 9,402 | OLCF / Scientific Data 2024 |
| GPUs per node | 4× AMD Instinct MI250X (8 GCDs) | OLCF |
| CPU per node | 1 (+ 4 TB flash) | Scientific Data 2024 Fig. 2 |
| Site capacity (rated) | ~29 MW (draw envelope 8–30 MW) | OLCF / paper |
| Cabinets | 74 compute racks; 64 blades/rack; 2 nodes/blade | Scientific Data 2024 |
| CDUs | 25 (≈3 racks each) | Scientific Data 2024 |

## Published (2023 telemetry paper)

| Field | Value | Source |
|-------|-------|--------|
| Sampling | 10 min (600 s), 2023-01-01 → 2023-12-31 | Scientific Data 2024 |
| Mean total power | ~12.2 MW | Scientific Data 2024 |
| Peak total power | ~28.5 MW | Scientific Data 2024 |
| Idle-ish floor | ~8.5 MW | Scientific Data 2024 |
| Accessory mean / idle / peak | ~0.6 / 0.5 / 1.1 MW | Scientific Data 2024 |
| Mean PUE | ~1.05 (typical band ~1.03–1.08) | Scientific Data 2024 |
| Waste-heat water | 30–38 °C; 9–22.7 kL/min; 97–99% heat capture | Scientific Data 2024 |

Paper: *Energy dataset of Frontier supercomputer for waste heat recovery* (Scientific Data, 2024).

## Inferred / caveats

- Per-GPU idle/max watts are **not** published in the telemetry release; leave null unless derived elsewhere.
- Manifest maps `Overall_WasteHeat` → `cooling_power_mw` as a **thermal proxy**, not metered electrical cooling.
- Train-derived numeric fields in `reference_spec.yaml` under `train_derived` are filled by `python -m engine.measured derive-spec` from the chronological train split (before 2023-10-01).

## How the agent uses this

- Scale ratio vs user `site_capacity_mw` decides whether absolute MW gates apply.
- Behavioral metrics (load factor, PUE proxy, ramps, normalized series) always compare to holdout.
- Analyzer receives scale + realism report for repair; generation remains driven by the user spec.
