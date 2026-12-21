# Agentic AI Data-Center Load Generator

Python system that generates electrical load time series for AI data centers, then iteratively improves candidate generators under deterministic electrical validation.

LLMs propose, interpret, critique, analyze, improve, and summarize.  
Deterministic Python executes, validates, enforces constraints, selects, verifies provenance, and packages authoritative results.

**Never allow an LLM narrative to override deterministic electrical truth.**

## Repository layout

| Path | Role |
|------|------|
| `agents/` | LLM roles (requirements, programmer, designer, judge, analyzer, pcoder, summarizer) |
| `engine/` | Deterministic code (electrical, validation, executor, feasibility, objectives, selection, finalization, optimization) |
| `shared/` | Shared helpers (`llm`, `candidates`, `paths`) |
| `pipeline/` | End-to-end runner (`python -m pipeline`) |
| `config/` | YAML defaults and model config |
| `main.py` | M1 deterministic simulator only |

## Architecture

```
USER
 │
 ▼
RequirementsAgent [LLM]
 │
 ▼
DataCenterSpec + ObjectiveSpec
 │
 ▼
FeasibilityChecker [deterministic]
 │
 ▼
ProgrammerAgent [LLM]
 │
 ▼
baseline.py
 │
 ▼
DesignerAgent [LLM]
 │
 ▼
tests
 │
 ▼
OptimizationOrchestrator
 │
 ├──────────────────────────────────┐
 │                                  │
 ▼                                  │
candidate                            │
 │                                  │
 ▼                                  │
CodeExecutor [deterministic]        │
 │                                  │
 ▼                                  │
ElectricalValidator [deterministic] │
 │                                  │
 ▼                                  │
ObjectiveEvaluator [deterministic]  │
 │                                  │
 ▼                                  │
optional JudgeAgent [LLM]           │
 │                                  │
 ▼                                  │
AnalyzerAgent [LLM]                 │
 │                                  │
 ▼                                  │
PCoderAgent [LLM]                   │
 │                                  │
 └──────── next candidate ──────────┘
 │
 ▼
OptimizationResult
 │
 ▼
CandidateSelector [deterministic]
 │
 ▼
SelectionResult
 │
 ▼
SummarizerAgent [LLM]
 │
 ▼
Finalizer [deterministic]
 │
 ▼
FINAL OUTPUT (simple primary package)
```

## Primary user-facing electrical contract

`load_profile.csv` columns:

```
time_seconds,total_power_mw,it_power_mw,cooling_power_mw,auxiliary_power_mw
```

PUE convention (no double-counting):

```
total = it * pue
overhead = total - it
cooling = overhead * cooling_fraction_of_overhead
auxiliary = overhead * (1 - cooling_fraction_of_overhead)
```

Default `cooling_fraction_of_overhead = 0.85` lives in [`config/facility_defaults.yaml`](config/facility_defaults.yaml).

Detailed GPU/node/PF columns may appear in `load_profile_detailed.csv` for research.

Give power quantities with their units (`W`, `kW`, `MW`, or `GW`), even for a
small installation. For example, `500 kW` site capacity means `0.5 MW` in the
specification; `0.7 kW` per GPU means `700 W`. The CSV column units never change
with site size. The CLI's numeric `--target-mw` is always in MW.

Specify the workload type (e.g. `mixed`); no job schedule is required.
`max_ramp_mw_per_min` is only a limit when explicitly requested. For example,
`2 kW/s` limits the change in total facility load to `0.12 MW/min`. With or
without a limit, validation reports observed ramp statistics. It does not infer
a ramp limit from site capacity or a held-out evaluation trace.

## Agent vs deterministic responsibilities

| Component | Kind | Authority |
|-----------|------|-----------|
| RequirementsAgent | LLM | Produces `DataCenterSpec` (+ objectives) |
| FeasibilityChecker | Deterministic | Blocks impossible specs before coding |
| ProgrammerAgent | LLM | Writes `baseline.py` |
| DesignerAgent | LLM | Writes pytest suite |
| CodeExecutor | Deterministic | Runs candidate + tests |
| ElectricalValidator | Deterministic | Pass/fail, score, metrics |
| ObjectiveEvaluator | Deterministic | Target error / objective metrics |
| JudgeAgent | LLM | Advisory critique (policy-gated) |
| AnalyzerAgent | LLM | Diagnoses failure / objective miss |
| PCoderAgent | LLM | Emits next candidate |
| OptimizationOrchestrator | Deterministic control | Loop, hard gates, lineage |
| CandidateSelector | Deterministic | Eligibility → objective → tie-break |
| SummarizerAgent | LLM | Narrative over trusted context |
| Finalizer | Deterministic | Simple final package + integrity |

## Final package (primary)

```
final/
  final_load_generator.py
  load_profile.csv          # five primary columns only
  specification.json
  objective.json
  metrics.json              # simplified totals / IT / cooling / aux
  validation_report.md
  final_summary.md          # includes DATA CENTER POWER SUMMARY
  manifest.json
```

Optional research files: `load_profile_detailed.csv`, `metrics_detailed.json`, optimization summaries.

## How to run the agent pipeline

End-to-end path (Requirements → Feasibility → Programmer → Designer → Optimization → Selection → Summarizer → Finalizer):

```bash
# Ollama must be running with models from config/models.yaml
PYTHONPATH=. python -m pipeline \
  --message "Model a 100 MW AI data center operating around 90 MW" \
  --target-mw 90
```

Artifacts land under `runs/<run_id>/`; the simple package is `runs/<run_id>/final/`.

### Inspecting runs

Plot a packaged run (power series, GPU util, candidate scoreboard, measured peers):

```bash
pip install -e ".[viz]"
jupyter notebook notebooks/explore_run.ipynb
```

Set `RUN_ID` in the first code cell to any folder under `runs/`, then run all cells. Helpers live in `notebooks/run_explorer.py`.

### Held-out LAST eval

Four LLNL LAST facility traces (Perlmutter / Cori / Lumi / Hawk) live under [`datasets/llnl_last/`](datasets/llnl_last/) with per-system manifests — **not** in the soft measured library. Run commands and provenance: [`datasets/llnl_last/SOURCE.md`](datasets/llnl_last/SOURCE.md). Score finished runs:

```bash
pip install -e ".[viz]"
jupyter notebook notebooks/evaluate_last.ipynb
```

The notebook skips any system whose CSV/meta is incomplete and scores `runs/eval-*/final/` against holdout.

To visualize the measured Cori CSV only (no pipeline run, generated profile, or scoring):

```bash
pip install -e ".[viz]"
jupyter notebook notebooks/visualize_cori.ipynb
```

To compare a fresh Cori run against the earlier **4 MW peak target**, generate
blind. Do not pass the notebook's `--measured-dataset`/`--measured-manifest`
calibration flags: those expose the reference during optimization. From the
repo root, use a previously unused run ID:

```bash
run_id="eval-cori-v3-$(date +%Y%m%d-%H%M%S)"
message="$(python -c 'from notebooks.eval_explorer import LAST_TARGETS; print(next(t.message for t in LAST_TARGETS if t.name == "cori"))')"
python -m pipeline --run-id "$run_id" --message "$message" --target-mw 4 --no-measured-library
```

After selection produces a `final/load_profile.csv`, evaluate that specific run:

```bash
python -m engine.measured score --against holdout \
  --profile "runs/$run_id/final/load_profile.csv" \
  --dataset datasets/llnl_last/Cori_power_30_sec.csv \
  --manifest datasets/llnl_last/cori/manifest.yaml \
  --output "runs/$run_id/holdout_score.json"
```

Useful flags:

- `--target-mw FLOAT` — set `ObjectiveSpec.target_total_power_mw`
- `--max-iterations N` — override optimization loop budget
- `--models-config PATH` — alternate models YAML
- `--oneshot` — debug one-shot Pipeline (no optimization / final package)

Interactive mode (omit `--message`) clarifies until the spec is ready, then runs the full chain.

Deterministic M1 simulator (no agents):

```bash
PYTHONPATH=. python main.py --config config/datacenter.yaml --output outputs/load_profile.csv
```

## How to run mocked tests

```bash
PYTHONPATH=. pytest -q
```

## LLM configuration

See `config/models.yaml`. Auth is never stored in YAML (`QWEN_API_KEY` / `OPENAI_API_KEY` if needed).
