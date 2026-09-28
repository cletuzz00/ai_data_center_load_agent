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
| `shared/` | Shared helpers (`llm`, `candidates`, `experiments`, `paths`) |
| `pipeline/` | End-to-end runner (`python -m pipeline`) |
| `config/` | YAML defaults and model config |
| `main.py` | M1 deterministic simulator only |

Full long-form reference: [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) (also [docs/SYSTEM_ARCHITECTURE.docx](docs/SYSTEM_ARCHITECTURE.docx)).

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

Detailed GPU/server/PF columns may appear in `load_profile_detailed.csv` for research.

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

**This branch (`demo-stop-before-pcoder`) stops just before PCoder.** The default
command runs Requirements → Feasibility → Programmer → Designer → Code Executor →
Electrical Validator → Judge → Analyzer, prints the baseline result, and exits.
PCoder, the optimization loop, Candidate Selector, Summarizer and Finalizer are not run.

```bash
# Ollama must be running with models from config/models.yaml
PYTHONPATH=. python -m pipeline \
  --message "Model a 100 MW AI data center operating around 90 MW"
```

Output ends with a `---- baseline result (stopped before PCoder) ----` block: the
baseline `load_profile.csv` path, test counts, electrical validation pass/score,
Judge verdict and the Analyzer's diagnosis / recommended next action. Artifacts land
under `runs/<run_id>/` (no `final/` package on this path).

Full chain (Requirements → … → Optimization → Selection → Summarizer → Finalizer):

```bash
PYTHONPATH=. python -m pipeline --full \
  --message "Model a 100 MW AI data center operating around 90 MW" \
  --target-mw 90
```

Useful flags:

- `--full` — complete chain; simple package lands in `runs/<run_id>/final/`
- `--oneshot` — one-shot path including a single PCoder call (no optimization / final package)
- `--target-mw FLOAT` — set `ObjectiveSpec.target_total_power_mw` (consumed by `--full`)
- `--max-iterations N` — override optimization loop budget (`--full`)
- `--models-config PATH` — alternate models YAML

Interactive mode (omit `--message`) clarifies until the spec is ready, then runs the selected path.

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
