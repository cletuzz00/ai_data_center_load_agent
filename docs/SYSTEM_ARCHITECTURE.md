# Agentic AI Data-Center Load Generator — System Architecture

Long-form reference for layout, end-to-end flow, contracts, assumptions, and every major package under `agents/`, `engine/`, `shared/`, and `pipeline/`.

Companion files: [README.md](../README.md), [AGENTS.md](../AGENTS.md).

---

## 1. Purpose and governing rules

This system generates **electrical load time series** for AI data centers. It combines:

1. HumanEvalComm-style requirements clarification, programmer, and test designer
2. GrowthHacker / ope-agent-style analyzer → coder → executor iterative optimization
3. Deterministic feasibility, objective evaluation, selection, summarization, and final packaging

**Division of authority**

| Authority | Owner |
|-----------|--------|
| Propose code, tests, critique, diagnosis, narrative | LLMs (`agents/`) |
| Execute, validate electrically, score objectives, select, package | Deterministic Python (`engine/`) |

**Hard engineering rules**

- Electrical equations live in `engine/electrical/`, not only in prompts.
- No LLM for electrical validation or objective scoring.
- Defaults live in YAML with provenance (never silently invent engineering numbers in physics call sites).
- LLM narrative never overrides deterministic electrical truth.
- Primary user-facing output stays simple: **total / IT / cooling / auxiliary** power.

**Runtime**

- Python 3.11+, type hints, Pydantic, NumPy/pandas, pytest.
- Prefer `PYTHONPATH=.` or `pip install -e ".[dev,llm]"`.

---

## 2. Repository layout

| Path | Role |
|------|------|
| `agents/` | LLM roles (requirements, programmer, designer, judge, analyzer, pcoder, summarizer) |
| `engine/` | Deterministic code (electrical, validation, executor, feasibility, objectives, selection, finalization, optimization) |
| `shared/` | Cross-cutting helpers (`llm`, `candidates`, `experiments`, `paths`) |
| `pipeline/` | End-to-end runner (`python -m pipeline`) |
| `config/` | YAML defaults and model config |
| `tests/` | Offline pytest (mock LLMs; no network required) |
| `runs/` | Per-run agent artifacts |
| `outputs/` | M1 simulator CSV output |
| `main.py` | M1 deterministic simulator only |

```
agents/          # LLM roles
  requirements/  programmer/  designer/
  judge/         analyzer/    pcoder/
  summarizer/

engine/          # deterministic (no LLM authority)
  electrical/    validation/  executor/
  feasibility/   objectives/  selection/
  finalization/  optimization/

shared/          # cross-cutting helpers
  llm/  candidates/  experiments/  paths.py

pipeline/        # end-to-end runner + CLI
config/  tests/  runs/  outputs/
main.py
```

---

## 3. End-to-end architecture

```mermaid
flowchart TD
  user[User]
  req[RequirementsAgent]
  feas[FeasibilityChecker]
  prog[ProgrammerAgent]
  des[DesignerAgent]
  opt[OptimizationOrchestrator]
  exec[CodeExecutor]
  val[ElectricalValidator]
  obj[ObjectiveEvaluator]
  judge[JudgeAgent]
  anal[AnalyzerAgent]
  pcoder[PCoderAgent]
  sel[CandidateSelector]
  sum[SummarizerAgent]
  fin[Finalizer]
  pkg[final_package]

  user --> req
  req --> feas
  feas --> prog
  prog --> des
  des --> opt
  opt --> exec
  exec --> val
  val --> obj
  obj --> judge
  judge --> anal
  anal --> pcoder
  pcoder -->|"next candidate"| opt
  opt --> sel
  sel --> sum
  sum --> fin
  fin --> pkg
```

ASCII equivalent (matches README):

```
USER
  → RequirementsAgent [LLM] → DataCenterSpec (+ optional ObjectiveSpec)
  → FeasibilityChecker [deterministic]
  → ProgrammerAgent [LLM] → baseline.py
  → DesignerAgent [LLM] → pytest suite
  → OptimizationOrchestrator [deterministic control]
       → CodeExecutor → ElectricalValidator → ObjectiveEvaluator
       → optional JudgeAgent → AnalyzerAgent → PCoderAgent → (loop)
  → CandidateSelector [deterministic]
  → SummarizerAgent [LLM]
  → Finalizer [deterministic] → runs/<run_id>/final/
```

**Default path:** `EndToEndRunner` in `pipeline/end_to_end.py` (via `python -m pipeline`).

**Debug path:** `--oneshot` uses `Pipeline` in `pipeline/orchestrator.py` — one execute/validate/judge/analyze, optional one PCoder generation **without** re-evaluation, and **without** selection / summarizer / finalizer.

---

## 4. How to run

### Agent pipeline (end-to-end)

```bash
# Ollama (or other OpenAI-compat server) with models from config/models.yaml
PYTHONPATH=. python -m pipeline \
  --message "Generate a load model for a 100 MW AI data center. ..." \
  --target-mw 50
```

Useful flags:

| Flag | Meaning |
|------|---------|
| `--message` | User requirement (repeatable for multi-turn clarification) |
| `--target-mw FLOAT` | Sets `ObjectiveSpec.target_total_power_mw` |
| `--max-iterations N` | Overrides optimization loop budget |
| `--models-config PATH` | Alternate models YAML |
| `--runs-dir`, `--run-id` | Artifact location / fixed run id |
| `--oneshot` | Debug one-shot Pipeline (no final package) |

Interactive mode (omit `--message`): clarify until ready, then run the full chain once.

Artifacts: `runs/<run_id>/`; simple package: `runs/<run_id>/final/`.

### M1 deterministic simulator (no agents)

```bash
PYTHONPATH=. python main.py \
  --config config/datacenter.yaml \
  --output outputs/load_profile.csv
```

### Tests

```bash
PYTHONPATH=. pytest -q
```

### LLM configuration

See `config/models.yaml`. Auth is never stored in YAML; use `QWEN_API_KEY` / `OPENAI_API_KEY` if needed. Default local base URL is typically Ollama at `http://127.0.0.1:11434/v1`.

---

## 5. Primary electrical contract

### 5.1 User-facing CSV columns

```
time_seconds, total_power_mw, it_power_mw, cooling_power_mw, auxiliary_power_mw
```

Defined in `agents/programmer/contracts.py` (`PRIMARY_COLUMNS`) and enforced in Finalizer packaging.

### 5.2 PUE and overhead split (no double-counting)

```
total = it × PUE
overhead = total − it
cooling = overhead × cooling_fraction_of_overhead
auxiliary = overhead × (1 − cooling_fraction_of_overhead)
```

Implemented in `engine/electrical/facility.py` (`overhead_breakdown_w`, `total_power_w`).

**Assumption — cooling fraction default:** if `cooling_fraction_of_overhead` is unset on `DataCenterSpec`, electrical validation resolves it to **0.85** from `config/facility_defaults.yaml` (documented facility default, not vendor measurement). Explicit values on the spec override. Programmer/PCoder contracts instruct generated code to use the same default when the field is null and to list it in `assumptions_used`.

### 5.3 Detailed / research columns

Optional columns for research and deeper validation:

- `gpu_utilization`, `gpu_power_w`, `server_power_w`
- `apparent_power_mva`, `reactive_power_mvar`

May appear in execution CSVs and `final/load_profile_detailed.csv`.

### 5.4 Trusted physics APIs

Generated agent code should **compose** these modules (import paths after the package restructure):

- `engine.electrical.gpu.gpu_power_w`
- `engine.electrical.server.server_internal_power_w` / `server_input_power_w`
- `engine.electrical.facility.it_power_w`, `total_power_w`, `overhead_breakdown_w`, `apparent_power_va`, `reactive_power_var`

Do **not** call `engine.electrical.load_generator.generate_load_profile` as the agent public entrypoint — that M1 API uses `DatacenterConfig` and different column names.

### 5.5 Physics chain (conceptual)

```
GPU utilization → GPU power → server power (÷ PSU efficiency)
  → IT power × number_of_servers → total = IT × PUE
  → cooling + auxiliary overhead split → DataFrame → load_profile.csv
```

---

## 6. Feasibility vs validation vs objective

| Concern | Component | When | What it answers |
|---------|-----------|------|-----------------|
| **Feasibility** | `FeasibilityChecker` | Before coding | Can the *spec* (and optional MW target) fit idle/max power envelope vs site capacity? No time series. |
| **Validation** | `ElectricalValidator` | After execution | Does the *generated profile* obey electrical equations, capacity, PF, ramps, etc.? Hard pass/fail + score. |
| **Objective** | `ObjectiveEvaluator` | After metrics/CSV | How close is the profile to soft targets (e.g. `--target-mw`)? Ranking signal; not a hard gate by itself. |

Rule of thumb: feasibility blocks impossible *specs*; validation judges *profiles*; objective ranks *valid or measured* behavior against user targets.

---

## 7. Agents (`agents/`)

### 7.1 RequirementsAgent (`agents/requirements/`)

**Purpose.** Progressive clarification of user text into a typed `DataCenterSpec`, with a deterministic readiness gate and optional Communicator LLM review after the checklist passes.

**Key entrypoints.** `RequirementsAgent.process(message)` → `RequirementsAgentResult`; `evaluate_readiness()` in `validator.py`; schema in `schema.py`; merge in `state.py`.

**Flow**

1. LLM extracts fields from the latest message.
2. Merge into persistent state with provenance (`field_sources`).
3. Deterministic checklist (`REQUIRED_FOR_BASELINE` in `policy.py`): site capacity, servers, GPUs per server, GPU idle/max W, PSU efficiency, PUE, power factor, workload type, duration, timestep.
4. If checklist fails → clarification questions; status `needs_clarification`.
5. If checklist passes → Communicator LLM may still ask language/intent questions (cannot override a failed checklist).
6. Ready → `status=ready_for_programming` and a non-null `spec`.

**Assumptions**

- Optional schema fields (CPU/memory/other server W, cooling fraction, max ramp, random seed, GPU model, project name) are **not** required for readiness.
- The Communicator may still ask about optional fields; that is intentional HumanEvalComm-style behavior.
- Cooling fraction, if unset, is resolved later by generation/validation defaults (see §5.2).

**Artifacts.** `runs/<run_id>/requirements_state.json`, `history.jsonl` (events such as `USER_MESSAGE`, `EXTRACTION_RESULT`, `VALIDATION_RESULT`, `COMMUNICATOR_REVIEW`, `REQUIREMENTS_READY`).

**Wiring.** Upstream: user / CLI. Downstream: FeasibilityChecker → Programmer.

---

### 7.2 ProgrammerAgent (`agents/programmer/`)

**Purpose.** Generate untrusted `baseline.py` implementing `generate_load_profile(spec) → pandas.DataFrame`.

**Key entrypoints.** `ProgrammerAgent.generate(...)`; contracts in `contracts.py`; `spec_hash` fingerprinting.

**Checks before success.** Syntax only (`ast.parse`). Invalid syntax → `generation_failed`. There is **no** early smoke execution before Designer.

**Assumptions / contract**

- Required CLI: `python baseline.py --spec spec.json --output outputs/load_profile.csv`.
- Primary CSV columns as in §5.1.
- Use trusted `engine.electrical.*` APIs; do not invent GPU/PUE/PF values.
- If cooling fraction is null, use documented default 0.85 and list in `assumptions_used`.

**Artifacts.** `programmer/<generation_id>/baseline.py`, prompt/result JSON; promoted `programmer/baseline.py` when syntax-valid.

**Wiring.** Upstream: ready requirements. Downstream: Designer + OptimizationOrchestrator (baseline source).

---

### 7.3 DesignerAgent (`agents/designer/`)

**Purpose.** Emit an isolated pytest suite for the baseline (interface, output contract, bounds, equations, determinism, etc.). Does not execute tests or claim they passed.

**Key entrypoints.** `DesignerAgent.design(spec, programmer_result, source_code)`.

**Assumptions.** Tests must be independently importable (e.g. `import pandas as pd` when using `pd`). Prompts live in `prompts.yaml`; models role `designer`.

**Artifacts.** `designer/<design_id>/tests/…`, `test_plan.json`, `designer_result.json`.

**Wiring.** Upstream: Programmer. Downstream: CodeExecutor (tests copied into workspace) and optimization loop.

---

### 7.4 JudgeAgent (`agents/judge/`)

**Purpose.** Advisory critique after execution + electrical validation.

**Hard gates.** If the program failed to produce a profile, tests failed, or electrical validation failed, the verdict is forced to hard failure regardless of soft LLM opinion (`hard_gates.py`). Judge never alone decides selection eligibility.

**Policy.** Gated by optimizer `judge_policy`: `always` | `valid_candidates_only` | `disabled`.

**Artifacts.** `judge/<judge_id>/` assessment + prompts.

**Wiring.** Upstream: Executor + ElectricalValidator (+ context). Downstream: Analyzer; optional selection tie-break only if `use_judge_as_tiebreaker: true` (default false).

---

### 7.5 AnalyzerAgent (`agents/analyzer/`)

**Purpose.** Diagnose failure or objective miss; recommend `repair_candidate`, `improve_candidate`, `no_change_needed`, etc.

**Does not** override electrical truth or selection eligibility. Drives PCoder and stop conditions such as `stop_when_no_change_needed`.

**Artifacts.** `analysis/<analysis_id>/`.

**Wiring.** Upstream: full evaluation context. Downstream: PCoder / OptimizationOrchestrator stopping.

---

### 7.6 PCoderAgent (`agents/pcoder/`)

**Purpose.** Emit the next improved candidate module under `candidates/candidate_NNN/candidate.py`. Does not mutate `baseline.py`. Does not edit Designer tests.

**Important behaviors**

- Generation ≠ improvement until the candidate is re-executed and re-validated.
- If emitted source has the **same hash** as the prior candidate, the optimizer may stop with `REPEATED_CANDIDATE` (`stop_on_repeated_candidate: true`).
- Contracts instruct real source changes on repair actions (e.g. cooling/overhead handling).

**Artifacts.** `candidates/candidate_NNN/candidate.py`, `pcoder_result.json`, diffs, prompts.

**Wiring.** Upstream: Analyzer + prior source. Downstream: CandidateEvaluator (full re-eval).

---

### 7.7 SummarizerAgent (`agents/summarizer/`)

**Purpose.** Narrative explanation over a trusted `SummaryContext` built from selection/optimization facts. Non-authoritative.

**Note.** When no candidate is selected, context omits selected-evaluation metrics (`execution_id` / `important_metrics` may be empty). Prose about stop reasons can be imprecise; trust `optimization_result.json` / `selection_result.json`.

**Artifacts.** `summarizer/<summary_id>/`.

**Wiring.** Upstream: SelectionResult. Downstream: Finalizer (may use deterministic fallback summary if Summarizer fails).

---

## 8. Engine (`engine/`)

### 8.1 Electrical (`engine/electrical/`)

**Purpose.** Deterministic physics: GPU → server → IT → total/cooling/aux → apparent/reactive.

**Entrypoints.** `generate_load_profile` / `write_load_profile_csv` (M1); facility/gpu/server/workload helpers; `DatacenterConfig` for YAML-driven M1.

**LLM?** No.

**Wiring.** Used by `main.py` and by agent-generated code via trusted imports.

---

### 8.2 Executor (`engine/executor/`)

**Purpose.** Isolated subprocess: run candidate program, then pytest. Produces CSV; does **not** perform electrical validation.

**Defaults.** `config/executor.yaml` (program/test timeouts, typically 60s).

**Artifacts.** `executions/<execution_id>/` workspace, logs, `outputs/load_profile.csv`, result JSON.

**Statuses of note.** `success`, `tests_failed`, `program_failed`, `timeout`, `executor_error`.

---

### 8.3 Validation (`engine/validation/`)

**Purpose.** Authoritative electrical pass/fail, score, metrics, blocking violations.

**Entrypoint.** `ElectricalValidator.validate(spec, execution_result)`.

**Checks (examples).** data quality, time axis, GPU, server, IT power, facility (PUE / cooling-aux), capacity, power factor, reactive, ramp, energy.

**Defaults.** `config/validator.yaml` (rtol/atol, capacity warning %, etc.).

**Cooling fraction.** `resolve_cooling_fraction` uses the documented facility default when the spec field is `None` (see §5.2).

**Artifacts.** `validation/<validation_id>/`.

Also: `m1_validator` for the standalone `main.py` path.

---

### 8.4 Feasibility (`engine/feasibility/`)

**Purpose.** Fast pre-coding sanity: idle/max IT × PUE envelope vs site capacity and optional objective target. No simulation.

**Entrypoint.** `FeasibilityChecker.check(spec, objective=None)`.

**Blocks.** Minimum power above capacity; target above capacity / above model max / below idle; invalid cooling fraction bounds; insufficient fields.

**Wiring.** Runs in `EndToEndRunner` / `Pipeline` before Programmer; failure → `infeasible`.

---

### 8.5 Objectives (`engine/objectives/`)

**Purpose.** Soft targets and scoring (e.g. peak total MW vs `--target-mw`).

**Models.** `ObjectiveSpec`, `ObjectiveEvaluationResult`; `ObjectiveEvaluator.evaluate(...)`.

**CLI.** `--target-mw` builds `ObjectiveSpec(target_total_power_mw=..., field_sources={"target_total_power_mw": "user_confirmed"})`.

**Wiring.** Nested in candidate evaluations; used by selection lexicographic prefs and Finalizer `objective.json` / metrics.

---

### 8.6 Optimization (`engine/optimization/`)

**Purpose.** Bounded candidate generation and evaluation loop. Owns control flow, hard gates, lineage, and stop policy. Contains no electrical equations and no final selection packaging.

**Entrypoint.** `OptimizationOrchestrator.run(spec, baseline, designer_result, config=..., objective=...)`.

**Per-candidate evaluation (`CandidateEvaluator`).** Executor → ElectricalValidator → ObjectiveEvaluator → optional Judge → Analyzer.

**Defaults (`config/optimization.yaml`)**

| Setting | Default | Meaning |
|---------|---------|---------|
| `max_iterations` | 3 | PCoder iteration budget after baseline |
| `strategy` | `iterative` | Next candidate from prior candidate (vs `independent` from baseline) |
| `judge_policy` | `valid_candidates_only` | When to run Judge |
| `stop_when_valid` | false | Do not stop solely because a valid candidate appeared |
| `stop_when_no_change_needed` | true | Stop if Analyzer says no change (explains single-candidate success) |
| `stop_on_repeated_candidate` | true | Stop if PCoder emits identical hash |
| `max_consecutive_failures` | 3 | Early stop on repeated hard failures |
| `evaluate_baseline` | true | Always evaluate Programmer baseline first |

**Artifacts.** `optimization/<id>/optimization_result.json`, config snapshot, history.

---

### 8.7 Selection (`engine/selection/`)

**Purpose.** Stage 1 eligibility (hard gates + provenance), then Stage 2 lexicographic comparison among eligible candidates. No LLM choice.

**Entrypoint.** `CandidateSelector.select(optimization_result, spec)`.

**Eligibility excludes (`config/selection.yaml` defaults)** when requiring:

- Execution success (profile present; status success or tests_failed only for “execution_passed” nuance — tests must pass when `require_tests_pass`)
- Tests pass
- Electrical pass (and no blocking violations when required)
- Provenance match (spec_hash, execution/validation linkage, candidate hash)
- Baseline allowed (`allow_baseline: true`)

Judge/Analyzer opinions are **not** eligibility inputs.

**Comparison prefs (among eligible).** Prefer lower objective error, higher electrical score, lower warnings, lower peak capacity utilization, lower peak ramp, etc. Judge as tie-breaker is off by default. Energy is intentionally **not** an objective.

**Artifacts.** `selection/<id>/selection_result.json`, reports, history.

---

### 8.8 Finalization (`engine/finalization/`)

**Purpose.** Copy, hash-verify, and package authoritative `final/` deliverables. Narrative is non-authoritative.

**Entrypoint.** `Finalizer.finalize(spec, optimization_result, selection_result, summary_result, objective=...)`.

**Primary package contents (`runs/<run_id>/final/`)**

```
final_load_generator.py
load_profile.csv              # five primary columns only
specification.json
objective.json
metrics.json
validation_report.md / .json
optimization_summary.md / .json
final_summary.md / .json      # includes DATA CENTER POWER SUMMARY
manifest.json
README.md
```

Optional research: `load_profile_detailed.csv`, `metrics_detailed.json`.

**Diagnostic package** when `no_eligible_candidate` (subset without a winning generator/profile).

**Integrity.** Selected source SHA256 must match selection; primary CSV rewritten to five columns.

---

## 9. Shared (`shared/`)

### 9.1 `shared/llm`

OpenAI-compatible HTTP client, per-role config from `config/models.yaml`, JSON parse helpers, `build_*_llm` factories. Mock providers for offline tests. Secrets via environment variables only.

### 9.2 `shared/candidates`

Immutable `CandidateRecord` provenance model (ids, hashes, lineage, model metadata) used by optimization/PCoder plumbing.

### 9.3 `shared/experiments`

Optional multi-run experiment tracker (config + CSV results). Not required for a normal `python -m pipeline` run.

### 9.4 `shared/paths`

`repo_root()` walks upward to find `pyproject.toml` + `config/` so YAML loaders work after the `agents/` / `engine/` / `shared/` restructure.

---

## 10. Pipeline package

| Module | Role |
|--------|------|
| `pipeline/end_to_end.py` | `EndToEndRunner` — full path to Finalizer |
| `pipeline/orchestrator.py` | `Pipeline` — oneshot debug path |
| `pipeline/cli.py`, `__main__.py` | `python -m pipeline` |
| `pipeline/models.py` | `PipelineResult`, `EndToEndResult` and statuses |

**EndToEndRunner sequence**

1. Requirements until ready (else `needs_clarification`)
2. Feasibility (else `infeasible`)
3. Programmer (else `generation_failed`)
4. Designer (else `design_failed`)
5. OptimizationOrchestrator (else `optimization_failed`)
6. CandidateSelector
7. Summarizer
8. Finalizer → map status to `success` / `selected` / `no_eligible_candidate` / `finalization_failed`

---

## 11. `runs/<run_id>/` artifact map

| Path | Writer |
|------|--------|
| `requirements_state.json`, `history.jsonl` | Requirements (+ shared history appends) |
| `programmer/` | Programmer |
| `designer/` | Designer |
| `executions/` | CodeExecutor |
| `validation/` | ElectricalValidator |
| `judge/` | Judge |
| `analysis/` | Analyzer |
| `candidates/` | PCoder |
| `optimization/` | OptimizationOrchestrator |
| `selection/` | CandidateSelector |
| `summarizer/` | Summarizer |
| `final/` | Finalizer |

---

## 12. Config defaults

| File | Role / key assumptions |
|------|------------------------|
| `config/facility_defaults.yaml` | `cooling_fraction_of_overhead: 0.85` (documented default) |
| `config/datacenter.yaml` | M1 placeholder DatacenterConfig for `main.py` |
| `config/models.yaml` | Per-role LLM provider/model/timeouts (no secrets) |
| `config/optimization.yaml` | Loop policy (see §8.6) |
| `config/selection.yaml` | Eligibility + comparison flags (see §8.7) |
| `config/validator.yaml` | Numerical tolerances for ElectricalValidator |
| `config/executor.yaml` | Subprocess timeouts |

---

## 13. Agent vs deterministic responsibility matrix

| Component | Kind | Authority |
|-----------|------|-----------|
| RequirementsAgent | LLM | Produces `DataCenterSpec` |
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

---

## 14. Interpreting outcomes

| Observation | Meaning |
|-------------|---------|
| `needs_clarification` | Spec incomplete and/or Communicator questions |
| `infeasible` | Spec/target fails feasibility envelope |
| `success` + `selected=baseline`, `candidates_evaluated=1` | Baseline passed all hard gates; loop stopped (often `NO_CHANGE_NEEDED`) — **valid under gates**, not “perfect real-world” |
| `no_eligible_candidate` | Evaluated candidate(s) failed tests and/or electrical and/or provenance; or PCoder repeated hash and stopped early |
| Electrical score 100 | Passed validator checks for that profile |
| Summarizer prose | Explanatory only; trust `optimization_result.json` / `selection_result.json` / `manifest.json` for facts |

**Authoritative truth order:** ElectricalValidator + selection eligibility + Finalizer hashes ≫ Summarizer / Judge narrative.

---

## 15. Milestone status (project)

- **M1** — deterministic electrical load simulator (`engine/electrical/`)
- **M2** — deterministic ElectricalValidator (`engine/validation/`)
- **M3** — OptimizationOrchestrator + CandidateSelector
- **Summarizer + Finalizer** — narrative + authoritative `final/` package
- **Objective / Feasibility / Simple output** — `ObjectiveSpec`, `FeasibilityChecker`, primary total/IT/cooling/auxiliary CSV
- **Pipeline entry** — `python -m pipeline` end-to-end runner

---

*Document generated for the restructured package layout (`agents/` / `engine/` / `shared/`). If paths in older run trees differ, prefer this layout for new development.*
