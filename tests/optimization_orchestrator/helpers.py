"""Doubles and builders for OptimizationOrchestrator tests. Offline only."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agents.analyzer.providers.mock import MockAnalyzerLLM
from agents.designer.models import DesignerResult, TestPlan
from engine.executor.models import ExecutionResult
from agents.judge.providers.mock import MockJudgeLLM
from engine.optimization.models import OptimizationConfig
from engine.optimization.orchestrator import OptimizationOrchestrator
from agents.pcoder.models import PCoderGeneration
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.programmer.providers.mock import BASELINE_SOURCE
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.validation.models import (
    ElectricalMetrics,
    ElectricalValidationResult,
    ValidationViolation,
)

RUN_ID = "opt-run"
MALFORMED_SOURCE = "def generate_load_profile(spec):\n    return (\n"


def make_spec(**overrides: object) -> DataCenterSpec:
    payload: dict[str, object] = {
        "site_capacity_mw": 100,
        "number_of_nodes": 10_000,
        "gpus_per_node": 8,
        "gpu_idle_w": 100,
        "gpu_max_w": 700,
        "cpu_power_w": 300,
        "memory_power_w": 150,
        "other_node_power_w": 100,
        "psu_efficiency": 0.95,
        "pue": 1.2,
        "power_factor": 0.95,
        "cooling_fraction_of_overhead": 0.85,
        "workload_type": "training",
        "duration_hours": 1,
        "timestep_seconds": 60,
        "random_seed": 42,
    }
    payload.update(overrides)
    return DataCenterSpec.model_validate(payload)


def make_baseline(
    spec: DataCenterSpec,
    *,
    run_id: str = RUN_ID,
    source: str = BASELINE_SOURCE,
    output_file: str = "baseline.py",
    status: str = "generated",
) -> ProgrammerResult:
    return ProgrammerResult(
        run_id=run_id,
        generation_id="generation_001",
        status=status,  # type: ignore[arg-type]
        source_code=source,
        output_file=output_file,
        generation_metadata={"spec_hash": spec_hash(spec), "spec_revision": 1},
        entrypoint="generate_load_profile",
    )


def make_designer(
    spec: DataCenterSpec,
    *,
    run_id: str = RUN_ID,
    generated_test_files: list[str] | None = None,
    spec_hash_override: str | None = None,
    status: str = "designed",
) -> DesignerResult:
    digest = spec_hash_override or spec_hash(spec)
    return DesignerResult(
        run_id=run_id,
        design_id="design_001",
        status=status,  # type: ignore[arg-type]
        spec_hash=digest,
        baseline_generation_id="generation_001",
        test_plan=TestPlan(baseline_generation_id="generation_001", spec_hash=digest),
        generated_test_files=generated_test_files or ["tests/test_baseline.py"],
        prompt_version="designer_v1",
        created_at=utc_now(),
    )


def variant_source(tag: str) -> str:
    """A distinct but contract-valid candidate source (unique SHA-256)."""
    return BASELINE_SOURCE.replace(
        '"""Generated baseline AI data-center electrical load model."""',
        f'"""Candidate variant {tag} AI data-center electrical load model."""',
        1,
    )


def generation(tag: str, *, actions: tuple[str, ...] = ("IA001",)) -> PCoderGeneration:
    return PCoderGeneration(
        source_code=variant_source(tag),
        implemented_actions=list(actions),
        change_summary=[f"variant {tag}"],
        preserved_constraints=["preserve GPU power equation"],
    )


def malformed_generation() -> PCoderGeneration:
    return PCoderGeneration(
        source_code=MALFORMED_SOURCE,
        implemented_actions=["IA001"],
        change_summary=["bad syntax"],
    )


def baseline_copy_generation() -> PCoderGeneration:
    """Identical to baseline source; must be detected as a repeated candidate."""
    return PCoderGeneration(
        source_code=BASELINE_SOURCE,
        implemented_actions=["IA001"],
        change_summary=["no effective change"],
    )


@dataclass
class ExecutionScript:
    status: str = "success"
    has_profile: bool = True
    tests_passed: int | None = 8
    tests_failed: int | None = 0
    runtime_seconds: float = 1.0


@dataclass
class ValidationScript:
    passed: bool = True
    score: float = 100.0
    violation_codes: tuple[str, ...] = ()
    peak_facility_power_mw: float = 50.0
    peak_ramp_mw_per_min: float = 1.0
    status: str | None = None


class ScriptedExecutor:
    """Stands in for CodeExecutor. Records the candidate source it was given."""

    def __init__(
        self,
        scripts: list[ExecutionScript] | None = None,
        *,
        default: ExecutionScript | None = None,
        log: list[str] | None = None,
    ) -> None:
        self.scripts = list(scripts or [])
        self.default = default or ExecutionScript()
        self.calls: list[tuple[str, str]] = []
        self.log = log if log is not None else []

    def execute(
        self,
        spec: DataCenterSpec,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        *,
        candidate_source: str | None = None,
        candidate_id: str = "baseline",
    ) -> ExecutionResult:
        script = self.scripts.pop(0) if self.scripts else self.default
        source = (
            candidate_source
            if candidate_source is not None
            else programmer_result.source_code
        )
        self.calls.append((candidate_id, source))
        self.log.append(f"executor:{candidate_id}")
        index = len(self.calls)
        execution_id = f"execution_{index:03d}"
        profile = (
            f"/tmp/optimization-tests/{execution_id}/workspace/outputs/load_profile.csv"
            if script.has_profile
            else None
        )
        return ExecutionResult(
            run_id=programmer_result.run_id,
            execution_id=execution_id,
            status=script.status,  # type: ignore[arg-type]
            baseline_generation_id=programmer_result.generation_id,
            design_id=designer_result.design_id,
            spec_hash=spec_hash(spec),
            tests_collected=script.tests_passed,
            tests_passed=script.tests_passed,
            tests_failed=script.tests_failed,
            load_profile_path=profile,
            runtime_seconds=script.runtime_seconds,
            timeout_seconds=60.0,
            created_at=utc_now(),
        )


class ScriptedValidator:
    """Stands in for ElectricalValidator, honoring its missing-CSV contract."""

    def __init__(
        self,
        scripts: list[ValidationScript] | None = None,
        *,
        default: ValidationScript | None = None,
        raise_error: Exception | None = None,
        log: list[str] | None = None,
    ) -> None:
        self.scripts = list(scripts or [])
        self.default = default or ValidationScript()
        self.raise_error = raise_error
        self.calls: list[str] = []
        self.missing_profile_calls: list[str] = []
        self.log = log if log is not None else []

    def validate(
        self,
        spec: DataCenterSpec,
        execution_result: ExecutionResult,
    ) -> ElectricalValidationResult:
        self.calls.append(execution_result.execution_id)
        self.log.append(f"validator:{execution_result.execution_id}")
        if self.raise_error is not None:
            raise self.raise_error
        index = len(self.calls)
        validation_id = f"validation_{index:03d}"
        digest = spec_hash(spec)
        if execution_result.load_profile_path is None:
            # Mirrors the real validator: no CSV means no equation checks at all.
            self.missing_profile_calls.append(execution_result.execution_id)
            return self._error_result(
                execution_result,
                validation_id,
                digest,
                reason=(
                    "execution did not produce an accepted load_profile.csv; "
                    f"execution status={execution_result.status}"
                ),
            )
        script = self.scripts.pop(0) if self.scripts else self.default
        if script.status == "validation_error":
            return self._error_result(
                execution_result,
                validation_id,
                digest,
                reason="validator could not read the profile",
            )
        violations = [
            ValidationViolation(
                code=code,
                category="capacity" if "CAPACITY" in code else "ramp_rate",
                severity="critical",
                message=f"{code} detected",
                blocking=True,
            )
            for code in script.violation_codes
        ]
        return ElectricalValidationResult(
            run_id=execution_result.run_id,
            validation_id=validation_id,
            execution_id=execution_result.execution_id,
            status="passed" if script.passed else "failed",
            spec_hash=digest,
            passed=script.passed,
            blocking_violations=violations,
            warnings=[],
            metrics=ElectricalMetrics(
                site_capacity_mw=float(spec.site_capacity_mw or 0),
                peak_facility_power_mw=script.peak_facility_power_mw,
                peak_ramp_mw_per_min=script.peak_ramp_mw_per_min,
                facility_energy_mwh=42.0,
            ),
            score=script.score,
            checks_total=10,
            checks_passed=10 if script.passed else 8,
            checks_failed=0 if script.passed else 2,
            validator_version="electrical_validator_v1",
            created_at=utc_now(),
            baseline_generation_id=execution_result.baseline_generation_id,
            design_id=execution_result.design_id,
        )

    def _error_result(
        self,
        execution_result: ExecutionResult,
        validation_id: str,
        digest: str,
        *,
        reason: str,
    ) -> ElectricalValidationResult:
        return ElectricalValidationResult(
            run_id=execution_result.run_id,
            validation_id=validation_id,
            execution_id=execution_result.execution_id,
            status="validation_error",
            spec_hash=digest,
            passed=False,
            metrics=ElectricalMetrics(),
            score=0.0,
            checks_total=0,
            checks_passed=0,
            checks_failed=0,
            validator_version="electrical_validator_v1",
            created_at=utc_now(),
            baseline_generation_id=execution_result.baseline_generation_id,
            design_id=execution_result.design_id,
            validation_error_reason=reason,
        )


class SequencePCoderLLM:
    """Returns queued generations. Optional observer runs before each response."""

    def __init__(
        self,
        generations: list[PCoderGeneration] | None = None,
        *,
        default: PCoderGeneration | None = None,
        observer: Callable[[int], None] | None = None,
        log: list[str] | None = None,
    ) -> None:
        self._generations = list(generations or [])
        self._default = default or generation("default")
        self._observer = observer
        self.calls = 0
        self.prompts: list[str] = []
        self.log = log if log is not None else []

    def generate_improved_code(self, prompt: str) -> PCoderGeneration:
        self.calls += 1
        self.prompts.append(prompt)
        self.log.append(f"pcoder:{self.calls}")
        if self._observer is not None:
            self._observer(self.calls)
        if self._generations:
            return self._generations.pop(0)
        return self._default


@dataclass
class Harness:
    orchestrator: OptimizationOrchestrator
    executor: ScriptedExecutor
    validator: ScriptedValidator
    pcoder_llm: SequencePCoderLLM
    judge_llm: MockJudgeLLM
    analyzer_llm: MockAnalyzerLLM
    log: list[str] = field(default_factory=list)


def make_harness(
    tmp_path: Path,
    *,
    run_id: str = RUN_ID,
    executor: ScriptedExecutor | None = None,
    validator: ScriptedValidator | None = None,
    pcoder_llm: SequencePCoderLLM | None = None,
    judge_llm: MockJudgeLLM | None = None,
    analyzer_llm: MockAnalyzerLLM | None = None,
) -> Harness:
    log: list[str] = []
    exec_double = executor or ScriptedExecutor(log=log)
    val_double = validator or ScriptedValidator(log=log)
    exec_double.log = log
    val_double.log = log
    pcoder = pcoder_llm or SequencePCoderLLM(log=log)
    pcoder.log = log
    judge = judge_llm or MockJudgeLLM()
    analyzer = analyzer_llm or MockAnalyzerLLM()
    orchestrator = OptimizationOrchestrator(
        runs_dir=str(tmp_path),
        run_id=run_id,
        executor=exec_double,  # type: ignore[arg-type]
        validator=val_double,  # type: ignore[arg-type]
        judge_llm=judge,
        analyzer_llm=analyzer,
        pcoder_llm=pcoder,
    )
    return Harness(
        orchestrator=orchestrator,
        executor=exec_double,
        validator=val_double,
        pcoder_llm=pcoder,
        judge_llm=judge,
        analyzer_llm=analyzer,
        log=log,
    )


def config(**overrides: object) -> OptimizationConfig:
    payload: dict[str, object] = {
        "max_iterations": 2,
        "strategy": "iterative",
        "run_judge": True,
        "min_valid_candidates": 0,
        "generate_variants": False,
        "stop_when_no_change_needed": True,
        "stop_on_repeated_candidate": True,
        "max_consecutive_failures": 10,
        "max_consecutive_duplicates": 5,
        "evaluate_baseline": True,
        "preserve_all_candidates": True,
    }
    # Legacy stop_when_valid only maps when min_valid_candidates is absent.
    if "stop_when_valid" in overrides and "min_valid_candidates" not in overrides:
        payload.pop("min_valid_candidates", None)
    payload.update(overrides)
    return OptimizationConfig.model_validate(payload)


def capacity_failure() -> ValidationScript:
    return ValidationScript(
        passed=False,
        score=72.0,
        violation_codes=("SITE_CAPACITY_EXCEEDED",),
        peak_facility_power_mw=120.0,
    )


def ramp_failure() -> ValidationScript:
    return ValidationScript(
        passed=False,
        score=91.0,
        violation_codes=("RAMP_RATE_EXCEEDED",),
        peak_facility_power_mw=95.0,
        peak_ramp_mw_per_min=40.0,
    )


def all_pass() -> ValidationScript:
    return ValidationScript(passed=True, score=100.0)
