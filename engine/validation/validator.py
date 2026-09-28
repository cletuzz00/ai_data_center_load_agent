"""ElectricalValidator: deterministic agent-pipeline engineering validation.

Does not call an LLM. Does not modify load_profile.csv or generated code.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from engine.executor.models import ExecutionResult
from agents.programmer.fingerprint import spec_hash
from agents.requirements.policy import REQUIRED_FOR_BASELINE
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import append_history, utc_now
from engine.validation.checks import EQUATION_CHECKS, validate_data_quality
from engine.validation.checks._helpers import violation
from engine.validation.config import ValidationToleranceConfig, config_hash, load_validator_config
from engine.validation.models import CheckResult, ElectricalMetrics, ElectricalValidationResult
from engine.validation.policy import VALIDATOR_VERSION
from engine.validation.provenance import file_sha256, new_validation_id, resolve_baseline_path
from engine.validation.scoring import compute_score
from engine.validation.storage import (
    EVENT_BLOCKING_VIOLATION_FOUND,
    EVENT_ELECTRICAL_VALIDATION_COMPLETED,
    EVENT_ELECTRICAL_VALIDATION_FAILED,
    EVENT_ELECTRICAL_VALIDATION_STARTED,
    EVENT_VALIDATION_CHECK_COMPLETED,
    write_validation_artifacts,
)


class ElectricalValidator:
    def __init__(
        self,
        runs_dir: str | Path = "runs",
        config_path: str | Path | None = None,
    ) -> None:
        self.runs_dir = str(runs_dir)
        self.config_path = Path(config_path) if config_path is not None else None
        self.config: ValidationToleranceConfig = load_validator_config(self.config_path)
        self._config_hash = config_hash(self.config_path)

    def validate(
        self,
        spec: DataCenterSpec,
        execution_result: ExecutionResult,
    ) -> ElectricalValidationResult:
        validation_id = new_validation_id()
        now = utc_now()
        digest = spec_hash(spec)
        baseline_path = resolve_baseline_path(execution_result.load_profile_path)
        baseline_digest = file_sha256(baseline_path) if baseline_path else None

        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_ELECTRICAL_VALIDATION_STARTED,
            {
                "validation_id": validation_id,
                "execution_id": execution_result.execution_id,
                "spec_hash": digest,
            },
            revision_number=0,
        )

        error = self._precondition_error(spec, execution_result, digest)
        if error is not None:
            result = self._error_result(
                validation_id=validation_id,
                execution_result=execution_result,
                spec_hash_value=digest,
                baseline_hash=baseline_digest,
                reason=error,
                created_at=now,
            )
            write_validation_artifacts(self.runs_dir, result)
            append_history(
                self.runs_dir,
                execution_result.run_id,
                EVENT_ELECTRICAL_VALIDATION_FAILED,
                {
                    "validation_id": validation_id,
                    "reason": error,
                    "status": result.status,
                },
                revision_number=0,
            )
            return result

        frame = pd.read_csv(execution_result.load_profile_path)
        check_results = self._run_checks(frame, spec)

        for check in check_results:
            append_history(
                self.runs_dir,
                execution_result.run_id,
                EVENT_VALIDATION_CHECK_COMPLETED,
                {
                    "validation_id": validation_id,
                    "check_name": check.check_name,
                    "passed": check.passed,
                    "skipped": check.skipped,
                },
                revision_number=0,
            )

        all_violations = [v for check in check_results for v in check.violations]
        blocking = [v for v in all_violations if v.blocking]
        warnings = [v for v in all_violations if not v.blocking]
        for item in blocking:
            append_history(
                self.runs_dir,
                execution_result.run_id,
                EVENT_BLOCKING_VIOLATION_FOUND,
                {"validation_id": validation_id, "code": item.code},
                revision_number=0,
            )

        metrics = _merge_metrics(check_results, spec)
        score = compute_score(check_results)
        passed = len(blocking) == 0
        failed_names = [
            c.check_name for c in check_results if not c.passed and not c.skipped
        ]
        checks_total = len([c for c in check_results if not c.skipped])
        checks_passed = len([c for c in check_results if c.passed and not c.skipped])
        checks_failed = len(failed_names)

        result = ElectricalValidationResult(
            run_id=execution_result.run_id,
            validation_id=validation_id,
            execution_id=execution_result.execution_id,
            status="passed" if passed else "failed",
            spec_hash=digest,
            passed=passed,
            blocking_violations=blocking,
            warnings=warnings,
            metrics=metrics,
            score=score,
            checks_total=checks_total,
            checks_passed=checks_passed,
            checks_failed=checks_failed,
            validator_version=VALIDATOR_VERSION,
            created_at=now,
            baseline_generation_id=execution_result.baseline_generation_id,
            design_id=execution_result.design_id,
            baseline_hash=baseline_digest,
            config_hash=self._config_hash,
            failed_check_names=failed_names,
        )
        write_validation_artifacts(self.runs_dir, result)
        event = (
            EVENT_ELECTRICAL_VALIDATION_COMPLETED
            if passed
            else EVENT_ELECTRICAL_VALIDATION_FAILED
        )
        append_history(
            self.runs_dir,
            execution_result.run_id,
            event,
            {
                "validation_id": validation_id,
                "status": result.status,
                "passed": passed,
                "score": score,
                "checks_failed": checks_failed,
            },
            revision_number=0,
        )
        return result

    def _precondition_error(
        self,
        spec: DataCenterSpec,
        execution_result: ExecutionResult,
        digest: str,
    ) -> str | None:
        if not execution_result.load_profile_path:
            return (
                "execution did not produce an accepted load_profile.csv; "
                f"execution status={execution_result.status}"
            )
        path = Path(execution_result.load_profile_path)
        if not path.is_file() or path.stat().st_size <= 0:
            return f"load_profile.csv missing or empty: {path}"
        if digest != execution_result.spec_hash:
            return (
                f"spec_hash mismatch: provided={digest} "
                f"execution={execution_result.spec_hash}"
            )
        missing = [
            name
            for name in REQUIRED_FOR_BASELINE
            if getattr(spec, name) is None
        ]
        if missing:
            return "spec missing required fields: " + ", ".join(sorted(missing))
        return None

    def _run_checks(
        self,
        frame: pd.DataFrame,
        spec: DataCenterSpec,
    ) -> list[CheckResult]:
        results: list[CheckResult] = []
        try:
            dq = validate_data_quality(frame, spec, self.config)
        except Exception as exc:  # noqa: BLE001 — isolate validator bugs
            dq = CheckResult(
                check_name="data_quality",
                passed=False,
                violations=[
                    violation(
                        code="VALIDATION_CHECK_ERROR",
                        category="contract",
                        severity="critical",
                        message=f"data_quality raised: {exc}",
                    )
                ],
            )
        results.append(dq)

        skip_equations = (not dq.passed) or any(
            v.code == "MISSING_REQUIRED_COLUMN" for v in dq.violations
        )
        for check_fn in EQUATION_CHECKS:
            name = check_fn.__name__.removeprefix("validate_")
            if skip_equations:
                results.append(
                    CheckResult(check_name=name, passed=False, skipped=True)
                )
                continue
            try:
                results.append(check_fn(frame, spec, self.config))
            except Exception as exc:  # noqa: BLE001
                results.append(
                    CheckResult(
                        check_name=name,
                        passed=False,
                        violations=[
                            violation(
                                code="VALIDATION_CHECK_ERROR",
                                category="contract",
                                severity="critical",
                                message=f"{name} raised: {exc}",
                            )
                        ],
                    )
                )
        return results

    def _error_result(
        self,
        *,
        validation_id: str,
        execution_result: ExecutionResult,
        spec_hash_value: str,
        baseline_hash: str | None,
        reason: str,
        created_at: str,
    ) -> ElectricalValidationResult:
        return ElectricalValidationResult(
            run_id=execution_result.run_id,
            validation_id=validation_id,
            execution_id=execution_result.execution_id,
            status="validation_error",
            spec_hash=spec_hash_value,
            passed=False,
            blocking_violations=[],
            warnings=[],
            metrics=ElectricalMetrics(),
            score=0.0,
            checks_total=0,
            checks_passed=0,
            checks_failed=0,
            validator_version=VALIDATOR_VERSION,
            created_at=created_at,
            baseline_generation_id=execution_result.baseline_generation_id,
            design_id=execution_result.design_id,
            baseline_hash=baseline_hash,
            config_hash=self._config_hash,
            validation_error_reason=reason,
        )


def _merge_metrics(
    check_results: list[CheckResult],
    spec: DataCenterSpec,
) -> ElectricalMetrics:
    merged: dict = {"site_capacity_mw": float(spec.site_capacity_mw) if spec.site_capacity_mw is not None else None}
    for check in check_results:
        merged.update({k: v for k, v in check.metrics.items() if v is not None or k not in merged})
    known = set(ElectricalMetrics.model_fields)
    return ElectricalMetrics.model_validate({k: v for k, v in merged.items() if k in known})
