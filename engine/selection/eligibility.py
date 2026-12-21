"""Stage 1: hard-gate eligibility and provenance checks.

JudgeAgent never decides eligibility. Electrical fail always excludes when required,
regardless of electrical_score or Judge verdict.
"""

from __future__ import annotations

from pathlib import Path

from engine.optimization.models import BASELINE_CANDIDATE_ID, CandidateEvaluation, OptimizationResult
from agents.pcoder.hashing import sha256_text
from agents.pcoder.manager import CANDIDATE_FILENAME, candidates_root
from agents.programmer.fingerprint import spec_hash
from agents.requirements.schema import DataCenterSpec
from engine.selection.models import CandidateEligibility, SelectionPolicy


def check_result_integrity(
    optimization_result: OptimizationResult,
    spec: DataCenterSpec | None,
) -> str | None:
    """Return a fatal selection_error reason, or None if selection may proceed."""
    if not optimization_result.evaluations:
        return "OptimizationResult has no evaluations"
    if spec is not None:
        digest = spec_hash(spec)
        if digest != optimization_result.spec_hash:
            return (
                f"spec_hash mismatch: provided={digest} "
                f"optimization={optimization_result.spec_hash}"
            )
    return None


def evaluate_eligibility(
    evaluation: CandidateEvaluation,
    optimization_result: OptimizationResult,
    policy: SelectionPolicy,
    *,
    runs_dir: Path | str | None = None,
) -> CandidateEligibility:
    """Compute hard-gate eligibility for one evaluation. Never uses Analyzer opinions."""
    reasons: list[str] = []
    execution = evaluation.execution_result
    electrical = evaluation.electrical_validation

    incomplete = execution is None or electrical is None
    if incomplete:
        reasons.append("INCOMPLETE_EVALUATION")

    execution_passed = False
    tests_passed = False
    required_artifacts_present = False
    electrical_passed = False
    blocking_count = 0

    if execution is not None:
        required_artifacts_present = execution.load_profile_path is not None
        execution_passed = (
            execution.status in {"success", "tests_failed"}
            and required_artifacts_present
        )
        tests_passed = execution.status == "success"
        if policy.require_execution_success:
            if not required_artifacts_present:
                reasons.append("MISSING_LOAD_PROFILE")
            elif execution.status not in {"success", "tests_failed"}:
                reasons.append("EXECUTION_FAILED")
        if policy.require_tests_pass and not tests_passed:
            reasons.append("TESTS_FAILED")
        if execution.spec_hash != optimization_result.spec_hash:
            reasons.append("PROVENANCE_MISMATCH")

    if electrical is not None:
        electrical_passed = bool(electrical.passed)
        blocking_count = len(electrical.blocking_violations)
        if policy.require_electrical_pass:
            if not electrical_passed:
                reasons.append("ELECTRICAL_VALIDATION_FAILED")
            if blocking_count > 0:
                reasons.append("BLOCKING_VIOLATIONS")
        if electrical.spec_hash != optimization_result.spec_hash:
            reasons.append("PROVENANCE_MISMATCH")
        if (
            execution is not None
            and electrical.execution_id != execution.execution_id
        ):
            reasons.append("PROVENANCE_MISMATCH")

    measured = evaluation.measured_validation
    if measured is not None and measured.blocking and not measured.passed:
        reasons.append("MEASURED_REALISM_MISMATCH")

    recorded = optimization_result.candidate_hashes.get(evaluation.candidate_id)
    if recorded is not None and recorded != evaluation.candidate_hash:
        reasons.append("PROVENANCE_MISMATCH")

    if (
        evaluation.candidate_id == BASELINE_CANDIDATE_ID
        and not policy.allow_baseline
    ):
        reasons.append("BASELINE_DISALLOWED")

    if runs_dir is not None:
        path_error = _verify_on_disk_hash(
            runs_dir,
            optimization_result.run_id,
            evaluation,
        )
        if path_error is not None:
            reasons.append(path_error)

    # Deduplicate while preserving order.
    unique_reasons = list(dict.fromkeys(reasons))
    eligible = len(unique_reasons) == 0
    return CandidateEligibility(
        candidate_id=evaluation.candidate_id,
        eligible=eligible,
        execution_passed=execution_passed,
        tests_passed=tests_passed,
        electrical_validation_passed=electrical_passed,
        blocking_violation_count=blocking_count,
        required_artifacts_present=required_artifacts_present,
        exclusion_reasons=unique_reasons,
    )


def _verify_on_disk_hash(
    runs_dir: Path | str,
    run_id: str,
    evaluation: CandidateEvaluation,
) -> str | None:
    """Optional on-disk SHA check. Missing files are not an error (unit tests)."""
    if evaluation.candidate_id == BASELINE_CANDIDATE_ID:
        return None
    path = (
        candidates_root(runs_dir, run_id)
        / evaluation.candidate_id
        / CANDIDATE_FILENAME
    )
    if not path.is_file():
        return None
    if sha256_text(path.read_text(encoding="utf-8")) != evaluation.candidate_hash:
        return "PROVENANCE_MISMATCH"
    return None
