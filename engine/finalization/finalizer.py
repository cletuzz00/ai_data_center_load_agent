"""Deterministic Finalizer: package selected artifacts with integrity verification.

Never calls an LLM. Never executes candidate code. Never mutates upstream trees.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from uuid import uuid4

from engine.finalization.fallback_summary import build_fallback_summary
from engine.finalization.integrity import sha256_file, verify_manifest
from engine.finalization.manifest import build_manifest, write_manifest
from engine.finalization.models import (
    EngineeringValidationStatus,
    FinalArtifact,
    FinalizationResult,
)
from engine.finalization.power_summary import render_power_summary_md
from engine.finalization.reporting import (
    build_optimization_summary_payload,
    render_final_summary_md,
    render_optimization_summary_md,
    render_package_readme,
)
from engine.optimization.models import CandidateEvaluation, OptimizationResult
from agents.programmer.fingerprint import spec_hash
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import append_history, utc_now
from engine.selection.models import SelectionResult
from engine.selection.storage import resolve_candidate_path
from agents.summarizer.context_builder import resolve_selected_evaluation
from agents.summarizer.models import SummaryResult
from engine.validation.reporting import render_validation_report

EVENT_FINALIZATION_STARTED = "finalization_started"
EVENT_FINAL_ARTIFACT_COPIED = "final_artifact_copied"
EVENT_FINAL_ARTIFACT_VERIFIED = "final_artifact_verified"
EVENT_FINAL_MANIFEST_CREATED = "final_manifest_created"
EVENT_FINALIZATION_COMPLETED = "finalization_completed"
EVENT_FINALIZATION_FAILED = "finalization_failed"

SUCCESS_ARTIFACTS = [
    "final_load_generator.py",
    "load_profile.csv",
    "specification.json",
    "objective.json",
    "metrics.json",
    "validation_report.json",
    "validation_report.md",
    "optimization_summary.json",
    "optimization_summary.md",
    "final_summary.json",
    "final_summary.md",
    "README.md",
]

PRIMARY_PROFILE_COLUMNS = (
    "time_seconds",
    "total_power_mw",
    "it_power_mw",
    "cooling_power_mw",
    "auxiliary_power_mw",
)

DIAGNOSTIC_ARTIFACTS = [
    "specification.json",
    "optimization_summary.json",
    "optimization_summary.md",
    "final_summary.json",
    "final_summary.md",
    "README.md",
]


class Finalizer:
    """Copy + verify + package. Authority never comes from SummaryResult."""

    def __init__(self, runs_dir: str | Path = "runs") -> None:
        self.runs_dir = Path(runs_dir)

    def finalize(
        self,
        spec: DataCenterSpec,
        optimization_result: OptimizationResult,
        selection_result: SelectionResult,
        summary_result: SummaryResult | None = None,
        objective=None,
    ) -> FinalizationResult:
        finalization_id = f"finalization_{uuid4().hex[:12]}"
        run_id = optimization_result.run_id
        created_at = utc_now()
        final_dir = self.runs_dir / run_id / "final"
        tmp_dir = self.runs_dir / run_id / "final_tmp"

        append_history(
            self.runs_dir,
            run_id,
            EVENT_FINALIZATION_STARTED,
            {
                "finalization_id": finalization_id,
                "selection_id": selection_result.selection_id,
                "selection_status": selection_result.status,
            },
            revision_number=0,
        )

        try:
            if selection_result.status == "selection_error":
                raise FinalizationError(
                    selection_result.error_reason
                    or "SelectionResult.status is selection_error"
                )

            if selection_result.status == "no_eligible_candidate":
                return self._finalize_diagnostic(
                    spec=spec,
                    optimization_result=optimization_result,
                    selection_result=selection_result,
                    summary_result=summary_result,
                    finalization_id=finalization_id,
                    final_dir=final_dir,
                    tmp_dir=tmp_dir,
                    created_at=created_at,
                )

            if selection_result.status != "selected":
                raise FinalizationError(
                    f"unsupported selection status: {selection_result.status}"
                )

            return self._finalize_selected(
                spec=spec,
                optimization_result=optimization_result,
                selection_result=selection_result,
                summary_result=summary_result,
                objective=objective,
                finalization_id=finalization_id,
                final_dir=final_dir,
                tmp_dir=tmp_dir,
                created_at=created_at,
            )
        except FinalizationError as exc:
            append_history(
                self.runs_dir,
                run_id,
                EVENT_FINALIZATION_FAILED,
                {
                    "finalization_id": finalization_id,
                    "error_reason": str(exc),
                },
                revision_number=0,
            )
            _cleanup_tmp(tmp_dir)
            return FinalizationResult(
                run_id=run_id,
                finalization_id=finalization_id,
                status="finalization_failed",
                selected_candidate_id=selection_result.selected_candidate_id,
                selected_candidate_hash=selection_result.selected_candidate_hash,
                final_directory=str(final_dir),
                artifacts=[],
                manifest_path=None,
                engineering_validation_status="unavailable",
                warnings=[],
                error_reason=str(exc),
                created_at=created_at,
            )

    def _finalize_selected(
        self,
        *,
        spec: DataCenterSpec,
        optimization_result: OptimizationResult,
        selection_result: SelectionResult,
        summary_result: SummaryResult | None,
        objective,
        finalization_id: str,
        final_dir: Path,
        tmp_dir: Path,
        created_at: str,
    ) -> FinalizationResult:
        evaluation = resolve_selected_evaluation(optimization_result, selection_result)
        error = _precondition_selected(
            spec, optimization_result, selection_result, evaluation, self.runs_dir
        )
        if error:
            raise FinalizationError(error)
        assert evaluation is not None
        assert evaluation.execution_result is not None
        assert evaluation.electrical_validation is not None

        warnings: list[str] = []
        summary, used_fallback = _resolve_summary(
            spec,
            optimization_result,
            selection_result,
            evaluation,
            summary_result,
            warnings,
        )

        source_path = _resolve_source_path(
            self.runs_dir,
            optimization_result,
            selection_result,
        )
        if source_path is None or not source_path.is_file():
            raise FinalizationError(
                f"selected candidate source missing: {selection_result.selected_candidate_id}"
            )

        profile_path = Path(evaluation.execution_result.load_profile_path or "")
        if not profile_path.is_file():
            raise FinalizationError(
                f"selected load profile missing: {evaluation.execution_result.load_profile_path}"
            )

        expected_hash = selection_result.selected_candidate_hash
        if expected_hash is None:
            raise FinalizationError("selected_candidate_hash is required")
        source_hash = sha256_file(source_path)
        if source_hash != expected_hash:
            raise FinalizationError(
                f"candidate hash mismatch before copy: expected={expected_hash} observed={source_hash}"
            )

        _prepare_tmp(tmp_dir)

        generator_dest = tmp_dir / "final_load_generator.py"
        shutil.copy2(source_path, generator_dest)
        copied_hash = sha256_file(generator_dest)
        if copied_hash != expected_hash:
            raise FinalizationError(
                f"final generator hash mismatch: expected={expected_hash} observed={copied_hash}"
            )
        _history_copied(
            self.runs_dir,
            optimization_result.run_id,
            finalization_id,
            "final_load_generator.py",
            str(source_path),
        )

        profile_dest = tmp_dir / "load_profile.csv"
        _write_primary_profile(profile_path, profile_dest)
        detailed_dest = tmp_dir / "load_profile_detailed.csv"
        shutil.copy2(profile_path, detailed_dest)
        _history_copied(
            self.runs_dir,
            optimization_result.run_id,
            finalization_id,
            "load_profile.csv",
            str(profile_path),
        )

        digest = spec_hash(spec)
        _write_json(tmp_dir / "specification.json", spec.model_dump(mode="json"))
        _write_json(
            tmp_dir / "objective.json",
            {} if objective is None else objective.model_dump(mode="json"),
        )

        electrical = evaluation.electrical_validation
        obj_eval = evaluation.objective_evaluation
        m = electrical.metrics
        metrics_payload = {
            "peak_total_power_mw": m.peak_total_power_mw or m.peak_facility_power_mw,
            "average_total_power_mw": m.average_total_power_mw or m.average_facility_power_mw,
            "peak_it_power_mw": m.peak_it_power_mw,
            "average_it_power_mw": m.average_it_power_mw,
            "peak_cooling_power_mw": m.peak_cooling_power_mw,
            "average_cooling_power_mw": m.average_cooling_power_mw,
            "peak_auxiliary_power_mw": m.peak_auxiliary_power_mw,
            "average_auxiliary_power_mw": m.average_auxiliary_power_mw,
            "total_energy_mwh": m.total_energy_mwh,
            "it_energy_mwh": m.it_energy_mwh,
            "cooling_energy_mwh": m.cooling_energy_mwh,
            "auxiliary_energy_mwh": m.auxiliary_energy_mwh,
            "site_capacity_mw": m.site_capacity_mw,
            "peak_capacity_utilization_percent": m.peak_capacity_utilization_percent,
            "capacity_headroom_mw": m.capacity_headroom_mw,
            "objective_target_mw": None if obj_eval is None else obj_eval.target_total_power_mw,
            "objective_error_percent": None if obj_eval is None else obj_eval.target_error_percent,
            "electrical_validation_status": "passed" if electrical.passed else "failed",
            "candidate_id": evaluation.candidate_id,
            "candidate_hash": evaluation.candidate_hash,
            "execution_id": evaluation.execution_result.execution_id,
            "validation_id": electrical.validation_id,
            "spec_hash": electrical.spec_hash,
        }
        _write_json(tmp_dir / "metrics.json", metrics_payload)
        measured = evaluation.measured_validation
        if measured is not None:
            _write_json(
                tmp_dir / "measured_library.json",
                {
                    "soft_guide": measured.soft_guide,
                    "blocking": measured.blocking,
                    "passed": measured.passed,
                    "code": measured.code,
                    "message": measured.message,
                    "best_peer_id": measured.best_peer_id,
                    "measured_best_distance": measured.measured_best_distance,
                    "peers": [p.model_dump(mode="json") for p in measured.peers],
                    "repair_hints": measured.repair_hints,
                    "notes": measured.notes,
                },
            )
        _write_json(
            tmp_dir / "metrics_detailed.json",
            {
                "metrics": electrical.metrics.model_dump(mode="json"),
                "score": electrical.score,
                "validator_version": electrical.validator_version,
            },
        )

        _write_json(
            tmp_dir / "validation_report.json",
            electrical.model_dump(mode="json"),
        )
        (tmp_dir / "validation_report.md").write_text(
            render_validation_report(electrical),
            encoding="utf-8",
        )

        opt_payload = build_optimization_summary_payload(
            optimization_result, selection_result
        )
        _write_json(tmp_dir / "optimization_summary.json", opt_payload)
        (tmp_dir / "optimization_summary.md").write_text(
            render_optimization_summary_md(opt_payload),
            encoding="utf-8",
        )

        _write_text(tmp_dir / "final_summary.json", summary.model_dump_json(indent=2))
        summary_md = render_final_summary_md(summary) + "\n" + render_power_summary_md(
            site_capacity_mw=spec.site_capacity_mw,
            metrics=electrical.metrics,
            electrical_passed=bool(electrical.passed),
            selected_candidate_id=selection_result.selected_candidate_id,
        )
        (tmp_dir / "final_summary.md").write_text(summary_md, encoding="utf-8")

        engineering_status: EngineeringValidationStatus = (
            "passed" if electrical.passed else "failed"
        )
        (tmp_dir / "README.md").write_text(
            render_package_readme(
                selected_candidate_id=selection_result.selected_candidate_id,
                selection_status=selection_result.status,
                engineering_validation_status=engineering_status,
                has_generator=True,
            ),
            encoding="utf-8",
        )

        model_provenance = _model_provenance(optimization_result, summary)
        deterministic_components = {
            "validator_version": electrical.validator_version,
            "selection_policy_version": selection_result.policy_version,
            "optimization_strategy": optimization_result.strategy,
            "optimization_config": optimization_result.config.model_dump(mode="json"),
        }

        manifest = build_manifest(
            directory=tmp_dir,
            relative_paths=SUCCESS_ARTIFACTS,
            run_id=optimization_result.run_id,
            finalization_id=finalization_id,
            selected_candidate_id=selection_result.selected_candidate_id,
            selected_candidate_hash=expected_hash,
            spec_hash=digest,
            execution_id=evaluation.execution_result.execution_id,
            validation_id=electrical.validation_id,
            selection_id=selection_result.selection_id,
            optimization_id=optimization_result.optimization_id,
            engineering_validation_status=engineering_status,
            selection_status=selection_result.status,
            selection_reason=selection_result.selection_reason,
            model_provenance=model_provenance,
            deterministic_components=deterministic_components,
        )
        manifest_path = write_manifest(tmp_dir, manifest)
        # Re-hash including manifest itself for verification of listed artifacts.
        mismatches = verify_manifest(tmp_dir, manifest)
        if mismatches:
            raise FinalizationError("; ".join(mismatches))

        generator_entry = next(
            a for a in manifest.artifacts if a.path == "final_load_generator.py"
        )
        if generator_entry.sha256 != expected_hash:
            raise FinalizationError(
                "manifest generator hash does not match selected_candidate_hash"
            )

        append_history(
            self.runs_dir,
            optimization_result.run_id,
            EVENT_FINAL_ARTIFACT_VERIFIED,
            {"finalization_id": finalization_id, "artifacts": len(manifest.artifacts)},
            revision_number=0,
        )
        append_history(
            self.runs_dir,
            optimization_result.run_id,
            EVENT_FINAL_MANIFEST_CREATED,
            {"finalization_id": finalization_id, "manifest_path": str(manifest_path)},
            revision_number=0,
        )

        _atomic_replace(tmp_dir, final_dir)

        artifacts = [
            FinalArtifact(
                name=Path(a.path).name,
                relative_path=a.path,
                artifact_type=_artifact_type(a.path),
                sha256=a.sha256,
                size_bytes=a.size_bytes,
                source_artifact=(
                    str(source_path)
                    if a.path == "final_load_generator.py"
                    else (
                        str(profile_path) if a.path == "load_profile.csv" else None
                    )
                ),
                authoritative=a.path
                not in {"final_summary.json", "final_summary.md"},
            )
            for a in manifest.artifacts
        ]
        # Include manifest as an artifact entry after replace.
        manifest_final = final_dir / "manifest.json"
        artifacts.append(
            FinalArtifact(
                name="manifest.json",
                relative_path="manifest.json",
                artifact_type="manifest",
                sha256=sha256_file(manifest_final),
                size_bytes=manifest_final.stat().st_size,
                source_artifact=None,
                authoritative=True,
            )
        )

        status = "completed_with_warnings" if used_fallback or warnings else "completed"
        result = FinalizationResult(
            run_id=optimization_result.run_id,
            finalization_id=finalization_id,
            status=status,
            selected_candidate_id=selection_result.selected_candidate_id,
            selected_candidate_hash=expected_hash,
            final_directory=str(final_dir),
            artifacts=artifacts,
            manifest_path=str(manifest_final),
            engineering_validation_status=engineering_status,
            warnings=warnings,
            error_reason=None,
            created_at=created_at,
        )
        append_history(
            self.runs_dir,
            optimization_result.run_id,
            EVENT_FINALIZATION_COMPLETED,
            {
                "finalization_id": finalization_id,
                "status": status,
                "selected_candidate_id": result.selected_candidate_id,
            },
            revision_number=0,
        )
        return result

    def _finalize_diagnostic(
        self,
        *,
        spec: DataCenterSpec,
        optimization_result: OptimizationResult,
        selection_result: SelectionResult,
        summary_result: SummaryResult | None,
        finalization_id: str,
        final_dir: Path,
        tmp_dir: Path,
        created_at: str,
    ) -> FinalizationResult:
        warnings: list[str] = []
        summary, used_fallback = _resolve_summary(
            spec,
            optimization_result,
            selection_result,
            None,
            summary_result,
            warnings,
        )
        if used_fallback:
            warnings.append("deterministic fallback summary used")

        _prepare_tmp(tmp_dir)
        digest = spec_hash(spec)
        _write_json(tmp_dir / "specification.json", spec.model_dump(mode="json"))

        opt_payload = build_optimization_summary_payload(
            optimization_result, selection_result
        )
        _write_json(tmp_dir / "optimization_summary.json", opt_payload)
        (tmp_dir / "optimization_summary.md").write_text(
            render_optimization_summary_md(opt_payload),
            encoding="utf-8",
        )
        _write_text(tmp_dir / "final_summary.json", summary.model_dump_json(indent=2))
        (tmp_dir / "final_summary.md").write_text(
            render_final_summary_md(summary),
            encoding="utf-8",
        )
        (tmp_dir / "README.md").write_text(
            render_package_readme(
                selected_candidate_id=None,
                selection_status=selection_result.status,
                engineering_validation_status="failed",
                has_generator=False,
            ),
            encoding="utf-8",
        )

        manifest = build_manifest(
            directory=tmp_dir,
            relative_paths=DIAGNOSTIC_ARTIFACTS,
            run_id=optimization_result.run_id,
            finalization_id=finalization_id,
            selected_candidate_id=None,
            selected_candidate_hash=None,
            spec_hash=digest,
            execution_id=None,
            validation_id=None,
            selection_id=selection_result.selection_id,
            optimization_id=optimization_result.optimization_id,
            engineering_validation_status="failed",
            selection_status=selection_result.status,
            selection_reason=selection_result.selection_reason,
            model_provenance=_model_provenance(optimization_result, summary),
            deterministic_components={
                "selection_policy_version": selection_result.policy_version,
                "optimization_strategy": optimization_result.strategy,
            },
        )
        write_manifest(tmp_dir, manifest)
        mismatches = verify_manifest(tmp_dir, manifest)
        if mismatches:
            raise FinalizationError("; ".join(mismatches))

        if (tmp_dir / "final_load_generator.py").exists():
            raise FinalizationError(
                "diagnostic package must not include final_load_generator.py"
            )

        _atomic_replace(tmp_dir, final_dir)
        manifest_final = final_dir / "manifest.json"
        artifacts = [
            FinalArtifact(
                name=Path(a.path).name,
                relative_path=a.path,
                artifact_type=_artifact_type(a.path),
                sha256=a.sha256,
                size_bytes=a.size_bytes,
                authoritative=a.path
                not in {"final_summary.json", "final_summary.md"},
            )
            for a in manifest.artifacts
        ]
        artifacts.append(
            FinalArtifact(
                name="manifest.json",
                relative_path="manifest.json",
                artifact_type="manifest",
                sha256=sha256_file(manifest_final),
                size_bytes=manifest_final.stat().st_size,
                authoritative=True,
            )
        )

        result = FinalizationResult(
            run_id=optimization_result.run_id,
            finalization_id=finalization_id,
            status="no_valid_candidate",
            selected_candidate_id=None,
            selected_candidate_hash=None,
            final_directory=str(final_dir),
            artifacts=artifacts,
            manifest_path=str(manifest_final),
            engineering_validation_status="failed",
            warnings=warnings,
            error_reason=None,
            created_at=created_at,
        )
        append_history(
            self.runs_dir,
            optimization_result.run_id,
            EVENT_FINALIZATION_COMPLETED,
            {
                "finalization_id": finalization_id,
                "status": "no_valid_candidate",
            },
            revision_number=0,
        )
        return result


class FinalizationError(Exception):
    """Deterministic finalization precondition or integrity failure."""


def _precondition_selected(
    spec: DataCenterSpec,
    optimization_result: OptimizationResult,
    selection_result: SelectionResult,
    evaluation: CandidateEvaluation | None,
    runs_dir: Path,
) -> str | None:
    if selection_result.selected_candidate_id is None:
        return "selected_candidate_id is required when status=selected"
    if selection_result.selected_candidate_hash is None:
        return "selected_candidate_hash is required when status=selected"
    if evaluation is None:
        return "selected CandidateEvaluation not found in OptimizationResult"
    if evaluation.candidate_id != selection_result.selected_candidate_id:
        return "selected evaluation candidate_id mismatch"
    if evaluation.candidate_hash != selection_result.selected_candidate_hash:
        return "selected evaluation candidate_hash mismatch"
    digest = spec_hash(spec)
    if optimization_result.spec_hash != digest:
        return "OptimizationResult.spec_hash does not match DataCenterSpec"
    if selection_result.spec_hash != digest:
        return "SelectionResult.spec_hash does not match DataCenterSpec"
    execution = evaluation.execution_result
    electrical = evaluation.electrical_validation
    if execution is None:
        return "selected evaluation missing ExecutionResult"
    if electrical is None:
        return "selected evaluation missing ElectricalValidationResult"
    if execution.spec_hash != digest:
        return "ExecutionResult.spec_hash mismatch"
    if electrical.spec_hash != digest:
        return "ElectricalValidationResult.spec_hash mismatch"
    if electrical.execution_id != execution.execution_id:
        return "ElectricalValidationResult.execution_id mismatch"
    if not execution.load_profile_path:
        return "selected ExecutionResult missing load_profile_path"
    if not Path(execution.load_profile_path).is_file():
        return f"load profile not found: {execution.load_profile_path}"
    source = _resolve_source_path(runs_dir, optimization_result, selection_result)
    if source is None or not source.is_file():
        return (
            "selected candidate source not found: "
            f"{selection_result.selected_candidate_id}"
        )
    return None


def _resolve_source_path(
    runs_dir: Path,
    optimization_result: OptimizationResult,
    selection_result: SelectionResult,
) -> Path | None:
    if selection_result.selected_candidate_path:
        path = Path(selection_result.selected_candidate_path)
        if path.is_file():
            return path
    candidate_id = selection_result.selected_candidate_id
    if not candidate_id:
        return None
    resolved = resolve_candidate_path(
        runs_dir,
        optimization_result.run_id,
        candidate_id,
        baseline_generation_id=optimization_result.baseline_generation_id,
    )
    return None if resolved is None else Path(resolved)


def _resolve_summary(
    spec: DataCenterSpec,
    optimization_result: OptimizationResult,
    selection_result: SelectionResult,
    evaluation: CandidateEvaluation | None,
    summary_result: SummaryResult | None,
    warnings: list[str],
) -> tuple[SummaryResult, bool]:
    if summary_result is None or summary_result.status == "summary_failed":
        reason = (
            "SummaryResult missing"
            if summary_result is None
            else (summary_result.error_reason or "summary_failed")
        )
        warnings.append(f"using deterministic fallback summary ({reason})")
        return (
            build_fallback_summary(
                spec,
                optimization_result,
                selection_result,
                evaluation,
                reason=reason,
            ),
            True,
        )
    return summary_result, False


def _model_provenance(
    optimization_result: OptimizationResult,
    summary: SummaryResult,
) -> dict:
    provenance = dict(optimization_result.model_metadata)
    provenance["summarizer"] = {
        "provider": summary.model_provider,
        "model": summary.model_name,
        "narrative_generated_by": summary.narrative_generated_by,
    }
    return provenance


def _prepare_tmp(tmp_dir: Path) -> None:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)


def _cleanup_tmp(tmp_dir: Path) -> None:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _atomic_replace(tmp_dir: Path, final_dir: Path) -> None:
    parent = final_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    backup = parent / f"final_backup_{uuid4().hex[:8]}"
    if final_dir.exists():
        final_dir.rename(backup)
    try:
        tmp_dir.rename(final_dir)
    except Exception:
        if backup.exists() and not final_dir.exists():
            backup.rename(final_dir)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _write_primary_profile(source: Path, dest: Path) -> None:
    import pandas as pd

    frame = pd.read_csv(source)
    # Accept legacy facility_power_mw as total_power_mw.
    if "total_power_mw" not in frame.columns and "facility_power_mw" in frame.columns:
        frame = frame.rename(columns={"facility_power_mw": "total_power_mw"})
    missing = [c for c in PRIMARY_PROFILE_COLUMNS if c not in frame.columns]
    if missing:
        raise FinalizationError(
            "selected load profile missing primary columns: " + ", ".join(missing)
        )
    frame.loc[:, list(PRIMARY_PROFILE_COLUMNS)].to_csv(dest, index=False)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _history_copied(
    runs_dir: Path,
    run_id: str,
    finalization_id: str,
    name: str,
    source: str,
) -> None:
    append_history(
        runs_dir,
        run_id,
        EVENT_FINAL_ARTIFACT_COPIED,
        {
            "finalization_id": finalization_id,
            "artifact": name,
            "source": source,
        },
        revision_number=0,
    )


def _artifact_type(relative_path: str) -> str:
    mapping = {
        "final_load_generator.py": "generator",
        "load_profile.csv": "load_profile",
        "specification.json": "specification",
        "metrics.json": "metrics",
        "validation_report.json": "validation",
        "validation_report.md": "validation",
        "optimization_summary.json": "optimization",
        "optimization_summary.md": "optimization",
        "final_summary.json": "summary",
        "final_summary.md": "summary",
        "README.md": "readme",
        "manifest.json": "manifest",
    }
    return mapping.get(relative_path, "other")
