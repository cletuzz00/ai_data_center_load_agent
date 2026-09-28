"""Deterministic ObjectiveEvaluator. No LLM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engine.objectives.models import ObjectiveEvaluationResult, ObjectiveSpec
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.validation.checks._helpers import as_float64, total_power_mw_series
from engine.validation.models import ElectricalValidationResult


class ObjectiveEvaluator:
    """Compare observed electrical profile against ObjectiveSpec targets."""

    def evaluate(
        self,
        *,
        run_id: str,
        candidate_id: str,
        spec: DataCenterSpec,
        objective: ObjectiveSpec | None,
        electrical: ElectricalValidationResult | None,
        load_profile_path: str | Path | None = None,
        frame: pd.DataFrame | None = None,
    ) -> ObjectiveEvaluationResult:
        created_at = utc_now()
        if objective is None or not objective.has_targets():
            return ObjectiveEvaluationResult(
                run_id=run_id,
                candidate_id=candidate_id,
                status="not_applicable",
                created_at=created_at,
                notes=["No objective targets supplied"],
            )

        try:
            profile = frame
            if profile is None and load_profile_path is not None:
                profile = pd.read_csv(load_profile_path)
            if profile is None and electrical is not None:
                # Fall back to electrical metrics when CSV unavailable.
                return self._from_electrical_metrics(
                    run_id=run_id,
                    candidate_id=candidate_id,
                    spec=spec,
                    objective=objective,
                    electrical=electrical,
                    created_at=created_at,
                )
            if profile is None:
                raise ValueError("load profile required for objective evaluation")

            total = total_power_mw_series(profile)
            finite = total[np.isfinite(total)]
            observed_peak = float(np.max(finite)) if finite.size else None
            observed_avg = float(np.mean(finite)) if finite.size else None
            time_s = as_float64(profile["time_seconds"])
            peak_ramp = _peak_ramp_mw_per_min(total, time_s)

            capacity = spec.site_capacity_mw
            utilization = None
            if observed_peak is not None and capacity and capacity > 0:
                utilization = 100.0 * observed_peak / float(capacity)

            target = objective.target_total_power_mw
            error_mw = None
            error_pct = None
            if target is not None and observed_peak is not None:
                error_mw = abs(observed_peak - float(target))
                if abs(float(target)) > 1e-12:
                    error_pct = error_mw / abs(float(target)) * 100.0
                else:
                    error_pct = None

            metrics: dict[str, float] = {}
            if observed_peak is not None:
                metrics["observed_peak_total_power_mw"] = observed_peak
            if observed_avg is not None:
                metrics["observed_average_power_mw"] = observed_avg
            if error_mw is not None:
                metrics["target_error_mw"] = error_mw
            if error_pct is not None:
                metrics["target_error_percent"] = error_pct
            if utilization is not None:
                metrics["capacity_utilization_percent"] = utilization
            if peak_ramp is not None:
                metrics["peak_ramp_mw_per_min"] = peak_ramp

            score = _objective_score(
                objective=objective,
                error_pct=error_pct,
                utilization=utilization,
                peak_ramp=peak_ramp,
            )

            return ObjectiveEvaluationResult(
                run_id=run_id,
                candidate_id=candidate_id,
                status="evaluated",
                target_total_power_mw=objective.target_total_power_mw,
                observed_peak_total_power_mw=observed_peak,
                target_error_mw=error_mw,
                target_error_percent=error_pct,
                target_average_power_mw=objective.target_average_power_mw,
                observed_average_power_mw=observed_avg,
                capacity_utilization_percent=utilization,
                peak_ramp_mw_per_min=peak_ramp,
                objective_metrics=metrics,
                objective_score=score,
                created_at=created_at,
            )
        except Exception as exc:  # noqa: BLE001 — surface as evaluation_error
            return ObjectiveEvaluationResult(
                run_id=run_id,
                candidate_id=candidate_id,
                status="evaluation_error",
                error_reason=str(exc),
                created_at=created_at,
            )

    def _from_electrical_metrics(
        self,
        *,
        run_id: str,
        candidate_id: str,
        spec: DataCenterSpec,
        objective: ObjectiveSpec,
        electrical: ElectricalValidationResult,
        created_at: str,
    ) -> ObjectiveEvaluationResult:
        metrics = electrical.metrics
        observed_peak = metrics.peak_total_power_mw or metrics.peak_facility_power_mw
        observed_avg = metrics.average_total_power_mw or metrics.average_facility_power_mw
        utilization = metrics.peak_capacity_utilization_percent
        peak_ramp = metrics.peak_ramp_mw_per_min
        target = objective.target_total_power_mw
        error_mw = None
        error_pct = None
        if target is not None and observed_peak is not None:
            error_mw = abs(observed_peak - float(target))
            if abs(float(target)) > 1e-12:
                error_pct = error_mw / abs(float(target)) * 100.0
        obj_metrics: dict[str, float] = {}
        if observed_peak is not None:
            obj_metrics["observed_peak_total_power_mw"] = observed_peak
        if error_mw is not None:
            obj_metrics["target_error_mw"] = error_mw
        if error_pct is not None:
            obj_metrics["target_error_percent"] = error_pct
        return ObjectiveEvaluationResult(
            run_id=run_id,
            candidate_id=candidate_id,
            status="evaluated",
            target_total_power_mw=target,
            observed_peak_total_power_mw=observed_peak,
            target_error_mw=error_mw,
            target_error_percent=error_pct,
            target_average_power_mw=objective.target_average_power_mw,
            observed_average_power_mw=observed_avg,
            capacity_utilization_percent=utilization,
            peak_ramp_mw_per_min=peak_ramp,
            objective_metrics=obj_metrics,
            objective_score=_objective_score(
                objective=objective,
                error_pct=error_pct,
                utilization=utilization,
                peak_ramp=peak_ramp,
            ),
            created_at=created_at,
            notes=["Evaluated from ElectricalValidationResult metrics"],
        )


def _peak_ramp_mw_per_min(total: np.ndarray, time_s: np.ndarray) -> float | None:
    if total.size < 2:
        return None
    deltas_p = np.diff(total)
    deltas_t = np.diff(time_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = np.abs(deltas_p / (deltas_t / 60.0))
    finite = ramp[np.isfinite(ramp)]
    if finite.size == 0:
        return None
    return float(np.max(finite))


def _objective_score(
    *,
    objective: ObjectiveSpec,
    error_pct: float | None,
    utilization: float | None,
    peak_ramp: float | None,
) -> float | None:
    """Simple documented score in [0, 100]. Lower relative error is better.

    score = max(0, 100 - target_error_percent) when match_target_power and target set.
    """
    if objective.match_target_power and objective.target_total_power_mw is not None:
        if error_pct is None:
            return None
        return float(max(0.0, 100.0 - error_pct))
    if objective.target_capacity_utilization_percent is not None and utilization is not None:
        err = abs(utilization - float(objective.target_capacity_utilization_percent))
        return float(max(0.0, 100.0 - err))
    if objective.minimize_ramp and peak_ramp is not None:
        # Soft: lower ramp → higher score, capped.
        return float(max(0.0, 100.0 - peak_ramp))
    return None
