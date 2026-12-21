"""Deterministic FeasibilityChecker. Fast sanity bounds before Programmer/optimization."""

from __future__ import annotations

from engine.feasibility.models import FeasibilityIssue, FeasibilityResult
from engine.objectives.models import ObjectiveSpec
from agents.requirements.facility_defaults import default_cooling_fraction_of_overhead
from agents.requirements.schema import DataCenterSpec

WATTS_PER_MW = 1_000_000.0


class FeasibilityChecker:
    """Bound IT/total power from idle/max GPU assumptions. No simulation."""

    def check(
        self,
        spec: DataCenterSpec,
        objective: ObjectiveSpec | None = None,
    ) -> FeasibilityResult:
        required = (
            "number_of_nodes",
            "gpus_per_node",
            "gpu_idle_w",
            "gpu_max_w",
            "psu_efficiency",
            "pue",
            "site_capacity_mw",
        )
        missing = [name for name in required if getattr(spec, name) is None]
        if missing:
            return FeasibilityResult(
                feasible=False,
                status="insufficient_information",
                site_capacity_mw=spec.site_capacity_mw,
                target_total_power_mw=(
                    None if objective is None else objective.target_total_power_mw
                ),
                issues=[
                    FeasibilityIssue(
                        code="INSUFFICIENT_FEASIBILITY_DATA",
                        message="missing fields: " + ", ".join(sorted(missing)),
                        blocking=True,
                    )
                ],
            )

        if spec.cooling_fraction_of_overhead is not None and not (
            0.0 <= float(spec.cooling_fraction_of_overhead) <= 1.0
        ):
            return FeasibilityResult(
                feasible=False,
                status="infeasible",
                issues=[
                    FeasibilityIssue(
                        code="INVALID_OVERHEAD_CONFIGURATION",
                        message="cooling_fraction_of_overhead must be in [0, 1]",
                        observed_value=float(spec.cooling_fraction_of_overhead),
                        blocking=True,
                    )
                ],
            )

        try:
            min_it, max_it, min_total, max_total = _power_envelope(spec)
        except Exception as exc:  # noqa: BLE001
            return FeasibilityResult(
                feasible=False,
                status="error",
                issues=[
                    FeasibilityIssue(
                        code="INSUFFICIENT_FEASIBILITY_DATA",
                        message=str(exc),
                        blocking=True,
                    )
                ],
            )

        capacity = float(spec.site_capacity_mw)  # type: ignore[arg-type]
        target = None if objective is None else objective.target_total_power_mw
        issues: list[FeasibilityIssue] = []
        warnings: list[str] = []

        if min_total > capacity:
            issues.append(
                FeasibilityIssue(
                    code="MINIMUM_POWER_EXCEEDS_SITE_CAPACITY",
                    message=(
                        "minimum modeled total facility power exceeds site capacity"
                    ),
                    observed_value=min_total,
                    limit_value=capacity,
                    blocking=True,
                )
            )

        if target is not None:
            if float(target) > capacity:
                issues.append(
                    FeasibilityIssue(
                        code="TARGET_EXCEEDS_SITE_CAPACITY",
                        message="objective target_total_power_mw exceeds site capacity",
                        observed_value=float(target),
                        limit_value=capacity,
                        blocking=True,
                    )
                )
            if float(target) < min_total:
                issues.append(
                    FeasibilityIssue(
                        code="TARGET_BELOW_MINIMUM_POWER",
                        message="objective target is below modeled idle facility power",
                        observed_value=float(target),
                        limit_value=min_total,
                        blocking=True,
                    )
                )
            if float(target) > max_total:
                issues.append(
                    FeasibilityIssue(
                        code="TARGET_ABOVE_MODEL_MAXIMUM",
                        message="objective target exceeds modeled maximum facility power",
                        observed_value=float(target),
                        limit_value=max_total,
                        blocking=True,
                    )
                )

        if spec.cooling_fraction_of_overhead is None:
            warnings.append(
                "cooling_fraction_of_overhead unset; "
                f"documented default {default_cooling_fraction_of_overhead()} may apply later"
            )

        blocking = [i for i in issues if i.blocking]
        feasible = len(blocking) == 0
        return FeasibilityResult(
            feasible=feasible,
            status="feasible" if feasible else "infeasible",
            minimum_it_power_mw=min_it,
            maximum_it_power_mw=max_it,
            minimum_total_power_mw=min_total,
            maximum_total_power_mw=max_total,
            site_capacity_mw=capacity,
            target_total_power_mw=None if target is None else float(target),
            issues=issues,
            warnings=warnings,
        )


def power_envelope(spec: DataCenterSpec) -> tuple[float, float, float, float]:
    """Return (min_it_mw, max_it_mw, min_total_mw, max_total_mw) from the fleet.

    Bound from idle/max GPU watts, node counts, PSU efficiency and PUE. Used by
    FeasibilityChecker and by ElectricalValidator fleet-envelope checks.
    """
    n_nodes = int(spec.number_of_nodes)  # type: ignore[arg-type]
    n_gpus = int(spec.gpus_per_node)  # type: ignore[arg-type]
    idle = float(spec.gpu_idle_w)  # type: ignore[arg-type]
    pmax = float(spec.gpu_max_w)  # type: ignore[arg-type]
    cpu = float(spec.cpu_power_w or 0.0)
    mem = float(spec.memory_power_w or 0.0)
    other = float(spec.other_node_power_w or 0.0)
    efficiency = float(spec.psu_efficiency)  # type: ignore[arg-type]
    pue = float(spec.pue)  # type: ignore[arg-type]
    if efficiency <= 0:
        raise ValueError("psu_efficiency must be > 0")

    min_internal = n_gpus * idle + cpu + mem + other
    max_internal = n_gpus * pmax + cpu + mem + other
    min_input = min_internal / efficiency
    max_input = max_internal / efficiency
    min_it = n_nodes * min_input / WATTS_PER_MW
    max_it = n_nodes * max_input / WATTS_PER_MW
    return min_it, max_it, min_it * pue, max_it * pue


# Backward-compatible private alias.
_power_envelope = power_envelope
