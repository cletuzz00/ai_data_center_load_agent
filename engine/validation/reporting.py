"""Deterministic Markdown validation report. No LLM."""

from __future__ import annotations

from engine.validation.models import ElectricalValidationResult


def render_validation_report(result: ElectricalValidationResult) -> str:
    m = result.metrics
    lines = [
        "# Electrical Validation Report",
        "",
        f"Status: {result.status.upper()}",
        f"Score: {result.score:.0f}/100",
        f"Passed: {result.passed}",
        "",
        "## Summary",
        "",
        f"Site capacity: {_fmt(m.site_capacity_mw)} MW",
        f"Peak facility load: {_fmt(m.peak_facility_power_mw)} MW",
        f"Capacity utilization: {_fmt(m.peak_capacity_utilization_percent)}%",
        f"Capacity headroom: {_fmt(m.capacity_headroom_mw)} MW",
        "",
        "## Blocking violations",
        "",
    ]
    if not result.blocking_violations:
        lines.append("(none)")
    else:
        for v in result.blocking_violations:
            lines.append(f"- `{v.code}`: {v.message}")
            if v.observed_value is not None or v.expected_value is not None:
                lines.append(
                    f"  observed={v.observed_value} expected={v.expected_value}"
                    + (f" at t={v.timestamp}s" if v.timestamp is not None else "")
                )
    lines.extend(["", "## Warnings", ""])
    if not result.warnings:
        lines.append("(none)")
    else:
        for v in result.warnings:
            lines.append(f"- `{v.code}`: {v.message}")

    lines.extend(
        [
            "",
            "## Metrics",
            "",
            f"Average facility load: {_fmt(m.average_facility_power_mw)} MW",
            f"Peak IT load: {_fmt(m.peak_it_power_mw)} MW",
            f"Average observed PUE: {_fmt(m.average_pue_observed)}",
            f"Peak reactive power: {_fmt(m.peak_reactive_power_mvar)} MVAR",
            f"Peak ramp: {_fmt(m.peak_ramp_mw_per_min)} MW/min",
            f"95th percentile absolute ramp: {_fmt(m.p95_abs_ramp_mw_per_min)} MW/min",
            f"Total energy: {_fmt(m.total_energy_mwh)} MWh",
            f"Samples: {m.number_of_samples}",
            f"Observed timestep: {_fmt(m.timestep_seconds_observed)} s",
            "",
            "## Provenance",
            "",
            f"run_id: {result.run_id}",
            f"validation_id: {result.validation_id}",
            f"execution_id: {result.execution_id}",
            f"spec_hash: {result.spec_hash}",
            f"baseline_generation_id: {result.baseline_generation_id}",
            f"design_id: {result.design_id}",
            f"baseline_hash: {result.baseline_hash}",
            f"validator_version: {result.validator_version}",
            f"config_hash: {result.config_hash}",
            f"created_at: {result.created_at}",
            "",
        ]
    )
    if result.validation_error_reason:
        lines.extend(
            [
                "## Validation error",
                "",
                result.validation_error_reason,
                "",
            ]
        )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6g}"
