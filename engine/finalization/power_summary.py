"""Power-summary helpers for final reports."""

from __future__ import annotations

from engine.validation.models import ElectricalMetrics


def render_power_summary_md(
    *,
    site_capacity_mw: float | None,
    metrics: ElectricalMetrics,
    electrical_passed: bool,
    selected_candidate_id: str | None,
) -> str:
    peak_total = metrics.peak_total_power_mw or metrics.peak_facility_power_mw
    avg_total = metrics.average_total_power_mw or metrics.average_facility_power_mw
    lines = [
        "# DATA CENTER POWER SUMMARY",
        "",
        f"Site Capacity: {_fmt(site_capacity_mw)} MW",
        f"Peak Total Facility Power: {_fmt(peak_total)} MW",
        f"Peak IT Power: {_fmt(metrics.peak_it_power_mw)} MW",
        f"Peak Cooling Power: {_fmt(metrics.peak_cooling_power_mw)} MW",
        f"Peak Auxiliary Power: {_fmt(metrics.peak_auxiliary_power_mw)} MW",
        f"Peak Capacity Utilization: {_fmt(metrics.peak_capacity_utilization_percent)}%",
        f"Capacity Headroom: {_fmt(metrics.capacity_headroom_mw)} MW",
        f"Total Energy: {_fmt(metrics.total_energy_mwh)} MWh",
        f"Electrical Validation: {'PASS' if electrical_passed else 'FAIL'}",
        f"Selected Candidate: {selected_candidate_id}",
        "",
        "| Component | Peak MW | Average MW | Energy MWh |",
        "|-----------|---------|------------|------------|",
        (
            f"| IT | {_fmt(metrics.peak_it_power_mw)} | "
            f"{_fmt(metrics.average_it_power_mw)} | {_fmt(metrics.it_energy_mwh)} |"
        ),
        (
            f"| Cooling | {_fmt(metrics.peak_cooling_power_mw)} | "
            f"{_fmt(metrics.average_cooling_power_mw)} | {_fmt(metrics.cooling_energy_mwh)} |"
        ),
        (
            f"| Auxiliary | {_fmt(metrics.peak_auxiliary_power_mw)} | "
            f"{_fmt(metrics.average_auxiliary_power_mw)} | {_fmt(metrics.auxiliary_energy_mwh)} |"
        ),
        (
            f"| Total Facility | {_fmt(peak_total)} | "
            f"{_fmt(avg_total)} | {_fmt(metrics.total_energy_mwh)} |"
        ),
        "",
    ]
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6g}"
