"""Expected statistics from a structured WorkloadModel."""

from __future__ import annotations

from agents.requirements.schema import WorkloadModel

_EPS = 1e-12


def expected_mean_utilization(model: WorkloadModel) -> float:
    """Approximate long-run mean GPU utilization from job classes + idle floor.

    For each class: contribution ≈ gpu_share * util_while_running * duty_cycle.
    Duty cycle for poisson/batch/periodic uses arrival_rate * mean_duration when
    available, capped at 1. Steady/burst without a rate default to 0.5.
    """
    if not model.job_classes:
        return float(model.idle_floor_utilization)
    busy = 0.0
    for job in model.job_classes:
        duty = _duty_cycle(job.arrival_pattern, job.arrival_rate_per_hour, job.mean_duration_seconds)
        busy += float(job.gpu_share) * float(job.utilization_while_running) * duty
    # Idle floor fills remaining capacity (not additive above 1).
    remaining = max(0.0, 1.0 - busy)
    mean = busy + remaining * float(model.idle_floor_utilization)
    return float(min(1.0, max(0.0, mean)))


def expected_load_factor_range(model: WorkloadModel) -> tuple[float, float]:
    """Heuristic load-factor band from mean util and idle floor."""
    mean = expected_mean_utilization(model)
    idle = float(model.idle_floor_utilization)
    low = max(0.05, min(mean, idle + 0.05))
    high = min(0.99, max(mean + 0.15, 0.4))
    if low > high:
        low, high = high, low
    return float(low), float(high)


def expected_job_change_rate_per_hour(model: WorkloadModel) -> float | None:
    """Sum of arrival rates when provided; None if unknown."""
    rates = [
        float(job.arrival_rate_per_hour)
        for job in model.job_classes
        if job.arrival_rate_per_hour is not None
    ]
    if not rates:
        return None
    return float(sum(rates))


def _duty_cycle(
    pattern: str,
    arrival_rate_per_hour: float | None,
    mean_duration_seconds: float,
) -> float:
    if arrival_rate_per_hour is not None and arrival_rate_per_hour > 0:
        duration_h = max(mean_duration_seconds, 0.0) / 3600.0
        return float(min(1.0, arrival_rate_per_hour * duration_h))
    if pattern == "steady":
        return 1.0
    if pattern == "burst":
        return 0.35
    if pattern == "batch":
        return 0.4
    if pattern == "periodic":
        return 0.5
    return 0.5
