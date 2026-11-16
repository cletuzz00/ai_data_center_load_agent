"""Deterministic expected statistics from WorkloadModel."""

from __future__ import annotations

from agents.requirements.schema import DailyCycle, JobClass, WorkloadModel
from engine.workload.expected import (
    expected_job_change_rate_per_hour,
    expected_load_factor_range,
    expected_mean_utilization,
)


def test_steady_jobs_dominate_mean_util() -> None:
    model = WorkloadModel(
        job_classes=[
            JobClass(
                name="train",
                gpu_share=0.8,
                utilization_while_running=0.9,
                mean_duration_seconds=7200,
                arrival_pattern="steady",
            )
        ],
        idle_floor_utilization=0.05,
    )
    mean = expected_mean_utilization(model)
    assert 0.7 <= mean <= 0.95


def test_load_factor_band_and_arrival_rate() -> None:
    model = WorkloadModel(
        job_classes=[
            JobClass(
                name="infer",
                gpu_share=0.3,
                utilization_while_running=0.5,
                mean_duration_seconds=300,
                arrival_pattern="poisson",
                arrival_rate_per_hour=12.0,
            )
        ],
        idle_floor_utilization=0.1,
        daily_cycle=DailyCycle(peak_hour_local=14, peak_multiplier=1.2),
    )
    low, high = expected_load_factor_range(model)
    assert 0.0 < low <= high < 1.0
    assert expected_job_change_rate_per_hour(model) == 12.0
