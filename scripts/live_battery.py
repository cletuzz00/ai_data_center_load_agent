#!/usr/bin/env python3
"""Short live battery for the meaningful-profiles plan.

Run this on the machine that can reach the model server (or with
QWEN_BASE_URL / OPENAI_BASE_URL pointed at it). Uses config/models.yaml
by default — not a Mac-local Ollama with no models pulled.

Injects ready DataCenterSpec values (requirements extraction is not under
test here) and runs Programmer → Designer → optimization with a reduced
budget (min_valid_candidates=2, max_iterations=4).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.requirements.schema import (
    DataCenterSpec,
    JobClass,
    RequirementsAgentResult,
    RequirementsState,
    WorkloadModel,
)
from agents.requirements.storage import utc_now
from engine.optimization.models import OptimizationConfig
from pipeline.end_to_end import EndToEndRunner


def _ready(spec: DataCenterSpec, label: str) -> RequirementsAgentResult:
    now = utc_now()
    state = RequirementsState(
        run_id=f"battery_{label}",
        latest_user_message=label,
        spec=spec,
        ready_for_programming=True,
        created_at=now,
        updated_at=now,
        field_sources={name: "user_confirmed" for name in spec.model_dump(exclude_none=True)},
    )
    return RequirementsAgentResult(
        status="ready_for_programming",
        state=state,
        questions=[],
        spec=spec,
    )


CASES: list[tuple[str, DataCenterSpec]] = [
    (
        "frontier_like",
        DataCenterSpec(
            site_capacity_mw=29.0,
            number_of_nodes=9408,
            gpus_per_node=4,
            gpu_idle_w=100.0,
            gpu_max_w=250.0,
            cpu_power_w=150.0,
            memory_power_w=50.0,
            other_node_power_w=20.0,
            psu_efficiency=0.96,
            pue=1.05,
            power_factor=0.95,
            cooling_fraction_of_overhead=0.85,
            workload_type="training",
            duration_hours=0.25,
            timestep_seconds=60,
            random_seed=1,
        ),
    ),
    (
        "training_100mw",
        DataCenterSpec(
            site_capacity_mw=100.0,
            number_of_nodes=10_000,
            gpus_per_node=8,
            gpu_idle_w=100.0,
            gpu_max_w=700.0,
            cpu_power_w=350.0,
            memory_power_w=100.0,
            other_node_power_w=50.0,
            psu_efficiency=0.94,
            pue=1.3,
            power_factor=0.95,
            cooling_fraction_of_overhead=0.85,
            workload_type="training",
            duration_hours=0.25,
            timestep_seconds=60,
            random_seed=2,
        ),
    ),
    (
        "complex_scheduling",
        DataCenterSpec(
            site_capacity_mw=80.0,
            number_of_nodes=8000,
            gpus_per_node=8,
            gpu_idle_w=100.0,
            gpu_max_w=700.0,
            cpu_power_w=300.0,
            memory_power_w=80.0,
            other_node_power_w=40.0,
            psu_efficiency=0.95,
            pue=1.25,
            power_factor=0.95,
            cooling_fraction_of_overhead=0.8,
            workload_type="mixed",
            workload_model=WorkloadModel(
                job_classes=[
                    JobClass(
                        name="train",
                        gpu_share=0.7,
                        utilization_while_running=0.9,
                        mean_duration_seconds=7200,
                        arrival_pattern="steady",
                    ),
                    JobClass(
                        name="infer",
                        gpu_share=0.3,
                        utilization_while_running=0.5,
                        mean_duration_seconds=300,
                        arrival_pattern="poisson",
                        arrival_rate_per_hour=20.0,
                    ),
                ],
                idle_floor_utilization=0.1,
            ),
            duration_hours=0.25,
            timestep_seconds=60,
            random_seed=3,
        ),
    ),
    (
        "small_inference",
        DataCenterSpec(
            site_capacity_mw=5.0,
            number_of_nodes=200,
            gpus_per_node=8,
            gpu_idle_w=50.0,
            gpu_max_w=300.0,
            cpu_power_w=200.0,
            memory_power_w=50.0,
            other_node_power_w=20.0,
            psu_efficiency=0.95,
            pue=1.2,
            power_factor=0.95,
            cooling_fraction_of_overhead=0.8,
            workload_type="inference",
            duration_hours=0.25,
            timestep_seconds=60,
            random_seed=4,
        ),
    ),
]


def main() -> int:
    runs_dir = ROOT / "runs" / "live_battery"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cfg = OptimizationConfig(
        max_iterations=4,
        strategy="iterative",
        judge_policy="always",
        min_valid_candidates=2,
        generate_variants=True,
        stop_when_no_change_needed=True,
        stop_on_repeated_candidate=False,
        max_consecutive_duplicates=3,
        max_consecutive_failures=6,
        evaluate_baseline=True,
        preserve_all_candidates=True,
    )
    summary: list[dict] = []
    for label, spec in CASES:
        print(f"\n=== {label} ===", flush=True)
        runner = EndToEndRunner(
            runs_dir=str(runs_dir),
            run_id=f"battery_{label}",
        )
        try:
            result = runner.continue_from_ready(
                _ready(spec, label),
                optimization_config=cfg,
                max_iterations=cfg.max_iterations,
            )
        except Exception as exc:  # noqa: BLE001 — battery must report all four
            row = {
                "label": label,
                "status": "error",
                "run_id": f"battery_{label}",
                "stop_reason": None,
                "distinct_candidates": 0,
                "valid_candidates": 0,
                "valid_ids": [],
                "selected": None,
                "error_reason": f"{type(exc).__name__}: {exc}",
            }
            summary.append(row)
            print(json.dumps(row, indent=2), flush=True)
            continue
        opt = result.optimization_result
        distinct = [] if opt is None else list(opt.generated_candidate_ids)
        valid = [] if opt is None else list(opt.valid_candidate_ids)
        row = {
            "label": label,
            "status": result.status,
            "run_id": result.run_id,
            "stop_reason": None if opt is None else opt.stop_reason,
            "distinct_candidates": len(set(distinct)),
            "valid_candidates": len(valid),
            "valid_ids": valid,
            "selected": (
                None
                if result.selection_result is None
                else result.selection_result.selected_candidate_id
            ),
            "error_reason": result.error_reason,
        }
        summary.append(row)
        print(json.dumps(row, indent=2), flush=True)

    out = runs_dir / "battery_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
