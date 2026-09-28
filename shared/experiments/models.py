"""Lightweight experiment tracking. No LLM."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agents.requirements.storage import utc_now

JudgePolicyName = Literal["always", "valid_candidates_only", "disabled"]


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    name: str
    run_count: int = 1
    model_configuration: dict[str, Any] = Field(default_factory=dict)
    optimization_strategy: str = "iterative"
    max_iterations: int = 3
    judge_policy: JudgePolicyName = "valid_candidates_only"
    random_seeds: list[int] = Field(default_factory=list)
    notes: str = ""


RESULT_COLUMNS = (
    "run_id",
    "model",
    "seed",
    "judge_policy",
    "optimization_strategy",
    "iterations",
    "valid_candidate_found",
    "selected_candidate_id",
    "electrical_validation_passed",
    "objective_target_mw",
    "observed_peak_total_power_mw",
    "objective_error_percent",
    "total_llm_calls",
    "runtime_seconds",
)


class ExperimentTracker:
    def __init__(self, root: Path | str = "experiments") -> None:
        self.root = Path(root)

    def experiment_dir(self, experiment_id: str) -> Path:
        return self.root / experiment_id

    def write_config(self, config: ExperimentConfig) -> Path:
        path = self.experiment_dir(config.experiment_id)
        path.mkdir(parents=True, exist_ok=True)
        (path / "runs").mkdir(exist_ok=True)
        out = path / "experiment_config.json"
        out.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        results = path / "experiment_results.csv"
        if not results.is_file():
            with results.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(RESULT_COLUMNS))
                writer.writeheader()
        return out

    def append_result(self, experiment_id: str, row: dict[str, Any]) -> Path:
        path = self.experiment_dir(experiment_id) / "experiment_results.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.is_file()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(RESULT_COLUMNS))
            if write_header:
                writer.writeheader()
            payload = {key: row.get(key) for key in RESULT_COLUMNS}
            writer.writerow(payload)
        meta = self.experiment_dir(experiment_id) / "runs" / f"{row.get('run_id', 'run')}.json"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(
            json.dumps({**row, "recorded_at": utc_now()}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return path
