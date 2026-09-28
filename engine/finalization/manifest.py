"""Build and write the final package manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from engine.finalization.integrity import build_manifest_artifacts
from engine.finalization.models import Manifest
from agents.requirements.storage import utc_now


def build_manifest(
    *,
    directory: Path,
    relative_paths: list[str],
    run_id: str,
    finalization_id: str,
    selected_candidate_id: str | None,
    selected_candidate_hash: str | None,
    spec_hash: str,
    execution_id: str | None,
    validation_id: str | None,
    selection_id: str,
    optimization_id: str,
    engineering_validation_status: str,
    selection_status: str,
    selection_reason: str = "",
    model_provenance: dict[str, Any] | None = None,
    deterministic_components: dict[str, Any] | None = None,
) -> Manifest:
    artifacts = build_manifest_artifacts(directory, relative_paths)
    return Manifest(
        run_id=run_id,
        finalization_id=finalization_id,
        selected_candidate_id=selected_candidate_id,
        selected_candidate_hash=selected_candidate_hash,
        spec_hash=spec_hash,
        execution_id=execution_id,
        validation_id=validation_id,
        selection_id=selection_id,
        optimization_id=optimization_id,
        engineering_validation_status=engineering_validation_status,  # type: ignore[arg-type]
        selection_status=selection_status,
        selection_reason=selection_reason,
        model_provenance=model_provenance or {},
        deterministic_components=deterministic_components or {},
        artifacts=artifacts,
        created_at=utc_now(),
    )


def write_manifest(directory: Path, manifest: Manifest) -> Path:
    path = directory / "manifest.json"
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_manifest(path: Path | str) -> Manifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Manifest.model_validate(data)
