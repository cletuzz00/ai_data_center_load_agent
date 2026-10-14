"""Load measured CSVs into a canonical profile DataFrame."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from engine.measured.models import MeasuredDatasetManifest
from shared.paths import repo_root

CANONICAL_POWER_COLUMNS = (
    "total_power_mw",
    "it_power_mw",
    "cooling_power_mw",
    "auxiliary_power_mw",
)

FRONTIER_DEFAULT_MAP = {
    "Date/Time": "timestamp",
    "Frontier Total Power": "total_power_mw",
    "Frontier Compute Power": "it_power_mw",
    "Frontier Facility accessory Power": "auxiliary_power_mw",
    "Overall_WasteHeat": "cooling_power_mw",
    "Power Usage Effectiveness?": "pue_observed",
}


def load_manifest(path: Path | str) -> MeasuredDatasetManifest:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid measured manifest: {path}")
    return MeasuredDatasetManifest.model_validate(raw)


def resolve_dataset_path(path: Path | str, *, base: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate.resolve()
    root = base or repo_root()
    rooted = (root / candidate).resolve()
    if rooted.is_file():
        return rooted
    raise FileNotFoundError(f"measured dataset not found: {path}")


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_measured_profile(
    csv_path: Path | str,
    *,
    manifest: MeasuredDatasetManifest | None = None,
    format: str | None = None,
    verify_hash: bool = False,
) -> pd.DataFrame:
    """Return canonical frame with time_seconds and power columns.

    Does not require coolant columns. Ignores dirty string temperature fields.
    """
    path = resolve_dataset_path(csv_path)
    fmt = format or (manifest.format if manifest is not None else None)
    if fmt is None:
        fmt = _infer_format(path)

    if verify_hash and manifest is not None and manifest.source_sha256:
        digest = sha256_file(path)
        if digest != manifest.source_sha256:
            raise ValueError(
                f"dataset sha256 mismatch: expected {manifest.source_sha256}, got {digest}"
            )

    if fmt == "frontier_v1":
        column_map = (
            dict(manifest.column_map)
            if manifest is not None and manifest.column_map
            else dict(FRONTIER_DEFAULT_MAP)
        )
        return _load_frontier(path, column_map=column_map)
    if fmt == "canonical_v1":
        return _load_canonical(path)
    raise ValueError(f"unsupported measured dataset format: {fmt}")


def _infer_format(path: Path) -> str:
    header = pd.read_csv(path, nrows=0)
    columns = set(header.columns)
    if "Frontier Total Power" in columns and "Date/Time" in columns:
        return "frontier_v1"
    if "time_seconds" in columns and "total_power_mw" in columns:
        return "canonical_v1"
    raise ValueError(f"cannot infer measured dataset format for {path}")


def _load_frontier(path: Path, *, column_map: dict[str, str]) -> pd.DataFrame:
    usecols = [src for src in column_map if src]
    raw = pd.read_csv(path, usecols=usecols, low_memory=False)
    renamed = raw.rename(columns=column_map)
    if "timestamp" not in renamed.columns:
        raise ValueError("Frontier load requires a timestamp column")
    if "total_power_mw" not in renamed.columns:
        raise ValueError("Frontier load requires total_power_mw mapping")

    timestamps = pd.to_datetime(renamed["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Frontier Date/Time contains unparseable timestamps")

    frame = pd.DataFrame(index=renamed.index)
    frame["timestamp"] = timestamps
    for column in (*CANONICAL_POWER_COLUMNS, "pue_observed"):
        if column in renamed.columns:
            frame[column] = pd.to_numeric(renamed[column], errors="coerce")

    if frame["total_power_mw"].isna().any():
        raise ValueError("Frontier total_power_mw contains non-numeric values")

    frame = frame.sort_values("timestamp").reset_index(drop=True)
    origin = frame["timestamp"].iloc[0]
    frame["time_seconds"] = (
        (frame["timestamp"] - origin).dt.total_seconds().astype(float)
    )
    # Drop wall-clock after building relative axis (canonical generator profiles
    # only need time_seconds).
    return frame


def _load_canonical(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "time_seconds" not in frame.columns or "total_power_mw" not in frame.columns:
        raise ValueError("canonical measured CSV requires time_seconds and total_power_mw")
    out = pd.DataFrame()
    out["time_seconds"] = pd.to_numeric(frame["time_seconds"], errors="coerce")
    for column in (*CANONICAL_POWER_COLUMNS, "pue_observed"):
        if column in frame.columns:
            out[column] = pd.to_numeric(frame[column], errors="coerce")
    if out["time_seconds"].isna().any() or out["total_power_mw"].isna().any():
        raise ValueError("canonical measured CSV has non-numeric required columns")
    out = out.sort_values("time_seconds").reset_index(drop=True)
    return out


def observed_timestep_seconds(frame: pd.DataFrame) -> float | None:
    time_s = np.asarray(frame["time_seconds"], dtype=float)
    if time_s.size < 2:
        return None
    deltas = np.diff(time_s)
    finite = deltas[np.isfinite(deltas) & (deltas > 0)]
    if finite.size == 0:
        return None
    return float(np.median(finite))
