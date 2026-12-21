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
    if fmt == "m100_v1":
        return _load_m100(path)
    if fmt == "mit_v1":
        return _load_mit(path)
    if fmt == "google_util_v1":
        return _load_google_util(path)
    if fmt == "summit_nodes_v1":
        return _load_summit_nodes(path)
    if fmt == "last_power_v1":
        return _load_last_power(path)
    raise ValueError(f"unsupported measured dataset format: {fmt}")


def _infer_format(path: Path) -> str:
    header = pd.read_csv(path, nrows=0)
    columns = set(header.columns)
    if "Frontier Total Power" in columns and "Date/Time" in columns:
        return "frontier_v1"
    if "Tot_ict" in columns and "timestamp" in columns:
        return "m100_v1"
    if columns >= {"timestamp", "power_draw_W"}:
        return "mit_v1"
    if "measured_power_util" in columns and "time" in columns:
        return "google_util_v1"
    if "node_input_power_w" in columns and "hostname" in columns:
        return "summit_nodes_v1"
    if columns >= {"timestamp_secs", "measured_kW"}:
        return "last_power_v1"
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


def _load_m100(path: Path) -> pd.DataFrame:
    """CINECA M100-style facility table: ICT + cooling components in kW."""
    usecols = [
        "timestamp",
        "Tot_ict",
        "Tot_chiller",
        "Tot_cdz",
        "Tot_qpompe",
    ]
    raw = pd.read_csv(path, usecols=usecols, low_memory=False)
    timestamps = pd.to_datetime(raw["timestamp"], errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError("M100 timestamp contains unparseable values")
    it_kw = pd.to_numeric(raw["Tot_ict"], errors="coerce").fillna(0.0)
    cool_kw = (
        pd.to_numeric(raw["Tot_chiller"], errors="coerce").fillna(0.0)
        + pd.to_numeric(raw["Tot_cdz"], errors="coerce").fillna(0.0)
        + pd.to_numeric(raw["Tot_qpompe"], errors="coerce").fillna(0.0)
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamps.dt.tz_convert(None),
            "it_power_mw": it_kw / 1000.0,
            "cooling_power_mw": cool_kw / 1000.0,
            "auxiliary_power_mw": 0.0,
        }
    )
    frame["total_power_mw"] = frame["it_power_mw"] + frame["cooling_power_mw"]
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    origin = frame["timestamp"].iloc[0]
    frame["time_seconds"] = (
        (frame["timestamp"] - origin).dt.total_seconds().astype(float)
    )
    return frame


def _load_mit(path: Path) -> pd.DataFrame:
    """MIT Supercloud: unix seconds + facility watts."""
    raw = pd.read_csv(path)
    if "timestamp" not in raw.columns or "power_draw_W" not in raw.columns:
        raise ValueError("MIT CSV requires timestamp and power_draw_W")
    epoch = pd.to_numeric(raw["timestamp"], errors="coerce")
    watts = pd.to_numeric(raw["power_draw_W"], errors="coerce")
    if epoch.isna().any() or watts.isna().any():
        raise ValueError("MIT CSV has non-numeric timestamp or power_draw_W")
    timestamps = pd.to_datetime(epoch, unit="s", utc=True).dt.tz_convert(None)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "total_power_mw": watts / 1_000_000.0,
        }
    )
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    origin = frame["timestamp"].iloc[0]
    frame["time_seconds"] = (
        (frame["timestamp"] - origin).dt.total_seconds().astype(float)
    )
    return frame


def _load_google_util(path: Path) -> pd.DataFrame:
    """Google PDU utilization: shape-only peer (util stored as total_power_mw proxy)."""
    raw = pd.read_csv(path)
    required = {"time", "measured_power_util"}
    if not required.issubset(raw.columns):
        raise ValueError("Google CSV requires time and measured_power_util")
    if "bad_measurement_data" in raw.columns:
        raw = raw.loc[~raw["bad_measurement_data"].astype(bool)].copy()
    util = pd.to_numeric(raw["measured_power_util"], errors="coerce")
    if util.isna().any():
        raise ValueError("Google measured_power_util has non-numeric values")
    # Trace-relative clock: median step ~3e8 → treat as microseconds → 300 s.
    t_raw = pd.to_numeric(raw["time"], errors="coerce").to_numpy(dtype=float)
    order = np.argsort(t_raw)
    t_sorted = t_raw[order]
    util_sorted = util.to_numpy(dtype=float)[order]
    if t_sorted.size < 2:
        raise ValueError("Google util series too short")
    deltas = np.diff(t_sorted)
    median_dt = float(np.median(deltas[np.isfinite(deltas) & (deltas > 0)]))
    step_seconds = median_dt / 1_000_000.0 if median_dt > 1000 else float(median_dt)
    time_seconds = np.arange(t_sorted.size, dtype=float) * step_seconds
    origin = pd.Timestamp("2009-01-01")
    timestamps = origin + pd.to_timedelta(time_seconds, unit="s")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "time_seconds": time_seconds,
            # Utilization in [0,1] as a normalized load proxy for shape scoring.
            "total_power_mw": util_sorted,
        }
    )
    return frame


def _load_last_power(path: Path) -> pd.DataFrame:
    """LLNL LAST Power-Provisioning facility traces: unix secs + measured_kW.

    Total-only series (no IT/cooling split). Drops a leading all-zero power
    prefix when present (Hawk publishes ~1500 leading zeros).
    """
    raw = pd.read_csv(path)
    if "timestamp_secs" not in raw.columns or "measured_kW" not in raw.columns:
        raise ValueError("LAST CSV requires timestamp_secs and measured_kW")
    epoch = pd.to_numeric(raw["timestamp_secs"], errors="coerce")
    kw = pd.to_numeric(raw["measured_kW"], errors="coerce")
    mask = epoch.notna() & kw.notna() & np.isfinite(epoch) & np.isfinite(kw)
    epoch = epoch.loc[mask].to_numpy(dtype=float)
    kw = kw.loc[mask].to_numpy(dtype=float)
    if epoch.size == 0:
        raise ValueError("LAST CSV has no finite timestamp_secs/measured_kW rows")

    # Drop leading zero-power prefix (documented for Hawk).
    first_nonzero = int(np.argmax(kw != 0.0)) if np.any(kw != 0.0) else 0
    if first_nonzero > 0:
        epoch = epoch[first_nonzero:]
        kw = kw[first_nonzero:]

    order = np.argsort(epoch, kind="mergesort")
    epoch = epoch[order]
    kw = kw[order]
    timestamps = pd.to_datetime(epoch, unit="s", utc=True).tz_convert(None)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "total_power_mw": kw / 1000.0,
        }
    )
    origin = frame["timestamp"].iloc[0]
    frame["time_seconds"] = (
        (frame["timestamp"] - origin).dt.total_seconds().astype(float)
    )
    return frame.reset_index(drop=True)


def _load_summit_nodes(path: Path) -> pd.DataFrame:
    """Summit node-level day file: sum node_input_power_w across hosts per timestamp."""
    raw = pd.read_csv(
        path,
        usecols=["timestamp", "hostname", "node_input_power_w"],
        low_memory=False,
    )
    timestamps = pd.to_datetime(raw["timestamp"], errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError("Summit timestamp contains unparseable values")
    watts = pd.to_numeric(raw["node_input_power_w"], errors="coerce")
    tmp = pd.DataFrame(
        {
            "timestamp": timestamps.dt.tz_convert(None),
            "node_input_power_w": watts,
        }
    )
    tmp = tmp.dropna(subset=["timestamp", "node_input_power_w"])
    grouped = (
        tmp.groupby("timestamp", sort=True)["node_input_power_w"]
        .sum()
        .reset_index()
    )
    frame = pd.DataFrame(
        {
            "timestamp": grouped["timestamp"],
            "total_power_mw": grouped["node_input_power_w"] / 1_000_000.0,
        }
    )
    origin = frame["timestamp"].iloc[0]
    frame["time_seconds"] = (
        (frame["timestamp"] - origin).dt.total_seconds().astype(float)
    )
    return frame


def observed_timestep_seconds(frame: pd.DataFrame) -> float | None:
    time_s = np.asarray(frame["time_seconds"], dtype=float)
    if time_s.size < 2:
        return None
    deltas = np.diff(time_s)
    finite = deltas[np.isfinite(deltas) & (deltas > 0)]
    if finite.size == 0:
        return None
    return float(np.median(finite))
