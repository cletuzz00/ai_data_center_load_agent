"""Early baseline CSV checks, independent of the generator's electrical code."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from agents.programmer.contracts import REQUIRED_COLUMNS
from agents.requirements.schema import DataCenterSpec
from engine.validation.config import load_validator_config


def _number(text: str | None) -> float:
    try:
        return float(text) if text is not None else math.nan
    except ValueError:
        return math.nan


def _matches_mw(observed: float, expected: float, rtol: float) -> bool:
    return (
        math.isfinite(observed)
        and math.isfinite(expected)
        and math.isclose(observed, expected, rel_tol=rtol)
    )


def check_smoke_profile(path: Path, spec: DataCenterSpec) -> tuple[list[str], list[str]]:
    """Return repair reasons and missing columns. Stop at the first faulty row."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            reader.fieldnames = [name.strip() for name in reader.fieldnames or ()]
            missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
            if missing:
                message = "load_profile.csv is missing required columns: " + ", ".join(missing)
                return [message], missing

            if spec.number_of_nodes is None or spec.pue is None or not math.isfinite(spec.pue):
                return ["smoke checks require spec.number_of_nodes and a finite spec.pue"], []

            # Use the validator's dimensionless tolerance, not a fixed MW floor
            # (1e-6 MW would hide a missing watt in a watt-scale system).
            rtol = load_validator_config().rtol
            nodes_per_million = spec.number_of_nodes / 1_000_000
            saw_data = False
            for row in reader:
                saw_data = True
                where = f"load_profile.csv line {reader.line_num}"
                node_w = _number(row["node_power_w"])
                if not math.isfinite(node_w):
                    return [
                        f"{where}: expected finite node_power_w in W; "
                        f"observed {row['node_power_w'] or '<empty>'} W"
                    ], []

                # Reduce the W scale before multiplication to avoid overflowing
                # an intermediate fleet power when the result in MW is finite.
                expected_it = nodes_per_million * node_w
                it_mw = _number(row["it_power_mw"])
                if not _matches_mw(it_mw, expected_it, rtol):
                    return [
                        f"{where}: it_power_mw expected {expected_it:.12g} MW "
                        f"({spec.number_of_nodes} nodes × node_power_w {node_w:.12g} W/node / 1e6 W/MW); "
                        f"observed {row['it_power_mw'] or '<empty>'} MW"
                    ], []
                expected_total = it_mw * spec.pue
                if not _matches_mw(_number(row["total_power_mw"]), expected_total, rtol):
                    return [
                        f"{where}: total_power_mw expected {expected_total:.12g} MW "
                        f"({it_mw:.12g} MW IT × PUE {spec.pue:g}); "
                        f"observed {row['total_power_mw'] or '<empty>'} MW"
                    ], []
            if not saw_data:
                return ["load_profile.csv has no data rows"], []
    except (csv.Error, UnicodeError, OSError) as exc:
        return [f"cannot read load_profile.csv: {exc}"], []
    return [], []
