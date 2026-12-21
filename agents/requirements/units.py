"""Normalize requirements intake quantities, not simulator or CLI values.

JSON numbers in named spec fields are already canonical (legacy clients).
Strings represent source quantities and must state their units. Never infer a
unit from magnitude. Use SI powers of ten and round to float only at the end.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, DecimalException

from agents.requirements.schema import SPEC_FLOAT_FIELDS

RAMP_FIELD = "max_ramp_mw_per_min"
QUANTITY_FIELDS = frozenset(
    name for name in SPEC_FLOAT_FIELDS if name.endswith("_w")
) | {"site_capacity_mw", RAMP_FIELD}

# Shared with the mock so a matched source span has the same numeric grammar.
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
# mW is milliwatts, NOT MW. Accept written-out units as well as SI symbols.
POWER_UNIT = r"(?:(?-i:MW)|(?i:[kg]?w|(?:kilo|mega|giga)?watts?))"
TIME_UNIT = r"(?i:s|secs?|seconds?|mins?|minutes?|h|hrs?|hours?)"
RATE_SEPARATOR = r"(?:\s*/\s*|\s+(?i:per)\s+)"
_QUANTITY = re.compile(
    rf"(?P<number>{NUMBER})\s*(?P<power>{POWER_UNIT})"
    rf"(?:{RATE_SEPARATOR}(?P<time>{TIME_UNIT}))?"
)
_WATTS = {
    "w": 1, "watt": 1,
    "kw": 1_000, "kilowatt": 1_000,
    "mw": 1_000_000, "megawatt": 1_000_000,
    "gw": 1_000_000_000, "gigawatt": 1_000_000_000,
}


def normalize_power_quantity(field: str, value: object) -> float:
    """Return site MW, component W, or ramp MW/min; reject incompatible units."""
    if field not in QUANTITY_FIELDS:
        raise ValueError(f"{field} is not a power or ramp field")
    if isinstance(value, bool):
        raise TypeError("boolean is not a quantity")
    if isinstance(value, (int, float)):
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError("canonical quantity out of range") from exc
        if not math.isfinite(result):
            raise ValueError("canonical quantity must be finite")
        return result
    if not isinstance(value, str):
        raise TypeError(f"expected a source quantity string or canonical number for {field}")
    match = _QUANTITY.fullmatch(value.strip())
    if not match:
        raise ValueError(f"expected an explicit power unit for {field}: {value!r}")

    time = match["time"]
    if (time is not None) != (field == RAMP_FIELD):
        raise ValueError(f"incompatible power/rate units for {field}: {value!r}")
    watts = _WATTS[match["power"].lower().removesuffix("s")]
    target_watts = 1 if field.endswith("_w") else 1_000_000
    # A change of 1 MW/s is 60 MW/min, and 1 MW/h is 1/60 MW/min.
    if time and time.lower().startswith("s"):
        watts *= 60
    elif time and time.lower().startswith("h"):
        target_watts *= 60
    try:
        number = Decimal(match["number"].replace(",", ""))
        result = float(number * watts / target_watts)
    except DecimalException as exc:
        raise ValueError(f"quantity out of range: {value!r}") from exc
    if not math.isfinite(result) or (not result and number):
        raise ValueError(f"quantity out of range: {value!r}")
    return result
