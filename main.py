"""CLI entry point for the deterministic electrical load simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.electrical.load_generator import generate_load_profile, write_load_profile_csv
from engine.electrical.schema import load_datacenter_config
from engine.validation.m1_validator import validate_load_profile

DEFAULT_CONFIG_PATH = Path("config/datacenter.yaml")
DEFAULT_OUTPUT_PATH = Path("outputs/load_profile.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic AI data-center electrical load profile."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to datacenter YAML configuration.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV path for the generated load profile.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_datacenter_config(args.config)
    frame = generate_load_profile(config)
    result = validate_load_profile(frame, config)
    output_path = write_load_profile_csv(frame, args.output)
    print(f"Wrote {len(frame)} rows to {output_path}")
    print(f"Validation {'passed' if result.passed else 'failed'}")
    for failure in result.failures:
        print(f"  FAIL: {failure}")
    for warning in result.warnings:
        print(f"  WARN: {warning}")
    print(
        "peak_it_mw={:.6f} average_it_mw={:.6f} "
        "peak_facility_mw={:.6f} average_facility_mw={:.6f} "
        "peak_reactive_mvar={:.6f}".format(
            result.peak_it_mw,
            result.average_it_mw,
            result.peak_facility_mw,
            result.average_facility_mw,
            result.peak_reactive_mvar,
        )
    )
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
