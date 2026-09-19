"""Fixture program that writes a nonempty load profile and exits 0."""

from __future__ import annotations

import argparse
from pathlib import Path


def generate_load_profile(spec: object) -> str:
    return "time_seconds,gpu_utilization\n0,0.5\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", default="load_profile.csv")
    args = parser.parse_args()
    Path(args.spec).read_text(encoding="utf-8")
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(generate_load_profile(None), encoding="utf-8")


if __name__ == "__main__":
    main()
