"""Fixture program that exits 0 without writing load_profile.csv."""

from __future__ import annotations

import argparse
from pathlib import Path


def generate_load_profile(spec: object) -> None:
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", default="load_profile.csv")
    args = parser.parse_args()
    Path(args.spec).read_text(encoding="utf-8")


if __name__ == "__main__":
    main()
