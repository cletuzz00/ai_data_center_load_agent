"""Fixture program that fails before writing a load profile."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    sys.stderr.write("baseline failed\n")
    sys.exit(2)
