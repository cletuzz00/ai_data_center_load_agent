"""Deterministic DataCenterSpec fingerprint."""

from __future__ import annotations

import hashlib
import json

from agents.requirements.schema import DataCenterSpec


def spec_hash(spec: DataCenterSpec) -> str:
    """Return SHA-256 of the canonical JSON representation of spec."""
    payload = json.dumps(
        spec.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
