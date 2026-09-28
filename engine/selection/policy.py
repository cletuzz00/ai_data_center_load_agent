"""Load SelectionPolicy and compute a reproducible policy fingerprint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shared.paths import repo_root

import yaml

from engine.selection.models import POLICY_VERSION, SelectionPolicy

DEFAULT_CONFIG_PATH = repo_root() / "config" / "selection.yaml"


def load_selection_policy(path: Path | str | None = None) -> SelectionPolicy:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        return SelectionPolicy()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        return SelectionPolicy()
    if not isinstance(raw, dict):
        raise ValueError(f"invalid selection config file: {config_path}")
    return SelectionPolicy.model_validate(raw)


def policy_hash(policy: SelectionPolicy) -> str:
    """SHA-256 of canonical JSON including policy version for reproducibility."""
    payload = {
        "policy_version": POLICY_VERSION,
        "policy": policy.model_dump(mode="json"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
