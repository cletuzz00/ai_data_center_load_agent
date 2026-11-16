"""Load per-role model settings from config/models.yaml. No secrets."""

from __future__ import annotations

import os
from pathlib import Path

from shared.paths import repo_root

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_MODELS_PATH = repo_root() / "config" / "models.yaml"
DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
MOCK_PROVIDERS = frozenset({"mock", ""})
REAL_PROVIDERS = frozenset({"openai_compat", "qwen"})

_ROLE_MAX_TOKENS = {
    "requirements": 4096,
    "programmer": 16384,
    "designer": 16384,
}


class RoleModelConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = "requirements"
    provider: str = "mock"
    model: str = "configurable-model-name"
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = Field(default=120, gt=0)
    max_tokens: int = Field(default=4096, gt=0)
    response_format_json: bool = False
    # Sampling. temperature 0 repeats the same output for the same prompt, so
    # code-writing roles need > 0 for retries to produce different candidates.
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Optional base seed. The client adds its call index, so successive calls
    # differ while a whole run stays repeatable. None lets the server choose.
    seed: int | None = None

    @property
    def normalized_provider(self) -> str:
        return (self.provider or "mock").strip().lower()


def load_role_config(role: str, path: Path | str | None = None) -> RoleModelConfig:
    config_path = Path(path) if path is not None else DEFAULT_MODELS_PATH
    raw_role: dict = {}
    if config_path.is_file():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            block = raw.get(role, {})
            if isinstance(block, dict):
                raw_role = block
    env_base = os.environ.get("QWEN_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    payload = {
        "role": role,
        "provider": raw_role.get("provider", "mock"),
        "model": raw_role.get("model", "configurable-model-name"),
        "base_url": env_base or raw_role.get("base_url") or DEFAULT_BASE_URL,
        "timeout_seconds": raw_role.get("timeout_seconds", 120),
        "max_tokens": raw_role.get("max_tokens", _ROLE_MAX_TOKENS.get(role, 4096)),
        "response_format_json": raw_role.get("response_format_json", False),
        "temperature": raw_role.get("temperature", 0.0),
        "seed": raw_role.get("seed"),
    }
    return RoleModelConfig.model_validate(payload)


def resolve_api_key() -> str | None:
    return os.environ.get("QWEN_API_KEY") or os.environ.get("OPENAI_API_KEY")
