"""Shared OpenAI-compatible LLM client and config. No readiness or execution."""

from shared.llm.client import OpenAICompatClient
from shared.llm.config import RoleModelConfig, load_role_config
from shared.llm.parse import parse_json_object, parse_model

__all__ = [
    "OpenAICompatClient",
    "RoleModelConfig",
    "load_role_config",
    "parse_json_object",
    "parse_model",
]
