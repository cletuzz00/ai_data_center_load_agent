"""Shared OpenAI-compatible LLM client and config. No readiness or execution."""

from llm.client import OpenAICompatClient
from llm.config import RoleModelConfig, load_role_config
from llm.parse import parse_json_object, parse_model

__all__ = [
    "OpenAICompatClient",
    "RoleModelConfig",
    "load_role_config",
    "parse_json_object",
    "parse_model",
]
