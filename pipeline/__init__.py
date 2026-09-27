"""Pipeline: Requirements → … → Finalizer (end-to-end) or one-shot path."""

from pipeline.end_to_end import EndToEndRunner
from pipeline.models import EndToEndResult, PipelineResult
from pipeline.orchestrator import Pipeline

__all__ = ["Pipeline", "PipelineResult", "EndToEndRunner", "EndToEndResult"]
