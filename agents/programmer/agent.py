"""Programmer Agent: DataCenterSpec to untrusted baseline.py."""

from __future__ import annotations

import ast
from pathlib import Path
from uuid import uuid4

from agents.programmer.contracts import PROMPT_VERSION, REQUIRED_ENTRYPOINT
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import (
    ProgrammerNotReadyError,
    ProgrammerResult,
)
from agents.programmer.prompt_builder import build_programmer_prompt
from shared.llm.factory import build_programmer_llm
from agents.programmer.provider import ProgrammerLLM, load_programmer_model_config
from agents.programmer.storage import (
    next_generation_id,
    programmer_root,
    write_generation_artifacts,
)
from agents.requirements.schema import DataCenterSpec, RequirementsAgentResult, RequirementsState
from agents.requirements.storage import (
    append_history,
    utc_now,
)
from agents.requirements.validator import evaluate_readiness

EVENT_PROGRAMMER_STARTED = "PROGRAMMER_STARTED"
EVENT_PROGRAMMER_PROMPT_BUILT = "PROGRAMMER_PROMPT_BUILT"
EVENT_PROGRAM_GENERATED = "PROGRAM_GENERATED"
EVENT_PROGRAM_SYNTAX_VALIDATED = "PROGRAM_SYNTAX_VALIDATED"
EVENT_PROGRAM_ARTIFACT_SAVED = "PROGRAM_ARTIFACT_SAVED"
EVENT_PROGRAMMER_FAILED = "PROGRAMMER_FAILED"


class ProgrammerAgent:
    def __init__(
        self,
        llm: ProgrammerLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        provider: str | None = None,
        models_config_path: Path | str | None = None,
    ) -> None:
        config = load_programmer_model_config(models_config_path)
        self.provider = provider or config["provider"]
        self.model_name = model_name or config["model"]
        self.llm = llm or build_programmer_llm(models_config_path)
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex

    def generate(
        self,
        spec: DataCenterSpec | None = None,
        *,
        requirements_result: RequirementsAgentResult | None = None,
        regenerate: bool = False,
        measured_prior: str | None = None,
    ) -> ProgrammerResult:
        resolved_spec, spec_revision = self._resolve_ready_spec(spec, requirements_result)
        generation_id = next_generation_id(self.runs_dir, self.run_id)
        digest = spec_hash(resolved_spec)
        previous = {"regenerate": regenerate} if regenerate else None

        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PROGRAMMER_STARTED,
            {
                "generation_id": generation_id,
                "spec_hash": digest,
                "measured_prior": bool(measured_prior),
            },
            spec_revision,
        )

        prompt = build_programmer_prompt(
            resolved_spec,
            previous_metadata=previous,
            measured_prior=measured_prior,
        )
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PROGRAMMER_PROMPT_BUILT,
            {"generation_id": generation_id, "prompt_version": PROMPT_VERSION},
            spec_revision,
        )

        generation = self.llm.generate_program(prompt)
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PROGRAM_GENERATED,
            {
                "generation_id": generation_id,
                "entrypoint": generation.entrypoint,
                "source_chars": len(generation.source_code),
            },
            spec_revision,
        )

        syntax_ok, syntax_error = _syntax_ok(generation.source_code)
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PROGRAM_SYNTAX_VALIDATED,
            {"generation_id": generation_id, "valid": syntax_ok},
            spec_revision,
        )

        output_file = str(
            programmer_root(self.runs_dir, self.run_id)
            / generation_id
            / "baseline.py"
        )
        metadata: dict[str, object] = {
            "spec_revision": spec_revision,
            "spec_hash": digest,
            "prompt_version": PROMPT_VERSION,
            "model_provider": self.provider,
            "model_name": self.model_name,
            "generated_at": utc_now(),
            "output_file": output_file,
            "regenerate": regenerate,
        }
        if measured_prior:
            from engine.measured.prior import prior_hash as _prior_hash

            metadata["measured_prior"] = True
            metadata["measured_prior_hash"] = _prior_hash(measured_prior)
        result = ProgrammerResult(
            run_id=self.run_id,
            generation_id=generation_id,
            status="generated" if syntax_ok else "generation_failed",
            source_code=generation.source_code,
            output_file=output_file,
            model_name=self.model_name,
            generation_metadata=metadata,
            assumptions_used=list(generation.assumptions_used),
            warnings=list(generation.warnings)
            + ([] if syntax_ok else [f"invalid Python syntax: {syntax_error}"]),
            dependencies=list(generation.dependencies),
            entrypoint=generation.entrypoint or REQUIRED_ENTRYPOINT,
        )
        write_generation_artifacts(
            result,
            prompt,
            self.runs_dir,
            promote=syntax_ok,
        )
        if syntax_ok:
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_PROGRAM_ARTIFACT_SAVED,
                {"generation_id": generation_id, "output_file": output_file},
                spec_revision,
            )
        else:
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_PROGRAMMER_FAILED,
                {"generation_id": generation_id, "reason": "syntax"},
                spec_revision,
            )
        return result

    def _resolve_ready_spec(
        self,
        spec: DataCenterSpec | None,
        requirements_result: RequirementsAgentResult | None,
    ) -> tuple[DataCenterSpec, int]:
        if requirements_result is not None:
            if (
                requirements_result.status != "ready_for_programming"
                or requirements_result.spec is None
            ):
                raise ProgrammerNotReadyError(
                    "ProgrammerAgent requires RequirementsAgentResult.status "
                    "== 'ready_for_programming' and a non-null spec."
                )
            return requirements_result.spec, requirements_result.state.revision_number

        if spec is None:
            raise ProgrammerNotReadyError(
                "ProgrammerAgent.generate requires spec or requirements_result."
            )

        now = utc_now()
        state = RequirementsState(
            run_id=self.run_id,
            spec=spec,
            created_at=now,
            updated_at=now,
        )
        readiness = evaluate_readiness(state)
        if not readiness.ready:
            raise ProgrammerNotReadyError(
                "DataCenterSpec is not ready for programming: "
                f"missing={readiness.missing_fields} "
                f"invalid={readiness.invalid_fields} "
                f"conflicts={readiness.conflicting_fields}"
            )
        return spec, 0


def _syntax_ok(source_code: str) -> tuple[bool, str]:
    try:
        ast.parse(source_code)
    except SyntaxError as exc:
        return False, str(exc)
    return True, ""
