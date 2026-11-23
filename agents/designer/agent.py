"""Designer Agent: DataCenterSpec + baseline text -> isolated pytest suite."""

from __future__ import annotations

import ast
from pathlib import Path
from uuid import uuid4

from agents.designer.contracts import PROMPT_VERSION, REQUIRED_CATEGORIES, REQUIRED_TEST_FILES
from agents.designer.models import DesignerResult, GeneratedTestFile, TestPlan
from agents.designer.normalize import (
    remap_bounds_categories_in_plan,
    soften_suite_time_dtype_asserts,
)
from agents.designer.paths import UnsafeDesignerPathError, safe_relative_path
from agents.designer.prompt_builder import build_designer_prompt
from agents.designer.provider import DesignerLLM, load_designer_model_config
from agents.designer.suite_checks import validate_suite_contract
from shared.llm.factory import build_designer_llm
from agents.designer.storage import next_design_id, write_design_artifacts
from agents.programmer.contracts import REQUIRED_ENTRYPOINT
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec, RequirementsState
from agents.requirements.storage import append_history, utc_now
from agents.requirements.validator import evaluate_readiness

EVENT_DESIGNER_STARTED = "DESIGNER_STARTED"
EVENT_DESIGNER_PROMPT_BUILT = "DESIGNER_PROMPT_BUILT"
EVENT_TEST_PLAN_GENERATED = "TEST_PLAN_GENERATED"
EVENT_TEST_FILES_GENERATED = "TEST_FILES_GENERATED"
EVENT_TEST_SYNTAX_VALIDATED = "TEST_SYNTAX_VALIDATED"
EVENT_DESIGN_ARTIFACTS_SAVED = "DESIGN_ARTIFACTS_SAVED"
EVENT_DESIGNER_FAILED = "DESIGNER_FAILED"
EVENT_DESIGNER_RETRY = "DESIGNER_RETRY"

DEFAULT_MAX_DESIGN_ATTEMPTS = 3


class DesignerAgent:
    def __init__(
        self,
        llm: DesignerLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        provider: str | None = None,
        models_config_path: Path | str | None = None,
        max_design_attempts: int = DEFAULT_MAX_DESIGN_ATTEMPTS,
    ) -> None:
        config = load_designer_model_config(models_config_path)
        self.provider = provider or config["provider"]
        self.model_name = model_name or config["model"]
        self.llm = llm or build_designer_llm(models_config_path)
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        if max_design_attempts < 1:
            raise ValueError("max_design_attempts must be >= 1")
        self.max_design_attempts = max_design_attempts

    def design(
        self,
        spec: DataCenterSpec | None,
        programmer_result: ProgrammerResult,
        baseline_source: str,
        *,
        requirements_ready: bool = True,
        prior_errors: list[str] | None = None,
    ) -> DesignerResult:
        design_id = next_design_id(self.runs_dir, self.run_id)
        failure = self._precondition_failure(
            spec, programmer_result, baseline_source, design_id, requirements_ready
        )
        if failure is not None:
            return failure

        assert spec is not None
        digest = spec_hash(spec)
        revision = int(programmer_result.generation_metadata.get("spec_revision", 0))
        prior_errors = list(prior_errors or [])
        last_failed: DesignerResult | None = None

        for attempt in range(1, self.max_design_attempts + 1):
            if attempt > 1:
                design_id = next_design_id(self.runs_dir, self.run_id)
                append_history(
                    self.runs_dir,
                    self.run_id,
                    EVENT_DESIGNER_RETRY,
                    {
                        "design_id": design_id,
                        "attempt": attempt,
                        "prior_errors": list(prior_errors),
                    },
                    revision,
                )

            result = self._design_once(
                spec=spec,
                programmer_result=programmer_result,
                baseline_source=baseline_source,
                design_id=design_id,
                digest=digest,
                revision=revision,
                prior_errors=prior_errors or None,
            )
            if result.status == "designed":
                return result

            last_failed = result
            prior_errors = [
                warning
                for warning in result.warnings
                if warning.startswith("missing ")
                or warning.startswith("invalid ")
                or warning.startswith("generated tests")
                or "UnsafeDesignerPathError" in warning
                or "path" in warning.lower()
            ] or list(result.warnings)

        assert last_failed is not None
        return last_failed

    def _design_once(
        self,
        *,
        spec: DataCenterSpec,
        programmer_result: ProgrammerResult,
        baseline_source: str,
        design_id: str,
        digest: str,
        revision: int,
        prior_errors: list[str] | None,
    ) -> DesignerResult:
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_DESIGNER_STARTED,
            {
                "design_id": design_id,
                "spec_hash": digest,
                "baseline_generation_id": programmer_result.generation_id,
            },
            revision,
        )

        prompt = build_designer_prompt(
            spec,
            programmer_result,
            baseline_source,
            prior_errors=prior_errors,
        )
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_DESIGNER_PROMPT_BUILT,
            {"design_id": design_id, "prompt_version": PROMPT_VERSION},
            revision,
        )

        generation = self.llm.design_tests(prompt)
        softened_files = soften_suite_time_dtype_asserts(generation.files)
        generation = generation.model_copy(update={"files": softened_files})
        plan = remap_bounds_categories_in_plan(
            generation.test_plan.model_copy(
                update={
                    "baseline_generation_id": programmer_result.generation_id,
                    "spec_hash": digest,
                }
            )
        )
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_TEST_PLAN_GENERATED,
            {"design_id": design_id, "n_tests": len(plan.tests)},
            revision,
        )

        errors = _validate_generated_files(generation.files, design_id)
        errors.extend(_validate_required_coverage(plan, generation.files))
        errors.extend(validate_suite_contract(generation.files))
        suite_text = "\n".join(item.content for item in generation.files)
        if REQUIRED_ENTRYPOINT not in suite_text:
            errors.append("generated tests do not reference generate_load_profile")

        status = "designed" if not errors else "design_failed"
        result = DesignerResult(
            run_id=self.run_id,
            design_id=design_id,
            status=status,
            spec_hash=digest,
            baseline_generation_id=programmer_result.generation_id,
            test_plan=plan,
            generated_test_files=[],
            warnings=list(generation.warnings) + errors,
            assumptions=[],
            model_provider=self.provider,
            model_name=self.model_name,
            prompt_version=PROMPT_VERSION,
            created_at=utc_now(),
        )

        safe_files = [item for item in generation.files if _file_is_safe(item, design_id)]
        if errors:
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_DESIGNER_FAILED,
                {"design_id": design_id, "errors": errors},
                revision,
            )
            write_design_artifacts(
                result,
                prompt,
                spec.model_dump_json(indent=2),
                safe_files,
                self.runs_dir,
                promote=False,
            )
            return result

        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_TEST_FILES_GENERATED,
            {"design_id": design_id, "n_files": len(generation.files)},
            revision,
        )
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_TEST_SYNTAX_VALIDATED,
            {"design_id": design_id, "valid": True},
            revision,
        )
        written = write_design_artifacts(
            result,
            prompt,
            spec.model_dump_json(indent=2),
            generation.files,
            self.runs_dir,
            promote=True,
        )
        result = result.model_copy(update={"generated_test_files": written})
        (Path(written[0]).resolve().parents[1] / "designer_result.json").write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_DESIGN_ARTIFACTS_SAVED,
            {"design_id": design_id, "n_files": len(written)},
            revision,
        )
        return result

    def _precondition_failure(
        self,
        spec: DataCenterSpec | None,
        programmer_result: ProgrammerResult,
        baseline_source: str,
        design_id: str,
        requirements_ready: bool,
    ) -> DesignerResult | None:
        reasons: list[str] = []
        digest = ""
        if spec is None:
            reasons.append("DataCenterSpec is missing")
        else:
            digest = spec_hash(spec)
            now = utc_now()
            readiness = evaluate_readiness(
                RequirementsState(
                    run_id=self.run_id,
                    spec=spec,
                    created_at=now,
                    updated_at=now,
                )
            )
            if not readiness.ready or not requirements_ready:
                reasons.append("requirements are not ready_for_programming")
        if programmer_result.status != "generated":
            reasons.append("ProgrammerResult.status is not generated")
        if not baseline_source.strip():
            reasons.append("baseline source is empty")
        else:
            try:
                ast.parse(baseline_source)
            except SyntaxError as exc:
                reasons.append(f"baseline source is not valid Python: {exc}")
        recorded = programmer_result.generation_metadata.get("spec_hash")
        if spec is not None and recorded != digest:
            reasons.append("spec_hash does not match ProgrammerResult")
        if (
            programmer_result.entrypoint
            and programmer_result.entrypoint != REQUIRED_ENTRYPOINT
        ):
            reasons.append("programmer entrypoint is not generate_load_profile")
        if not reasons:
            return None
        return _failed_result(
            run_id=self.run_id,
            design_id=design_id,
            spec_hash=digest,
            baseline_generation_id=programmer_result.generation_id,
            provider=self.provider,
            model_name=self.model_name,
            warnings=reasons,
        )


def _failed_result(
    *,
    run_id: str,
    design_id: str,
    spec_hash: str,
    baseline_generation_id: str,
    provider: str | None,
    model_name: str | None,
    warnings: list[str],
) -> DesignerResult:
    return DesignerResult(
        run_id=run_id,
        design_id=design_id,
        status="design_failed",
        spec_hash=spec_hash,
        baseline_generation_id=baseline_generation_id,
        test_plan=TestPlan(
            baseline_generation_id=baseline_generation_id,
            spec_hash=spec_hash,
        ),
        warnings=warnings,
        model_provider=provider,
        model_name=model_name,
        prompt_version=PROMPT_VERSION,
        created_at=utc_now(),
    )


def _validate_generated_files(
    files: list[GeneratedTestFile],
    design_id: str,
) -> list[str]:
    errors: list[str] = []
    # design_root used only to validate relative structure
    scratch = Path("dummy_design_root") / design_id
    for item in files:
        try:
            safe_relative_path(item.relative_path, scratch)
        except UnsafeDesignerPathError as exc:
            errors.append(str(exc))
            continue
        if item.relative_path.endswith(".py"):
            try:
                ast.parse(item.content)
            except SyntaxError as exc:
                errors.append(f"invalid Python syntax in {item.relative_path}: {exc}")
    return errors


def _validate_required_coverage(
    plan: TestPlan,
    files: list[GeneratedTestFile],
) -> list[str]:
    errors: list[str] = []
    present_paths = {item.relative_path for item in files}
    for required in REQUIRED_TEST_FILES:
        if required not in present_paths:
            errors.append(f"missing required test file: {required}")
    present_categories = {case.category for case in plan.tests}
    for required in REQUIRED_CATEGORIES:
        if required not in present_categories:
            errors.append(f"missing required test category: {required}")
    return errors


def _file_is_safe(item: GeneratedTestFile, design_id: str) -> bool:
    scratch = Path("dummy_design_root") / design_id
    try:
        safe_relative_path(item.relative_path, scratch)
    except UnsafeDesignerPathError:
        return False
    if item.relative_path.endswith(".py"):
        try:
            ast.parse(item.content)
        except SyntaxError:
            return False
    return True
