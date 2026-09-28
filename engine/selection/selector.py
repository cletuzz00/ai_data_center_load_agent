"""CandidateSelector: deterministic eligibility then lexicographic comparison.

Does not ask an LLM which candidate it likes. Does not mutate candidate sources.
Does not package final_load_generator.py (Summarizer/Finalizer responsibility).
"""

from __future__ import annotations

from pathlib import Path

from engine.optimization.models import OptimizationResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.selection.comparison import (
    build_comparison_record,
    explain_selection,
    pick_diagnostic_candidate,
    select_best,
)
from engine.selection.eligibility import check_result_integrity, evaluate_eligibility
from engine.selection.models import (
    POLICY_VERSION,
    SelectedCandidate,
    SelectionPolicy,
    SelectionResult,
)
from engine.selection.policy import load_selection_policy, policy_hash
from engine.selection.reporting import build_selection_report
from engine.selection.storage import (
    EVENT_CANDIDATE_ELIGIBILITY_CHECKED,
    EVENT_CANDIDATE_SELECTED,
    EVENT_CANDIDATES_COMPARED,
    EVENT_NO_ELIGIBLE_CANDIDATE,
    EVENT_SELECTION_COMPLETED,
    EVENT_SELECTION_FAILED,
    EVENT_SELECTION_STARTED,
    SelectionHistory,
    next_selection_id,
    resolve_candidate_path,
    write_selection_result,
)


class CandidateSelector:
    """Filter → compare → select. Never generates or re-evaluates candidates."""

    def __init__(
        self,
        runs_dir: str | Path | None = "runs",
        *,
        policy_path: Path | str | None = None,
        persist: bool = True,
    ) -> None:
        self.runs_dir = None if runs_dir is None else str(runs_dir)
        self.policy_path = policy_path
        self.persist = persist and self.runs_dir is not None

    def select(
        self,
        optimization_result: OptimizationResult,
        spec: DataCenterSpec | None = None,
        policy: SelectionPolicy | None = None,
    ) -> SelectionResult:
        cfg = policy or load_selection_policy(self.policy_path)
        p_hash = policy_hash(cfg)
        selection_id = (
            next_selection_id(self.runs_dir, optimization_result.run_id)
            if self.persist and self.runs_dir is not None
            else f"selection_{utc_now().replace(':', '').replace('+', '_')}"
        )
        history = (
            SelectionHistory(self.runs_dir, optimization_result.run_id, selection_id)
            if self.persist and self.runs_dir is not None
            else None
        )
        if history is not None:
            history.append(
                EVENT_SELECTION_STARTED,
                {
                    "optimization_id": optimization_result.optimization_id,
                    "policy_version": POLICY_VERSION,
                    "policy_hash": p_hash,
                    "evaluation_count": len(optimization_result.evaluations),
                },
            )

        fatal = check_result_integrity(optimization_result, spec)
        if fatal is not None:
            result = SelectionResult(
                run_id=optimization_result.run_id,
                selection_id=selection_id,
                optimization_id=optimization_result.optimization_id,
                status="selection_error",
                spec_hash=optimization_result.spec_hash,
                selection_reason=fatal,
                policy_version=POLICY_VERSION,
                policy_hash=p_hash,
                policy=cfg,
                error_reason=fatal,
                created_at=utc_now(),
            )
            self._persist(result, history, EVENT_SELECTION_FAILED)
            return result

        eligibility = [
            evaluate_eligibility(
                evaluation,
                optimization_result,
                cfg,
                runs_dir=self.runs_dir,
            )
            for evaluation in optimization_result.evaluations
        ]
        if history is not None:
            history.append(
                EVENT_CANDIDATE_ELIGIBILITY_CHECKED,
                {
                    "eligible_ids": [e.candidate_id for e in eligibility if e.eligible],
                    "excluded": [
                        {
                            "candidate_id": e.candidate_id,
                            "reasons": e.exclusion_reasons,
                        }
                        for e in eligibility
                        if not e.eligible
                    ],
                },
            )

        records = [
            build_comparison_record(evaluation, elig)
            for evaluation, elig in zip(
                optimization_result.evaluations, eligibility, strict=True
            )
        ]
        if history is not None:
            history.append(
                EVENT_CANDIDATES_COMPARED,
                {
                    "candidate_ids": [r.candidate_id for r in records],
                    "eligible_count": sum(1 for r in records if r.eligible),
                },
            )

        diagnostic = pick_diagnostic_candidate(records, eligibility)
        winner = select_best(records, cfg)

        if winner is None:
            reason = (
                "no eligible candidate passed the required hard gates; "
                "invalid candidates were not selected"
            )
            result = SelectionResult(
                run_id=optimization_result.run_id,
                selection_id=selection_id,
                optimization_id=optimization_result.optimization_id,
                status="no_eligible_candidate",
                spec_hash=optimization_result.spec_hash,
                eligibility_results=eligibility,
                comparison_records=records,
                best_diagnostic_candidate_id=diagnostic,
                selection_reason=reason,
                policy_version=POLICY_VERSION,
                policy_hash=p_hash,
                policy=cfg,
                created_at=utc_now(),
            )
            if history is not None:
                history.append(
                    EVENT_NO_ELIGIBLE_CANDIDATE,
                    {"best_diagnostic_candidate_id": diagnostic},
                )
            self._persist(result, history, EVENT_SELECTION_COMPLETED)
            return result

        path = resolve_candidate_path(
            self.runs_dir,
            optimization_result.run_id,
            winner.candidate_id,
            baseline_generation_id=optimization_result.baseline_generation_id,
        )
        reason = explain_selection(winner, records, cfg)
        selected = SelectedCandidate(
            candidate_id=winner.candidate_id,
            candidate_hash=winner.candidate_hash,
            evaluation_id=winner.evaluation_id,
            candidate_path=path,
        )
        result = SelectionResult(
            run_id=optimization_result.run_id,
            selection_id=selection_id,
            optimization_id=optimization_result.optimization_id,
            status="selected",
            spec_hash=optimization_result.spec_hash,
            selected_candidate_id=winner.candidate_id,
            selected_candidate_hash=winner.candidate_hash,
            selected_evaluation_id=winner.evaluation_id,
            selected_candidate_path=path,
            selected_candidate=selected,
            best_diagnostic_candidate_id=diagnostic,
            eligibility_results=eligibility,
            comparison_records=records,
            selection_reason=reason,
            policy_version=POLICY_VERSION,
            policy_hash=p_hash,
            policy=cfg,
            created_at=utc_now(),
        )
        if history is not None:
            history.append(
                EVENT_CANDIDATE_SELECTED,
                {
                    "candidate_id": winner.candidate_id,
                    "candidate_hash": winner.candidate_hash,
                    "evaluation_id": winner.evaluation_id,
                    "electrical_score": winner.electrical_score,
                },
            )
        self._persist(result, history, EVENT_SELECTION_COMPLETED)
        return result

    def _persist(
        self,
        result: SelectionResult,
        history: SelectionHistory | None,
        final_event: str,
    ) -> None:
        if not self.persist or self.runs_dir is None:
            return
        report = build_selection_report(result)
        write_selection_result(self.runs_dir, result, report_markdown=report)
        if history is not None:
            history.append(
                final_event,
                {
                    "status": result.status,
                    "selected_candidate_id": result.selected_candidate_id,
                    "policy_hash": result.policy_hash,
                },
            )
