"""Realism distance between profile feature vectors (deterministic)."""

from __future__ import annotations

from engine.measured.models import ProfileFeatures, RealismComponent, RealismScore

_EPS = 1e-12

# Weights for included scalar components. Histogram uses its own weight.
_SCALAR_WEIGHTS: dict[str, float] = {
    "max_total_mw": 1.0,
    "mean_total_mw": 1.0,
    "load_factor": 1.0,
    "p95_abs_ramp_mw_per_min": 1.0,
    "pue_proxy": 0.75,
}
_ABSOLUTE_MW_COMPONENTS = frozenset({"max_total_mw", "mean_total_mw"})
_HISTOGRAM_WEIGHT = 1.0


def realism_distance(
    candidate: ProfileFeatures,
    reference: ProfileFeatures,
    *,
    reference_role: str = "holdout",
    candidate_label: str | None = None,
    exclude_absolute_mw: bool = False,
    exclude_pue: bool = False,
    candidate_capacity_mw: float | None = None,
    reference_capacity_mw: float | None = None,
) -> RealismScore:
    """Lower is better. Relative errors + L1 histogram distance, renormalized.

    When capacities are provided, ramp components are compared as
    (ramp / capacity) so different site scales are not forced to Frontier MW/min.
    """
    components: list[RealismComponent] = []
    notes: list[str] = []

    for name, weight in _SCALAR_WEIGHTS.items():
        cand = getattr(candidate, name)
        ref = getattr(reference, name)
        if exclude_absolute_mw and name in _ABSOLUTE_MW_COMPONENTS:
            components.append(
                RealismComponent(
                    name=name, weight=weight, relative_error=None, included=False
                )
            )
            notes.append(f"skipped {name}: absolute MW excluded (scale-aware mode)")
            continue
        if exclude_pue and name == "pue_proxy":
            components.append(
                RealismComponent(
                    name=name, weight=weight, relative_error=None, included=False
                )
            )
            notes.append("skipped pue_proxy: PUE comes from the user spec, not Frontier")
            continue
        if cand is None or ref is None:
            components.append(
                RealismComponent(
                    name=name, weight=weight, relative_error=None, included=False
                )
            )
            notes.append(f"skipped {name}: missing on candidate or reference")
            continue
        if (
            name == "p95_abs_ramp_mw_per_min"
            and candidate_capacity_mw
            and reference_capacity_mw
            and candidate_capacity_mw > 0
            and reference_capacity_mw > 0
        ):
            cand_n = float(cand) / float(candidate_capacity_mw)
            ref_n = float(ref) / float(reference_capacity_mw)
            rel = _relative_error(cand_n, ref_n)
            notes.append("ramp compared as fraction of site capacity")
        else:
            rel = _relative_error(float(cand), float(ref))
        components.append(
            RealismComponent(name=name, weight=weight, relative_error=rel, included=True)
        )

    hist_err = _histogram_l1(
        candidate.normalized_power_histogram,
        reference.normalized_power_histogram,
    )
    if hist_err is None:
        components.append(
            RealismComponent(
                name="normalized_power_histogram",
                weight=_HISTOGRAM_WEIGHT,
                relative_error=None,
                included=False,
            )
        )
        notes.append("skipped normalized_power_histogram: empty or mismatched bins")
    else:
        components.append(
            RealismComponent(
                name="normalized_power_histogram",
                weight=_HISTOGRAM_WEIGHT,
                relative_error=hist_err,
                included=True,
            )
        )

    included = [c for c in components if c.included and c.relative_error is not None]
    weight_sum = sum(c.weight for c in included)
    if weight_sum <= _EPS:
        return RealismScore(
            realism_distance=float("inf"),
            components=components,
            reference_role=reference_role,
            candidate_label=candidate_label,
            notes=notes + ["no comparable feature components"],
        )

    distance = sum(c.weight * float(c.relative_error) for c in included) / weight_sum
    return RealismScore(
        realism_distance=float(distance),
        components=components,
        reference_role=reference_role,
        candidate_label=candidate_label,
        notes=notes,
    )


def _relative_error(candidate: float, reference: float) -> float:
    denom = max(abs(reference), _EPS)
    return abs(candidate - reference) / denom


def _histogram_l1(candidate: list[float], reference: list[float]) -> float | None:
    if not candidate or not reference or len(candidate) != len(reference):
        return None
    # Histograms are probability vectors; L1 is in [0, 2]. Scale to [0, 1].
    raw = sum(abs(float(a) - float(b)) for a, b in zip(candidate, reference, strict=True))
    return float(min(1.0, raw / 2.0))
