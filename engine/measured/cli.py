"""CLI for measured-data summarize and score (deterministic, no LLM)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.measured.distance import realism_distance
from engine.measured.features import extract_features
from engine.measured.loader import load_manifest, load_measured_profile, resolve_dataset_path
from engine.measured.resample import align_candidate_for_scoring, resolve_score_timestep
from engine.measured.split import chronological_split
from shared.paths import repo_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m engine.measured",
        description="Summarize Frontier/canonical measured datasets or score a profile",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    summarize = sub.add_parser("summarize", help="Print train/holdout feature summaries")
    summarize.add_argument("--dataset", required=True, type=Path)
    summarize.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/frontier/manifest.yaml"),
    )
    summarize.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path (default: outputs/measured/<dataset_id>_summary.json)",
    )
    summarize.add_argument("--verify-hash", action="store_true")

    score = sub.add_parser("score", help="Score a generated profile against train or holdout")
    score.add_argument("--dataset", required=True, type=Path)
    score.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/frontier/manifest.yaml"),
    )
    score.add_argument("--profile", required=True, type=Path, help="Generated load_profile.csv")
    score.add_argument(
        "--against",
        choices=("holdout", "train"),
        default="holdout",
    )
    score.add_argument("--output", type=Path, default=None)
    score.add_argument("--verify-hash", action="store_true")

    derive = sub.add_parser(
        "derive-spec",
        help="Refresh train_derived fields in Frontier reference_spec.yaml",
    )
    derive.add_argument("--dataset", required=True, type=Path)
    derive.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/frontier/manifest.yaml"),
    )
    derive.add_argument(
        "--reference",
        type=Path,
        default=Path("datasets/frontier/reference_spec.yaml"),
    )
    derive.add_argument("--verify-hash", action="store_true")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = repo_root()
    manifest_path = args.manifest if args.manifest.is_file() else root / args.manifest
    manifest = load_manifest(manifest_path)
    dataset_path = resolve_dataset_path(args.dataset, base=root)
    measured = load_measured_profile(
        dataset_path, manifest=manifest, verify_hash=args.verify_hash
    )
    split = chronological_split(measured, manifest=manifest)
    train_features = extract_features(split.train)
    holdout_features = extract_features(split.holdout)

    if args.command == "summarize":
        payload = {
            "dataset_id": manifest.dataset_id,
            "source_csv": str(dataset_path),
            "train_end_exclusive": manifest.split.train_end_exclusive,
            "train_rows": int(len(split.train)),
            "holdout_rows": int(len(split.holdout)),
            "train_features": train_features.model_dump(mode="json"),
            "holdout_features": holdout_features.model_dump(mode="json"),
        }
        out = args.output or (root / "outputs" / "measured" / f"{manifest.dataset_id}_summary.json")
        _write_json(out, payload)
        print(f"dataset_id={manifest.dataset_id}")
        print(f"train_rows={payload['train_rows']} holdout_rows={payload['holdout_rows']}")
        print(
            f"train_peak_mw={train_features.max_total_mw:.4f} "
            f"holdout_peak_mw={holdout_features.max_total_mw:.4f}"
        )
        print(f"wrote={out}")
        return 0

    if args.command == "score":
        profile_path = args.profile if args.profile.is_file() else root / args.profile
        profile = load_measured_profile(profile_path, format="canonical_v1")
        reference_frame = split.holdout if args.against == "holdout" else split.train
        reference = holdout_features if args.against == "holdout" else train_features
        score_timestep = resolve_score_timestep(
            reference_frame,
            manifest_timestep_seconds=manifest.timestep_seconds,
        )
        aligned_profile, align_meta = align_candidate_for_scoring(
            profile, score_timestep
        )
        candidate_features = extract_features(aligned_profile)
        score = realism_distance(
            candidate_features,
            reference,
            reference_role=args.against,
            candidate_label=str(profile_path),
        )
        payload = {
            "dataset_id": manifest.dataset_id,
            "against": args.against,
            "profile": str(profile_path),
            "alignment": align_meta,
            "realism_score": score.model_dump(mode="json"),
            "candidate_features": candidate_features.model_dump(mode="json"),
            "reference_features": reference.model_dump(mode="json"),
        }
        out = args.output or (
            root / "outputs" / "measured" / f"{manifest.dataset_id}_score_{args.against}.json"
        )
        _write_json(out, payload)
        print(f"against={args.against}")
        print(
            f"align_action={align_meta['align_action']} "
            f"score_timestep_seconds={align_meta['score_timestep_seconds']}"
        )
        print(f"realism_distance={score.realism_distance:.6f}")
        print(f"wrote={out}")
        return 0

    if args.command == "derive-spec":
        from engine.measured.validator import derive_train_fields

        dataset_path = resolve_dataset_path(args.dataset, base=root)
        manifest_path = args.manifest if args.manifest.is_file() else root / args.manifest
        ref_path = args.reference if args.reference.is_file() else root / args.reference
        derived = derive_train_fields(
            dataset_path, load_manifest(manifest_path), reference_path=ref_path
        )
        print(f"wrote train_derived into {ref_path}")
        print(json.dumps(derived, indent=2, sort_keys=True))
        return 0

    raise RuntimeError(f"unknown command: {args.command}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
