"""SHA-256 helpers and final-package integrity verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

from engine.finalization.models import Manifest, ManifestArtifact


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_size(path: Path | str) -> int:
    return Path(path).stat().st_size


def build_manifest_artifacts(directory: Path, relative_paths: list[str]) -> list[ManifestArtifact]:
    artifacts: list[ManifestArtifact] = []
    for relative in relative_paths:
        path = directory / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing final artifact: {relative}")
        artifacts.append(
            ManifestArtifact(
                path=relative,
                sha256=sha256_file(path),
                size_bytes=file_size(path),
            )
        )
    return artifacts


def verify_package_hashes(
    directory: Path,
    expected: list[ManifestArtifact],
) -> list[str]:
    """Re-read files and compare hashes. Returns list of mismatch descriptions."""
    errors: list[str] = []
    for artifact in expected:
        path = directory / artifact.path
        if not path.is_file():
            errors.append(f"missing artifact: {artifact.path}")
            continue
        observed = sha256_file(path)
        if observed != artifact.sha256:
            errors.append(
                f"hash mismatch for {artifact.path}: expected={artifact.sha256} observed={observed}"
            )
        size = file_size(path)
        if size != artifact.size_bytes:
            errors.append(
                f"size mismatch for {artifact.path}: expected={artifact.size_bytes} observed={size}"
            )
    return errors


def verify_manifest(directory: Path, manifest: Manifest) -> list[str]:
    return verify_package_hashes(directory, list(manifest.artifacts))
