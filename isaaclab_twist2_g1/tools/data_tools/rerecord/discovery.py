"""Input NPZ discovery, filtering, backend auto-detection, and manifest helpers."""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import json
from pathlib import Path
import pickle
from typing import Sequence
import zipfile

import numpy as np

from .registry import (
    BACKENDS,
    detect_backend_from_npz,
    detect_backend_from_schema,
    resolve_env_config,
)


MANIFEST_FILENAME = "rerecord_manifest.jsonl"
DEFAULT_SUMMARY_FILENAME = "rerecord_conversion.log"


@dataclass
class RerecordJob:
    index: int
    backend: str
    source_root: Path
    source_file: Path
    output_root: Path
    output_dir: Path
    manifest_path: Path
    summary_path: Path
    task_name: str
    env_config: Path
    schema_version: str = ""


def read_npz_meta(path: Path) -> tuple[str, str]:
    """Return ``(schema_version, task_name)`` from an episode NPZ."""
    with np.load(path, allow_pickle=True) as data:
        schema = (
            str(np.asarray(data["schema_version"]).item())
            if "schema_version" in data
            else ""
        )
        task = str(np.asarray(data["task"]).item()) if "task" in data else ""
    return schema, task


def read_successful_sources(manifest_path: Path) -> set[str]:
    """Load resolved source paths already marked ``success`` in a manifest JSONL."""
    if not manifest_path.is_file():
        return set()
    sources: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("status") == "success" and payload.get("source"):
                sources.add(str(payload["source"]))
    return sources


def append_manifest(manifest_path: Path, payload: dict[str, object]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        handle.write("\n")


def _matches_any_pattern(path: Path, patterns: Sequence[str]) -> bool:
    text = str(path)
    name = path.name
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(text, pat) for pat in patterns)


def _ensure_output_outside_source(source_root: Path, output_root: Path) -> None:
    try:
        output_root.relative_to(source_root)
    except ValueError:
        return
    raise SystemExit(
        f"output_root must not be inside input_root:\n"
        f"  input_root={source_root}\n"
        f"  output_root={output_root}"
    )


def _iter_source_files(source_path: Path, *, exclude_multicam: bool) -> list[Path]:
    if source_path.is_file():
        return [source_path.resolve()]
    results: list[Path] = []
    for path in sorted(source_path.rglob("*.npz")):
        resolved = path.resolve()
        if exclude_multicam and any("_multicam_rerecord" in part for part in resolved.parts):
            continue
        results.append(resolved)
    return results


def discover_jobs(
    source_roots: Sequence[Path | str],
    *,
    backend: str = "auto",
    output_root_override: str = "",
    output_suffix: str = "_multicam_rerecord",
    env_config_yaml: str = "",
    include_patterns: Sequence[str] = (),
    exclude_patterns: Sequence[str] = (),
    exclude_multicam: bool = True,
    overwrite: bool = False,
    limit: int = 0,
    config_dir: Path | None = None,
) -> list[RerecordJob]:
    """Scan one or more source files/directories and return typed ``RerecordJob`` items."""
    if backend != "auto" and backend not in BACKENDS:
        raise ValueError(f"Unsupported backend: {backend}")

    jobs: list[RerecordJob] = []
    completed_cache: dict[Path, set[str]] = {}

    for raw_root in source_roots:
        source_path = Path(raw_root).expanduser().resolve()
        if not source_path.exists():
            raise SystemExit(f"Source path not found: {source_path}")

        source_root = source_path.parent if source_path.is_file() else source_path
        if output_root_override:
            output_root = Path(output_root_override).expanduser().resolve()
        else:
            output_root = (source_root.parent / f"{source_root.name}{output_suffix}").resolve()
        if source_path.is_dir():
            _ensure_output_outside_source(source_root, output_root)

        manifest_path = output_root / MANIFEST_FILENAME
        summary_path = output_root / DEFAULT_SUMMARY_FILENAME
        if manifest_path not in completed_cache:
            completed_cache[manifest_path] = (
                set() if overwrite else read_successful_sources(manifest_path)
            )
        completed_sources = completed_cache[manifest_path]

        for source_file in _iter_source_files(source_path, exclude_multicam=exclude_multicam):
            if source_file.name.endswith("_temp.npz"):
                print(f"[skip] ignoring temporary source file: {source_file}")
                continue
            if include_patterns and not _matches_any_pattern(source_file, include_patterns):
                continue
            if exclude_patterns and _matches_any_pattern(source_file, exclude_patterns):
                continue
            if not overwrite and str(source_file) in completed_sources:
                continue

            try:
                schema_version, task_name = read_npz_meta(source_file)
            except (
                zipfile.BadZipFile,
                pickle.UnpicklingError,
                OSError,
                EOFError,
                ValueError,
                KeyError,
            ) as exc:
                print(f"[skip] unreadable source npz: {source_file} ({exc})")
                continue

            if not task_name:
                print(f"[skip] missing task name in source npz: {source_file}")
                continue

            if backend == "auto":
                job_backend = detect_backend_from_schema(schema_version)
                if job_backend is None:
                    try:
                        job_backend = detect_backend_from_npz(source_file)
                    except ValueError as exc:
                        print(f"[skip] {exc}")
                        continue
            else:
                spec = BACKENDS[backend]
                if schema_version and schema_version not in spec.source_schemas:
                    continue
                job_backend = backend

            env_config = resolve_env_config(
                task_name,
                job_backend,
                config_dir=config_dir,
                explicit_yaml=env_config_yaml,
            )
            rel_parent = source_file.relative_to(source_root).parent
            output_dir = (output_root / rel_parent).resolve()

            jobs.append(
                RerecordJob(
                    index=len(jobs) + 1,
                    backend=job_backend,
                    source_root=source_root,
                    source_file=source_file,
                    output_root=output_root,
                    output_dir=output_dir,
                    manifest_path=manifest_path,
                    summary_path=summary_path,
                    task_name=task_name,
                    env_config=env_config,
                    schema_version=schema_version,
                )
            )
            if limit > 0 and len(jobs) >= limit:
                return jobs

    return jobs
