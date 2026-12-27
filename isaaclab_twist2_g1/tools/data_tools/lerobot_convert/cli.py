"""Unified CLI for converting HumanoidArena NPZ recordings to LeRobot refpose_v3_1."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .converter import convert_subset, is_subset_complete
from .specs import (
    BACKENDS,
    TASK_INSTRUCTIONS,
    canonical_task_name,
    parse_camera_list,
)

_ISAACLAB_ROOT = Path(__file__).resolve().parents[3]
_REPO_ROOT = _ISAACLAB_ROOT.parent


def _ensure_import_paths() -> None:
    for path in (
        _REPO_ROOT / "lerobot" / "src",
        _ISAACLAB_ROOT,
        _ISAACLAB_ROOT / "tools" / "data_tools",
    ):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


@dataclass(frozen=True)
class SubsetJob:
    task: str
    backend: str
    input_dir: Path
    output_dir: Path
    instruction: str
    npz_count: int


def _count_npz(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for p in root.rglob("*.npz") if p.is_file())


def _parse_csv(raw: str | None) -> set[str] | None:
    if raw is None or not raw.strip():
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def discover_subsets(
    input_root: Path,
    output_root: Path,
    *,
    tasks_filter: set[str] | None = None,
    backends_filter: tuple[str, ...] = BACKENDS,
) -> list[SubsetJob]:
    """Discover <task>/<backend> NPZ subsets under input_root."""
    norm_tasks: set[str] | None = None
    if tasks_filter is not None:
        norm_tasks = {canonical_task_name(t) for t in tasks_filter} | set(tasks_filter)

    jobs: list[SubsetJob] = []
    for task_dir in sorted(p for p in input_root.iterdir() if p.is_dir()):
        raw_task = task_dir.name
        if not raw_task.startswith(("HOI_", "HSI_")):
            continue
        task = canonical_task_name(raw_task)
        if norm_tasks is not None and raw_task not in norm_tasks and task not in norm_tasks:
            continue
        if task not in TASK_INSTRUCTIONS:
            raise KeyError(f"No instruction configured for task {task!r} (from {task_dir})")
        for backend in backends_filter:
            src_dir = task_dir / backend
            count = _count_npz(src_dir)
            if count == 0:
                continue
            out_dir = output_root / task / f"{backend}_refpose_v3_1"
            jobs.append(
                SubsetJob(
                    task=task,
                    backend=backend,
                    input_dir=src_dir,
                    output_dir=out_dir,
                    instruction=TASK_INSTRUCTIONS[task],
                    npz_count=count,
                )
            )
    return jobs


def _validate_against_summary(summary_path: Path, jobs: list[SubsetJob], *, filtered: bool) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_by_subset = {str(k): int(v["count"]) for k, v in (summary.get("subsets") or {}).items()}
    actual_by_subset = {f"{j.task}/{j.backend}": j.npz_count for j in jobs}

    if not filtered:
        expected_total = int(summary["total_episodes"])
        actual_total = sum(j.npz_count for j in jobs)
        if set(expected_by_subset) != set(actual_by_subset):
            raise SystemExit(
                f"Subset mismatch vs {summary_path}: "
                f"only_in_summary={sorted(set(expected_by_subset) - set(actual_by_subset))}, "
                f"only_on_disk={sorted(set(actual_by_subset) - set(expected_by_subset))}"
            )
        if actual_total != expected_total:
            raise SystemExit(f"Incomplete input root: {actual_total}/{expected_total} episodes")

    for key, count in actual_by_subset.items():
        if key in expected_by_subset and count != expected_by_subset[key]:
            raise SystemExit(
                f"Subset count mismatch for {key}: {count} != {expected_by_subset[key]} ({summary_path})"
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Convert HumanoidArena NPZ recordings (sonic / twist2 / mimic_lite) "
            "into LeRobot refpose_v3_1 datasets."
        )
    )
    # Batch mode
    p.add_argument("--input-root", type=Path, help="batch mode: root containing HOI_*/HSI_* task dirs")
    p.add_argument("--output-root", type=Path, help="batch mode: output root for <task>/<backend>_refpose_v3_1")
    p.add_argument("--tasks", help="batch mode: comma-separated task names or aliases to include")
    p.add_argument(
        "--backends",
        default=",".join(BACKENDS),
        help=f"batch mode: comma-separated backends (default: {','.join(BACKENDS)})",
    )
    p.add_argument("--summary-json", type=Path, help="optional completeness summary JSON to validate against")
    p.add_argument("--jobs", type=int, default=1, help="batch mode: concurrent subset workers (default: 1)")

    # Single-subset mode
    p.add_argument("--input-dir", type=Path, help="single mode: directory of NPZ files for one subset")
    p.add_argument("--output-dir", type=Path, help="single mode: target LeRobot dataset directory")
    p.add_argument("--backend", choices=BACKENDS, help="single mode: recording backend")
    p.add_argument("--instruction", help="single mode: task instruction string (auto-inferred if omitted)")
    p.add_argument("--repo-id", help="single mode: LeRobot repo_id metadata")
    p.add_argument("--limit", type=int, default=None, help="single mode: convert only first N episodes")

    # Shared options
    p.add_argument(
        "--cameras",
        default="front",
        help="comma-separated cameras (front, left_wrist, right_wrist; default: front)",
    )
    p.add_argument("--fps", type=int, default=None, help="override inferred fps (default: auto/50)")
    p.add_argument("--vcodec", default="libsvtav1", help="LeRobot video codec (default: libsvtav1)")
    p.add_argument("--use-images", action="store_true", help="store PNG images in parquet instead of videos")
    p.add_argument("--allow-missing-video-frames", action="store_true", help="do not require 0..N-1 video alignment")
    p.add_argument("--no-gripper-stats", action="store_true", help="skip binary hand stats normalization")
    p.add_argument("--dataset-version", help="optional dataset_version tag written into meta/info.json")
    p.add_argument("--overwrite", action="store_true", help="replace existing output dataset directories")
    p.add_argument("--list", action="store_true", help="list discovered subsets and exit")
    p.add_argument("--dry-run", action="store_true", help="validate sources without writing output")
    return p


def _resolve_single_instruction(input_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in (input_dir.parent.name, input_dir.name):
        canonical = canonical_task_name(candidate)
        if canonical in TASK_INSTRUCTIONS:
            return TASK_INSTRUCTIONS[canonical]
    return input_dir.parent.name or input_dir.name


def _run_batch(args: argparse.Namespace, cameras: tuple[str, ...]) -> int:
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not input_root.is_dir():
        raise SystemExit(f"Input root does not exist: {input_root}")

    backends_raw = _parse_csv(args.backends) or set(BACKENDS)
    invalid_backends = sorted(backends_raw - set(BACKENDS))
    if invalid_backends:
        raise SystemExit(f"Unknown backend(s): {', '.join(invalid_backends)}")
    backends_filter = tuple(b for b in BACKENDS if b in backends_raw)

    tasks_filter = _parse_csv(args.tasks)
    jobs = discover_subsets(
        input_root,
        output_root,
        tasks_filter=tasks_filter,
        backends_filter=backends_filter,
    )
    if not jobs:
        raise SystemExit(f"No matching subsets found under {input_root}")

    if args.list:
        expected_by_subset: dict[str, int] = {}
        expected_total: int | None = None
        if args.summary_json and args.summary_json.is_file():
            summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
            expected_total = int(summary["total_episodes"])
            expected_by_subset = {str(k): int(v["count"]) for k, v in (summary.get("subsets") or {}).items()}
        for job in jobs:
            key = f"{job.task}/{job.backend}"
            exp = expected_by_subset.get(key)
            suffix = f" expected={exp}" if exp is not None else ""
            print(f"{key}: count={job.npz_count}{suffix}")
        total = sum(j.npz_count for j in jobs)
        if expected_total is not None:
            print(f"TOTAL: {len(jobs)} subsets, {total}/{expected_total} episodes")
        else:
            print(f"TOTAL: {len(jobs)} subsets, {total} episodes")
        return 0

    if args.summary_json:
        filtered = tasks_filter is not None or len(backends_filter) != len(BACKENDS)
        _validate_against_summary(args.summary_json.expanduser().resolve(), jobs, filtered=filtered)
        logging.info("Completeness check OK against %s (%d subsets)", args.summary_json, len(jobs))

    if args.jobs > 1 and len(jobs) > 1 and not args.dry_run:
        pending: list[SubsetJob] = []
        skipped = 0
        for job in jobs:
            if job.output_dir.exists() and not args.overwrite:
                if is_subset_complete(job.output_dir, expected_episodes=job.npz_count, cameras=cameras):
                    logging.info("SKIP complete dataset already present: %s", job.output_dir)
                    skipped += 1
                    continue
                raise FileExistsError(
                    f"{job.output_dir} exists but is not a complete expected dataset; pass --overwrite to replace it"
                )
            pending.append(job)

        logging.info(
            "Parallel plan: jobs=%d, pending=%d, skipped=%d, cameras=%s, output_root=%s",
            args.jobs, len(pending), skipped, list(cameras), output_root,
        )
        entrypoint = str(_ISAACLAB_ROOT / "tools" / "data_tools" / "convert_to_lerobot.py")
        shared_flags: list[str] = ["--cameras", ",".join(cameras), "--vcodec", args.vcodec]
        if args.fps is not None:
            shared_flags.extend(["--fps", str(args.fps)])
        if args.use_images:
            shared_flags.append("--use-images")
        if args.allow_missing_video_frames:
            shared_flags.append("--allow-missing-video-frames")
        if args.no_gripper_stats:
            shared_flags.append("--no-gripper-stats")
        if args.dataset_version:
            shared_flags.extend(["--dataset-version", args.dataset_version])
        if args.overwrite:
            shared_flags.append("--overwrite")

        def _worker(job: SubsetJob) -> tuple[SubsetJob, int]:
            cmd = [
                sys.executable,
                "-u",
                entrypoint,
                "--input-dir", str(job.input_dir),
                "--output-dir", str(job.output_dir),
                "--backend", job.backend,
                "--instruction", job.instruction,
                "--repo-id", f"local/{job.task}_{job.backend}_refpose_v3_1",
                *shared_flags,
            ]
            logging.info("START %s/%s", job.task, job.backend)
            proc = subprocess.run(cmd, check=False)
            logging.info("FINISH %s/%s rc=%d", job.task, job.backend, proc.returncode)
            return job, proc.returncode

        succeeded = 0
        failed: list[tuple[SubsetJob, int]] = []
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for job, rc in pool.map(_worker, pending):
                    if rc == 0:
                        succeeded += 1
                    else:
                        failed.append((job, rc))

        logging.info(
            "Done. Output root: %s (succeeded=%d failed=%d skipped=%d)",
            output_root, succeeded, len(failed), skipped,
        )
        if failed:
            detail = ", ".join(f"{j.task}/{j.backend}(rc={rc})" for j, rc in failed)
            logging.error("Failed subsets: %s", detail)
            return 1
        return 0

    for job in jobs:
        convert_subset(
            input_dir=job.input_dir,
            output_dir=job.output_dir,
            backend=job.backend,
            instruction=job.instruction,
            cameras=cameras,
            repo_id=f"local/{job.task}_{job.backend}_refpose_v3_1",
            fps=args.fps,
            vcodec=args.vcodec,
            use_videos=not args.use_images,
            strict_video_frames=not args.allow_missing_video_frames,
            fix_gripper_stats=not args.no_gripper_stats,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            dataset_version=args.dataset_version,
        )
    logging.info("Done. Output root: %s", output_root)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")

    _ensure_import_paths()
    cameras = parse_camera_list(args.cameras)

    batch_mode = args.input_root is not None or args.output_root is not None
    single_mode = args.input_dir is not None or args.output_dir is not None
    if batch_mode and single_mode:
        raise SystemExit("Use either batch mode (--input-root/--output-root) or single mode (--input-dir/--output-dir)")
    if not batch_mode and not single_mode:
        raise SystemExit("Provide either --input-root/--output-root or --input-dir/--output-dir")

    if batch_mode:
        if args.input_root is None or args.output_root is None:
            raise SystemExit("Batch mode requires both --input-root and --output-root")
        return _run_batch(args, cameras)

    if args.input_dir is None or args.output_dir is None or args.backend is None:
        raise SystemExit("Single mode requires --input-dir, --output-dir, and --backend")

    instruction = _resolve_single_instruction(args.input_dir.expanduser().resolve(), args.instruction)
    if args.list:
        count = _count_npz(args.input_dir.expanduser().resolve())
        print(f"{args.input_dir}: backend={args.backend} count={count} instruction={instruction!r}")
        return 0

    convert_subset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        backend=args.backend,
        instruction=instruction,
        cameras=cameras,
        repo_id=args.repo_id,
        fps=args.fps,
        vcodec=args.vcodec,
        use_videos=not args.use_images,
        strict_video_frames=not args.allow_missing_video_frames,
        fix_gripper_stats=not args.no_gripper_stats,
        overwrite=args.overwrite,
        limit=args.limit,
        dry_run=args.dry_run,
        dataset_version=args.dataset_version,
    )
    return 0
