#!/usr/bin/env python
"""Map affected v3.2 LeRobot episodes back to their raw recordings.

The three refreshed tasks in v3.2 were replaced by "multicam rerecord"
episodes.  During that replays the human reference pose fields were lost, so
the refpose v3.1 action built from them degenerates.  Rebuilding the action
needs the original source recording of the same trajectory (it still has the
human reference fields).

This script produces that mapping for the 10 affected subsets.  For every
LeRobot episode it records:

  * the rerecord npz in the v3.2 raw tree (the converter's input order is the
    sorted npz order, so the index in the sorted list is the episode index)
  * the original source recording, if one can be found
  * whether the two carry the same robot state trajectory

The mapping is intentionally independent from the action itself: a state
digest (qpos, qvel, root orientation, root position) is the identity of a
trajectory, so a byte-identical digest proves the rerecord is a replay of
that source.

Outputs (under --out-dir):
  episode_map.jsonl     one record per affected episode
  episode_map_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(
    "/media/dreams/943563f1-1c18-432d-b58a-f051796d4686/home/dreams/"
    "Users/lihanchen"
)
STAGING = B / "v32_staging"
DATASET_ROOT = STAGING / "dataset_v3_2"
NEW3_RAW = B / "arena_release" / "raw"
NAS_ROOT = Path("/mnt/nas/数据集/HumanoidArena")
RECORDING_DATA = Path(
    "/home/dreams/Users/taowen/HumanoidArena/isaaclab_twist2_g1/recording_data"
)

AFFECTED_SUBSETS = (
    "HOI_double_desk/sonic",
    "HOI_double_desk/mimic_lite",
    "HOI_football/sonic",
    "HOI_football/mimic_lite",
    "HSI_open_door/sonic",
    "HSI_open_door/mimic_lite",
    "HOI_pp_box/mimic_lite",
    "HSI_sit_sofa/mimic_lite",
    "HSI_vision_navi/mimic_lite",
    "HSI_boxing/mimic_lite",
)

# The four reconverted mimic_lite subsets were converted from the NAS pools.
NAS_MIMIC_TASKS = ("HOI_pp_box", "HSI_sit_sofa", "HSI_vision_navi", "HSI_boxing")

STATE_KEYS = (
    "robot_qpos_before_decimation",
    "robot_qvel_before_decimation",
    "robot_root_orientation",
    "robot_root_position",
)


def dataset_dir(subset: str) -> Path:
    task, backend = subset.split("/")
    return DATASET_ROOT / task / f"{backend}_refpose_v3_1"


def input_root(subset: str) -> Path:
    task, backend = subset.split("/")
    if backend == "sonic" or task not in NAS_MIMIC_TASKS:
        return NEW3_RAW / task / f"{backend}_multicam_rerecord"
    return NAS_ROOT / task / f"{backend}_multicam_rerecord"


def read_episode_lengths(subset: str) -> list[int]:
    meta_dir = dataset_dir(subset) / "meta" / "episodes"
    tables = [pd.read_parquet(p) for p in sorted(meta_dir.rglob("*.parquet"))]
    if not tables:
        raise FileNotFoundError(f"no episode metadata under {meta_dir}")
    df = pd.concat(tables).sort_values("episode_index")
    if df["episode_index"].tolist() != list(range(len(df))):
        raise ValueError(f"{subset}: episode_index is not 0..N-1")
    return df["length"].astype(int).tolist()


def sorted_npz(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.npz") if p.is_file())


def state_digest(npz_path: Path) -> str:
    with np.load(npz_path, allow_pickle=True) as data:
        digest = hashlib.sha1()
        for key in STATE_KEYS:
            arr = np.ascontiguousarray(data[key])
            digest.update(str(arr.shape).encode())
            digest.update(str(arr.dtype).encode())
            digest.update(arr.tobytes())
    return digest.hexdigest()


def candidate_source_dirs() -> list[Path]:
    """Every mimic_lite / sonic recording directory that is not a rerecord."""
    roots = (B / "HumanoidArena", NAS_ROOT, RECORDING_DATA, B / "ms_backup",
             STAGING / "raw_v3_2")
    dirs: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for name in ("mimic_lite", "sonic"):
            for path in root.glob(f"**/{name}"):
                if path.is_dir() and "rerecord" not in path.as_posix():
                    dirs.add(path)
    return sorted(dirs)


def sonic_manifest_lookup(task: str) -> dict[str, Path]:
    """rerecord basename -> source path from the sonic rerecord manifest."""
    manifest = (B / "HumanoidArena" / task / "sonic_multicam_rerecord"
                / "rerecord_manifest.jsonl")
    if not manifest.is_file():
        print(f"[warn] no sonic manifest: {manifest}")
        return {}
    by_basename: dict[str, Path] = {}
    source_root = B / "HumanoidArena" / task / "sonic"
    source_index = {p.name: p for p in source_root.rglob("*.npz")}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") != "success":
            continue
        rerec = Path(rec["rerecorded_npz"]).name
        src = source_index.get(Path(rec["source"]).name)
        if src is None:
            # manifest paths may predate the move into operator subdirectories
            src = next((p for p in source_root.rglob(Path(rec["source"]).name)), None)
        if src is not None:
            by_basename[rerec] = src
    return by_basename


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=STAGING / "v32_action_fix" / "manifests")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- candidate source pool -> state digest ------------------------
    src_dirs = candidate_source_dirs()
    print(f"{len(src_dirs)} candidate source dirs")
    digest_to_source: dict[str, Path] = {}
    for i, d in enumerate(src_dirs):
        files = sorted_npz(d)
        print(f"[{i + 1}/{len(src_dirs)}] {d} ({len(files)} npz)")
        for p in files:
            try:
                digest_to_source.setdefault(state_digest(p), p)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"  [warn] cannot digest {p}: {exc}")

    print(f"source digests: {len(digest_to_source)}")

    # ---- map each affected episode -------------------------------------
    records: list[dict] = []
    summary: dict = {"subsets": {}, "total_episodes": 0, "total_frames": 0}
    for subset in AFFECTED_SUBSETS:
        task, backend = subset.split("/")
        npz_paths = sorted_npz(input_root(subset))
        lengths = read_episode_lengths(subset)
        if len(npz_paths) != len(lengths):
            raise ValueError(
                f"{subset}: {len(npz_paths)} npz vs {len(lengths)} dataset episodes"
            )
        manifest = sonic_manifest_lookup(task) if backend == "sonic" else {}

        matched = frames = 0
        for i, (npz_path, length) in enumerate(zip(npz_paths, lengths)):
            with np.load(npz_path, allow_pickle=True) as data:
                n = int(np.asarray(data["num_frames"]).reshape(-1)[0])
            if n != length:
                raise ValueError(
                    f"{subset}[{i}]: dataset length {length} != npz num_frames {n} "
                    f"({npz_path})"
                )

            source = None
            method = None
            if backend == "sonic":
                source = manifest.get(npz_path.name)
                if source is not None:
                    method = "sonic_manifest"
            if source is None:
                digest = state_digest(npz_path)
                source = digest_to_source.get(digest)
                if source is not None:
                    method = "state_sha1"
            elif state_digest(source) != state_digest(npz_path):
                print(f"  [warn] manifest source state differs: {npz_path.name}")
                source = None
                method = None

            records.append(
                {
                    "subset": subset,
                    "task": task,
                    "backend": backend,
                    "episode_index": i,
                    "length": int(length),
                    "rerecord_npz": str(npz_path),
                    "source_npz": str(source) if source else None,
                    "match_method": method,
                }
            )
            frames += int(length)
            matched += source is not None

        summary["subsets"][subset] = {
            "episodes": len(npz_paths),
            "frames": frames,
            "matched": matched,
        }
        summary["total_episodes"] += len(npz_paths)
        summary["total_frames"] += frames
        print(f"{subset}: {matched}/{len(npz_paths)} sources matched, {frames} frames")

    out = args.out_dir / "episode_map.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (args.out_dir / "episode_map_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary["subsets"], indent=2))


if __name__ == "__main__":
    main()
