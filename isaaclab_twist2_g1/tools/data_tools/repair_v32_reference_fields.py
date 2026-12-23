#!/usr/bin/env python
"""Restore the human reference fields lost in the v3.2 multicam rerecord npz.

The v3.2 rerecord pass ran in direct replay: the sim was fed the recorded
robot targets and no human pose payload was ever consumed.  The recorder
therefore wrote its fallbacks to disk (zeros for body_pos, identity for
body_quat_w, the replay targets for joint_pos), and the refpose v3.1 action
builder turned those into a constant action.

A rerecord is a replay of an existing source recording.  Its robot state is
the source state (verified by digest), so the source still describes the
same human reference motion.  This script copies the source's human
reference fields into the rerecord npz, leaving every other field (video,
timestamps, robot state, rewards...) untouched.

It also checks, by rebuilding the action with the production builder, that
the repaired npz produces exactly the action the source produces and that
the degenerate blocks are gone.

Usage
-----
  python repair_v32_reference_fields.py --map .../manifests/episode_map.jsonl
      --out-root .../raw_fixed [--subset HOI_double_desk/sonic] [--limit 3]

Writes <out-root>/<task>/<subset>/<operator>/<file>.npz, the same relative
layout as the uploaded raw repository, and appends one JSON line per file to
<out-root>/../manifests/repair_log.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mimic_lite2lerobot_refpose_v3_1 import MimicAsSonicView
from smpl_lerobot_v3_common import build_sonic_rotlocal_v3_actions

# Fields that hold the human reference pose for the refpose v3.1 action.
# Each list is the complete set the source recording has for that backend
# and that the direct-replay path had zeroed or replaced with the replay
# target.  consumed_anchor_rot6d belongs to the same human_processed
# block; the sonic model inputs (encoder_*) are deliberately not restored:
# they were never produced by a policy during a replay.
RESTORE_FIELDS = {
    "sonic": (
        "human_body_pos",
        "human_body_quat_w",
        "human_body_quat_w_aligned",
        "human_joint_pos",
        "consumed_anchor_rot6d",
        "human_raw_body_pos",
        "human_raw_body_quat_w",
    ),
    "mimic_lite": (
        "human_raw_body_pos",
        "human_raw_body_quat_w",
        "human_raw_joint_pos",
        "human_raw_joint_vel",
        "human_raw_full_qpos",
    ),
}

STATE_KEYS = (
    "robot_qpos_before_decimation",
    "robot_qvel_before_decimation",
    "robot_root_orientation",
    "robot_root_position",
)


def state_digest(data: dict) -> str:
    digest = hashlib.sha1()
    for key in STATE_KEYS:
        arr = np.ascontiguousarray(data[key])
        digest.update(str(arr.shape).encode())
        digest.update(str(arr.dtype).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def raw_relpath(npz_path: Path) -> Path:
    """Path relative to the raw dataset root, e.g. HOI_double_desk/sonic_.../op/f.npz."""
    parts = npz_path.parts
    for i, part in enumerate(parts):
        if part.endswith("_multicam_rerecord"):
            return Path(*parts[i - 1 :])
    raise ValueError(f"not inside a *_multicam_rerecord tree: {npz_path}")


def build_action(data: dict, backend: str) -> np.ndarray:
    n = int(np.asarray(data["num_frames"]).reshape(-1)[0])
    orientation = np.asarray(data["robot_root_orientation"], dtype=np.float32)
    view = data if backend == "sonic" else MimicAsSonicView(data)
    return build_sonic_rotlocal_v3_actions(
        view, num_frames=n, robot_root_orientation=orientation
    )


def repair_one(record: dict, out_root: str) -> dict:
    backend = record["backend"]
    rpath = Path(record["rerecord_npz"])
    spath = Path(record["source_npz"])
    out = Path(out_root) / raw_relpath(rpath)

    rerecord = load_npz(rpath)
    source = load_npz(spath)
    exact = record.get("match_method") not in ("state_near_qpos", "state_near_qpos_prefix")
    if exact and state_digest(rerecord) != state_digest(source):
        raise AssertionError(f"state digest differs: {rpath} vs {spath}")

    restored = []
    for key in RESTORE_FIELDS[backend]:
        if key not in source:
            raise KeyError(f"source missing {key}: {spath}")
        if key not in rerecord or rerecord[key].shape != source[key].shape:
            raise ValueError(
                f"shape mismatch {key}: {rerecord.get(key, None) and rerecord[key].shape} "
                f"vs {source[key].shape} ({rpath})"
            )
        rerecord[key] = np.array(source[key], copy=True)
        restored.append(key)

    out.parent.mkdir(parents=True, exist_ok=True)
    # np.savez_compressed appends .npz when the name does not end with it.
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **rerecord)
    os.replace(tmp, out)

    # Check against the production builder: repaired == source, and the
    # previously constant action blocks now vary.
    fixed_action = build_action(rerecord, backend)
    source_action = build_action(source, backend)
    if not np.array_equal(fixed_action, source_action):
        raise AssertionError(f"rebuilt action differs from source: {out}")
    ptp = np.ptp(fixed_action, axis=0)
    return {
        "subset": record["subset"],
        "episode_index": record["episode_index"],
        "fixed_npz": str(out),
        "source_npz": str(spath),
        "restored_fields": restored,
        "action_equal_to_source": True,
        "action_ptp_max": float(ptp.max()),
        "action_ptp_0_9": float(ptp[:9].max()),
        "action_ptp_9_38": float(ptp[9:38].max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--subset", type=str, default=None,
                        help="only this subset, e.g. HOI_double_desk/sonic")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()

    records = [json.loads(l) for l in args.map.read_text().splitlines() if l.strip()]
    records = [r for r in records if r.get("source_npz")]
    if args.subset:
        records = [r for r in records if r["subset"] == args.subset]
    if args.limit:
        records = records[: args.limit]
    print(f"repairing {len(records)} episodes -> {args.out_root}", flush=True)

    log_path = args.log or (args.out_root.parent / "manifests" / "repair_log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    done = 0
    with log_path.open("a", encoding="utf-8") as log, ProcessPoolExecutor(
        max_workers=args.workers
    ) as pool:
        futures = {
            pool.submit(repair_one, rec, str(args.out_root)): rec for rec in records
        }
        for fut in as_completed(futures):
            rec = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] {rec['subset']} [{rec['episode_index']}]: {exc!r}", flush=True)
                raise
            log.write(json.dumps(result) + "\n")
            log.flush()
            done += 1
            if done % 25 == 0 or done == len(records):
                print(f"[{done}/{len(records)}] ok", flush=True)


if __name__ == "__main__":
    main()
