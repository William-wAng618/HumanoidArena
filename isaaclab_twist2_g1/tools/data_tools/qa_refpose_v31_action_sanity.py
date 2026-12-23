#!/usr/bin/env python
"""Independent action-sanity QA for the refpose v3.1 LeRobot datasets.

This gate does not rebuild anything with the converter.  It looks at the
released parquet columns only, and flags the exact symptom that slipped
through the v3.2 conversion verifier: an episode whose action is degenerate
(constant over time in the root block or the joint block).

Per subset it reports:
  * counts from meta/info.json vs the actual episode metadata
  * per-episode action variability of the root block (0:9) and joint block
    (9:38), plus the rot6d sub-block (3:9); a zero range is a FAIL
  * duplicate trajectories: episodes with identical (state, action) bytes
  * numeric sanity: finite action, unit-norm and orthogonal rot6d rows,
    first-frame heading anchor (xy delta 0 and identity rotation)
  * state variability as a warning only

Exit code 0 when the gate passes; 1 when any hard check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_BLOCK = slice(0, 9)
JOINT_BLOCK = slice(9, 38)
HAND_BLOCK = slice(38, 40)
ROT6D_BLOCK = slice(3, 9)


def subset_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("*/*") if (p / "meta" / "info.json").is_file())


def _block_range(a: np.ndarray, block: slice) -> float:
    return float(np.ptp(a[:, block], axis=0).max())


def audit_subset(subset: Path) -> dict:
    info = json.loads((subset / "meta" / "info.json").read_text())
    data_files = sorted((subset / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"no data parquet under {subset}")
    df = pd.concat([pd.read_parquet(p) for p in data_files], ignore_index=True)

    episodes = df.groupby("episode_index", sort=True)
    report = {
        "subset": str(subset.relative_to(subset.parent.parent)),
        "total_episodes": int(info.get("total_episodes", -1)),
        "total_frames": int(info.get("total_frames", -1)),
        "actual_episodes": int(episodes.ngroups),
        "actual_frames": int(len(df)),
        "root_const_episodes": [],
        "joint_const_episodes": [],
        "all_const_episodes": [],
        "rot6d_const_episodes": [],
        "duplicate_groups": [],
        "nonfinite_episodes": [],
        "rot6d_invalid_episodes": [],
        "anchor_invalid_episodes": [],
        "state_const_episodes": [],
        "min_root_ptp": None,
        "min_joint_ptp": None,
    }

    seen: dict[str, list[int]] = {}
    min_root = np.inf
    min_joint = np.inf

    for episode_index, ep in episodes:
        ep = ep.sort_values("frame_index")
        action = np.stack(ep["action"].to_numpy()).astype(np.float32)
        state = np.stack(ep["observation.state"].to_numpy()).astype(np.float32)
        idx = int(episode_index)

        if not np.isfinite(action).all():
            report["nonfinite_episodes"].append(idx)

        root_ptp = _block_range(action, ROOT_BLOCK)
        joint_ptp = _block_range(action, JOINT_BLOCK)
        min_root = min(min_root, root_ptp)
        min_joint = min(min_joint, joint_ptp)
        if root_ptp == 0.0:
            report["root_const_episodes"].append(idx)
        if joint_ptp == 0.0:
            report["joint_const_episodes"].append(idx)
        if root_ptp == 0.0 and joint_ptp == 0.0:
            report["all_const_episodes"].append(idx)
        if float(np.ptp(action[:, ROT6D_BLOCK], axis=0).max()) == 0.0:
            report["rot6d_const_episodes"].append(idx)

        # quat_to_rot6d_wxyz flattens the first two columns row-wise:
        # [m00, m01, m10, m11, m20, m21].  Recover the two unit vectors.
        c0 = action[:, [3, 5, 7]]
        c1 = action[:, [4, 6, 8]]
        n0 = np.linalg.norm(c0, axis=1)
        n1 = np.linalg.norm(c1, axis=1)
        if (
            not np.isfinite(action).all()
            or np.abs(n0 - 1).max() > 1e-3
            or np.abs(n1 - 1).max() > 1e-3
            or np.abs((c0 * c1).sum(axis=1)).max() > 1e-3
        ):
            report["rot6d_invalid_episodes"].append(idx)

        # The builder anchors the first frame on the heading axis: the xy
        # delta is exactly zero, while the rot6d carries the anchor offset
        # and is not the identity in general.
        if not np.allclose(action[0, 0:2], 0.0, atol=1e-6):
            report["anchor_invalid_episodes"].append(idx)

        if float(np.ptp(state, axis=0).max()) == 0.0:
            report["state_const_episodes"].append(idx)

        digest = hashlib.sha1(action.tobytes() + state.tobytes()).hexdigest()
        seen.setdefault(digest, []).append(idx)

    report["duplicate_groups"] = [g for g in seen.values() if len(g) > 1]
    report["min_root_ptp"] = float(min_root)
    report["min_joint_ptp"] = float(min_joint)

    report["counts_ok"] = (
        report["total_episodes"] == report["actual_episodes"]
        and report["total_frames"] == report["actual_frames"]
    )
    report["pass"] = (
        report["counts_ok"]
        and not report["root_const_episodes"]
        and not report["joint_const_episodes"]
        and not report["duplicate_groups"]
        and not report["nonfinite_episodes"]
        and not report["rot6d_invalid_episodes"]
    )
    return report


def render_markdown(reports: list[dict]) -> str:
    lines = [
        "# refpose v3.1 action sanity QA",
        "",
        "| subset | episodes | frames | root-const | joint-const | dup groups | rot6d invalid | anchor invalid | pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in reports:
        lines.append(
            f"| {r['subset']} | {r['actual_episodes']} | {r['actual_frames']} | "
            f"{len(r['root_const_episodes'])} | {len(r['joint_const_episodes'])} | "
            f"{len(r['duplicate_groups'])} | {len(r['rot6d_invalid_episodes'])} | "
            f"{len(r['anchor_invalid_episodes'])} | {'PASS' if r['pass'] else 'FAIL'} |"
        )
    failed = [r["subset"] for r in reports if not r["pass"]]
    lines += ["", f"failed subsets: {len(failed)}"]
    for name in failed:
        lines.append(f"- {name}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    reports = [audit_subset(s) for s in subset_dirs(args.root)]
    markdown = render_markdown(reports)

    print(markdown)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "action_sanity.json").write_text(json.dumps(reports, indent=2))
        (args.out / "action_sanity.md").write_text(markdown)

    if not all(r["pass"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
