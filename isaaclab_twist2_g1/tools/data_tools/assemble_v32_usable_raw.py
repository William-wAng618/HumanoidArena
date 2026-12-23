#!/usr/bin/env python
"""Assemble the usable v3.2 raw tree in the release raw layout.

Inputs
  RAW_V32   the v3.2 raw release mirror (ms_backup; 3604 npz, 13083 files)
  episode_status_final.jsonl   per-episode status for the 10 affected subsets
  raw_fixed/                   repaired npz for the 554 repaired episodes
  twist2_open_door_dedupe.json the 95 unique HSI_open_door/twist2 episodes

Output
  <B>/v32_raw_usable/  -- same task/branch/operator/<operator>/<operator>/videos layout
  as the raw release.  Every file is a hardlink, so the tree costs no disk.

What is changed relative to the release:
  * 474 broken episodes are dropped (npz + their videos) -- they need a re-record
  * 554 repaired episodes point at their raw_fixed npz
  * HSI_open_door/twist2_multicam_rerecord is replaced by the 95 deduplicated
    episodes (from the 107-file rerecord pool) and their videos
Everything else (the untouched tasks, old raw single-camera branches, logs,
README, .gitattributes) is linked through unchanged.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

B = Path(
    "/media/dreams/943563f1-1c18-432d-b58a-f051796d4686/home/dreams/Users/lihanchen"
)
RAW_V32 = B / "ms_backup" / "HumanoidArena_raw_v3_2" / "HumanoidArena_raw_v3_2"
FIX = B / "v32_staging" / "v32_action_fix"
OUT = B / "v32_raw_usable"
TWIST2_POOL = B / "HumanoidArena" / "HSI_open_door" / "twist2_multicam_rerecord"
TWIST2_BRANCH = "HSI_open_door/twist2_multicam_rerecord"

SKIP_TOP = {".msc", ".mv", "._____temp"}


def rel_out(rec: dict) -> Path:
    """Raw-release-relative path of an affected episode."""
    op = Path(rec["rerecord_npz"]).parent.name
    name = Path(rec["rerecord_npz"]).name
    return Path(rec["task"]) / f'{rec["backend"]}_multicam_rerecord' / op / name


def video_paths(npz_path: Path) -> list[Path]:
    with np.load(npz_path, allow_pickle=True) as z:
        out = []
        for k in z.files:
            if k.endswith("video_path"):
                out.append(npz_path.parent / str(z[k]))
        return out


def drop_episode(rel: Path) -> None:
    p = OUT / rel
    for v in video_paths(OUT / rel):
        if v.exists():
            v.unlink()
    p.unlink()


def main() -> None:
    recs = [
        json.loads(line)
        for line in (FIX / "manifests" / "episode_status_final.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(recs) == 1028
    repaired = [r for r in recs if r["status"] == "repaired"]
    broken = [r for r in recs if r["status"].startswith("unresolved")]
    print(f"repaired {len(repaired)} broken {len(broken)}")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    # 1) link the whole release tree (excluding ModelScope bookkeeping files)
    linked = 0
    for src in RAW_V32.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(RAW_V32)
        if rel.parts[0] in SKIP_TOP:
            continue
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
        linked += 1
    print("linked", linked)

    # 2) drop the broken episodes (npz + videos)
    for rec in broken:
        drop_episode(rel_out(rec))
    print("dropped", len(broken))

    # 3) swap the fixed npz in
    for rec in repaired:
        rel = rel_out(rec)
        dst = OUT / rel
        fixed = FIX / "raw_fixed" / rel
        if not fixed.is_file():
            raise FileNotFoundError(fixed)
        if not dst.exists():
            raise FileNotFoundError(dst)
        dst.unlink()
        os.link(fixed, dst)
    print("swapped", len(repaired))

    # 4) HSI_open_door/twist2 -- replace the 100 released with the 95 unique
    branch = OUT / TWIST2_BRANCH
    for p in list(branch.rglob("*.npz")):
        drop_episode(p.relative_to(OUT))
    dedupe = json.loads((FIX / "manifests" / "twist2_open_door_dedupe.json").read_text())
    added = 0
    for pool_path in dedupe["kept"]:
        src = Path(pool_path)
        rel = src.relative_to(TWIST2_POOL)
        dst = branch / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
        with np.load(src, allow_pickle=True) as z:
            for k in z.files:
                if k.endswith("video_path"):
                    vrel = str(z[k])
                    vsrc = src.parent / vrel
                    vdst = dst.parent / vrel
                    if vdst.exists():
                        vdst.unlink()
                    os.link(vsrc, vdst)
        added += 1
    print("twist2 added", added)


if __name__ == "__main__":
    main()
