#!/usr/bin/env python3
"""Offline repair for SONIC PICO-SMPL Y-up human_body_pos episodes.

Repairs the three root-cause defects on affected PICO-SMPL SONIC NPZs:
1. Transforms ``human_body_pos`` and ``human_raw_body_pos`` from Unity/PICO Y-up
   to robot Z-up via +90 deg rotation about X: (x, y, z) -> (x, -z, y).
2. Grounds height Z using ``floor_y = min_j y_{fv, j}`` across all 24 SMPL joints
   at the first valid SMPL frame ``fv`` from ``human_raw_smplx_json``.
3. Backfills leading uninitialized frames ``0..fv-1`` for ``human_body_pos``,
   ``human_raw_body_pos``, ``human_body_quat_w``, ``human_raw_body_quat_w``, and
   ``human_body_quat_w_aligned``, then recomputes ``encoder_motion_root_z_hist``,
   ``vla_action_raw``, ``vla_action``, ``vla_action_executed_raw``,
   ``vla_action_executed``, and split ``vla_action_*`` keys.

Untouched ZIP members (e.g. ``vision_depth``) are copied verbatim as raw bytes
so all other arrays remain bit-for-bit identical and repair runs fast.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from action_provider.vla_smpl_runtime import (
    CanonicalPoseActionRecorder,
    VLA_SMPL_ACTION_DIM,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    quat_to_rot6d_wxyz,
    rot6d_to_quat_wxyz_with_layout,
)


def _read_npy(zf: zipfile.ZipFile, key: str) -> np.ndarray | None:
    member = f"{key}.npy"
    if member not in zf.namelist():
        return None
    with zf.open(member) as fh:
        return np.load(io.BytesIO(fh.read()), allow_pickle=True)


def _serialize_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=True)
    return buf.getvalue()


def _apply_heading_align_to_vla_action(
    action: np.ndarray,
    *,
    align_quat_wxyz: np.ndarray,
    use_heading_align: bool,
) -> np.ndarray:
    out = np.asarray(action, dtype=np.float32).reshape(-1).copy()
    if out.shape != (VLA_SMPL_ACTION_DIM,):
        raise ValueError(f"Unexpected VLA action shape {out.shape}")
    if not use_heading_align:
        return out
    align_q = quat_normalize_wxyz(np.asarray(align_quat_wxyz, dtype=np.float32).reshape(4))
    root_q = rot6d_to_quat_wxyz_with_layout(out[3:9], layout="row").reshape(4).astype(np.float32)
    aligned_q = quat_mul_wxyz(align_q, root_q)
    out[3:9] = quat_to_rot6d_wxyz(aligned_q.reshape(1, 4))[0]
    rot_mat = R.from_quat(align_q[[1, 2, 3, 0]]).as_matrix().astype(np.float32)
    xy_delta = np.array([out[0], out[1], 0.0], dtype=np.float32)
    out[0:2] = (rot_mat @ xy_delta)[:2]
    return out


def _is_pico_smpl_episode(zf: zipfile.ZipFile) -> bool:
    vr = _read_npy(zf, "human_vr_position")
    if vr is None:
        return False
    return bool(np.abs(vr).max() > 1e-6)


def _extract_floor_y(zf: zipfile.ZipFile, fv: int) -> float:
    raw_json = _read_npy(zf, "human_raw_smplx_json")
    if raw_json is None:
        raise KeyError("Missing human_raw_smplx_json")
    frames = json.loads(raw_json.item())
    if fv >= len(frames) or not isinstance(frames[fv], dict) or not frames[fv]:
        raise ValueError(f"Invalid SMPLX dict at frame {fv}")
    return float(min(float(v[0][1]) for v in frames[fv].values()))


def _build_causal_root_z_hist(root_z: np.ndarray, width: int) -> np.ndarray:
    t = len(root_z)
    out = np.empty((t, width), dtype=np.float32)
    for i in range(t):
        for j in range(width):
            src_idx = max(0, i - (width - 1 - j))
            out[i, j] = root_z[src_idx]
    return out


def repair_single_npz(
    src_path: Path,
    dst_path: Path,
    *,
    floor_y_override: float | None = None,
) -> dict:
    with zipfile.ZipFile(src_path, "r") as zf_in:
        names = set(zf_in.namelist())
        hp = _read_npy(zf_in, "human_body_pos")
        if hp is None:
            raise KeyError(f"{src_path} missing human_body_pos")
        hp = np.asarray(hp, dtype=np.float32)
        nz = np.flatnonzero(np.linalg.norm(hp, axis=1) > 1e-6)
        if nz.size == 0:
            raise ValueError(f"{src_path} has all-zero human_body_pos")
        fv = int(nz[0])

        floor_y = _extract_floor_y(zf_in, fv) if floor_y_override is None else float(floor_y_override)

        def _transform_pos(arr: np.ndarray) -> np.ndarray:
            out = np.stack([arr[:, 0], -arr[:, 2], arr[:, 1] - floor_y], axis=1).astype(np.float32)
            if fv > 0:
                out[:fv] = out[fv]
            return out

        replacements: dict[str, np.ndarray] = {}
        hp_new = _transform_pos(hp)
        replacements["human_body_pos"] = hp_new

        hrp = _read_npy(zf_in, "human_raw_body_pos")
        if hrp is not None:
            replacements["human_raw_body_pos"] = _transform_pos(np.asarray(hrp, dtype=np.float32))

        hq = _read_npy(zf_in, "human_body_quat_w")
        if hq is None:
            raise KeyError(f"{src_path} missing human_body_quat_w")
        hq_new = np.asarray(hq, dtype=np.float32).copy()
        if fv > 0:
            hq_new[:fv] = hq_new[fv]
            replacements["human_body_quat_w"] = hq_new

        for qkey in ("human_raw_body_quat_w", "human_body_quat_w_aligned"):
            qarr = _read_npy(zf_in, qkey)
            if qarr is not None and fv > 0:
                q_new = np.asarray(qarr, dtype=np.float32).copy()
                q_new[:fv] = q_new[fv]
                replacements[qkey] = q_new

        rzh = _read_npy(zf_in, "encoder_motion_root_z_hist")
        if rzh is not None and rzh.ndim == 2:
            replacements["encoder_motion_root_z_hist"] = _build_causal_root_z_hist(hp_new[:, 2], rzh.shape[1])

        joint_pos = np.asarray(_read_npy(zf_in, "human_joint_pos"), dtype=np.float32)
        hand_bin = np.asarray(_read_npy(zf_in, "vla_action_hand_binary"), dtype=np.float32)
        use_ha_arr = _read_npy(zf_in, "vla_action_heading_aligned")
        use_ha = bool(np.asarray(use_ha_arr).reshape(-1)[0]) if use_ha_arr is not None else False
        align_arr = _read_npy(zf_in, "anchor_heading_align_quat_wxyz")
        align_q = (
            np.asarray(align_arr[fv], dtype=np.float32)
            if align_arr is not None and len(align_arr) > fv
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )

        # Backfill anchor_heading_align_quat_wxyz[:fv] only? Keep untouched to avoid touching metadata arrays.
        t_len = len(hp_new)
        recorder = CanonicalPoseActionRecorder()
        vla_raw = np.empty((t_len, VLA_SMPL_ACTION_DIM), dtype=np.float32)
        vla_aligned = np.empty((t_len, VLA_SMPL_ACTION_DIM), dtype=np.float32)
        for i in range(t_len):
            raw_a = recorder.step(
                body_pos_world=hp_new[i],
                body_quat_wxyz=hq_new[i],
                joint_pos_canonical_29=joint_pos[i],
                hand_binary=hand_bin[i],
            )
            vla_raw[i] = raw_a
            vla_aligned[i] = _apply_heading_align_to_vla_action(
                raw_a,
                align_quat_wxyz=align_q,
                use_heading_align=use_ha,
            )

        if "vla_action_raw.npy" in names:
            replacements["vla_action_raw"] = vla_raw
        if "vla_action.npy" in names:
            replacements["vla_action"] = vla_aligned
        if "vla_action_executed_raw.npy" in names:
            replacements["vla_action_executed_raw"] = vla_raw
        if "vla_action_executed.npy" in names:
            replacements["vla_action_executed"] = vla_aligned
        if "vla_action_root_xy_delta.npy" in names:
            replacements["vla_action_root_xy_delta"] = vla_aligned[:, :2].copy()
        if "vla_action_root_z.npy" in names:
            replacements["vla_action_root_z"] = vla_aligned[:, 2:3].copy()
        if "vla_action_root_rot6d.npy" in names:
            replacements["vla_action_root_rot6d"] = vla_aligned[:, 3:9].copy()
        if "vla_action_joint_pos_29.npy" in names:
            replacements["vla_action_joint_pos_29"] = vla_aligned[:, 9:38].copy()
        if "vla_action_hand_binary_2.npy" in names:
            replacements["vla_action_hand_binary_2"] = vla_aligned[:, 38:40].copy()

        # Sanity bounds check
        z_min = float(hp_new[:, 2].min())
        z_max = float(hp_new[:, 2].max())
        if not np.isfinite(hp_new).all() or not np.isfinite(vla_aligned).all():
            raise ValueError(f"{src_path} produced NaN/Inf after repair")
        if z_min < 0.30 or z_max > 1.15:
            raise ValueError(f"{src_path} repaired z out of range: [{z_min:.3f}, {z_max:.3f}]")

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst_path.with_suffix(".npz.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        # Copy source archive verbatim and patch only modified .npy members using
        # `zip`, avoiding decompressing/recompressing huge untouched members like
        # vision_depth.npy (which is >1 GB uncompressed per episode).
        shutil.copyfile(src_path, tmp_path)
        existing_to_delete = [f"{k}.npy" for k in replacements if f"{k}.npy" in names]
        if existing_to_delete:
            subprocess.run(
                ["zip", "-q", "-d", str(tmp_path), *existing_to_delete],
                check=True,
            )
        with tempfile.TemporaryDirectory(prefix="sonic_fix_") as td:
            td_path = Path(td)
            for k, arr in replacements.items():
                np.save(td_path / f"{k}.npy", arr, allow_pickle=True)
            new_members = [f"{k}.npy" for k in replacements]
            subprocess.run(
                ["zip", "-q", "-u", str(tmp_path), *new_members],
                cwd=str(td_path),
                check=True,
            )
        os.replace(tmp_path, dst_path)

    return {
        "src": str(src_path),
        "dst": str(dst_path),
        "fv": fv,
        "floor_y": floor_y,
        "z_min": z_min,
        "z_max": z_max,
        "xy_step_max": float(np.linalg.norm(np.diff(hp_new[:, :2], axis=0), axis=1).max()) if len(hp_new) > 1 else 0.0,
    }


def _repair_pair_task(task: tuple[str, str, str | None, str | None]) -> tuple[dict, dict | None]:
    raw_src, raw_dst, mc_src, mc_dst = task
    res_raw = repair_single_npz(Path(raw_src), Path(raw_dst))
    res_mc = None
    if mc_src is not None and mc_dst is not None:
        res_mc = repair_single_npz(Path(mc_src), Path(mc_dst), floor_y_override=res_raw["floor_y"])
    return res_raw, res_mc


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair SONIC PICO-SMPL Y-up human_body_pos episodes.")
    parser.add_argument("--v33-root", type=Path, required=True, help="Root containing v33_raw and v33_raw_extra.")
    parser.add_argument("--output-root", type=Path, required=True, help="Staging output root (e.g. v33_fix).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker count.")
    args = parser.parse_args()

    v33_root = args.v33_root.resolve()
    out_root = args.output_root.resolve()
    if out_root == v33_root:
        raise ValueError("--output-root must differ from --v33-root for safety.")

    raw_root = v33_root / "v33_raw"
    extra_root = v33_root / "v33_raw_extra"

    # 1. Identify all affected raw SONIC episodes
    raw_files = sorted(raw_root.glob("*/sonic/**/*.npz"))
    if len(raw_files) != 700:
        raise RuntimeError(f"Expected 700 raw SONIC NPZs, found {len(raw_files)}")

    affected_raw: list[Path] = []
    for p in raw_files:
        with zipfile.ZipFile(p, "r") as zf:
            if _is_pico_smpl_episode(zf):
                hp = _read_npy(zf, "human_body_pos")
                if hp is None or (hp[:, 2].min() >= 0.3 and hp[:, 2].max() <= 1.2):
                    raise RuntimeError(f"Unexpected z range on PICO-SMPL episode: {p}")
                affected_raw.append(p)

    print(f"Found {len(affected_raw)}/700 affected raw SONIC episodes", flush=True)
    assert len(affected_raw) == 229, f"Expected 229 affected raw episodes, got {len(affected_raw)}"

    # Map raw source -> paired multicam rerecord NPZ
    raw_to_mc: dict[str, Path] = {}
    for mf in sorted(raw_root.glob("*/sonic_multicam_rerecord/rerecord_manifest.jsonl")):
        with open(mf, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") == "success":
                    raw_to_mc[str(Path(rec["source"]).resolve())] = Path(rec["rerecorded_npz"]).resolve()

    pair_tasks: list[tuple[str, str, str | None, str | None]] = []
    for src in affected_raw:
        dst = out_root / src.relative_to(v33_root)
        mc_src = raw_to_mc.get(str(src.resolve()))
        if mc_src is None or not mc_src.is_file():
            raise RuntimeError(f"Missing paired multicam rerecord for {src}")
        mc_dst = out_root / mc_src.relative_to(v33_root)
        pair_tasks.append((str(src), str(dst), str(mc_src), str(mc_dst)))

    extra_files = sorted(extra_root.glob("*/sonic/**/*.npz"))
    extra_tasks: list[tuple[str, str, str | None, str | None]] = []
    for src in extra_files:
        with zipfile.ZipFile(src, "r") as zf:
            if not _is_pico_smpl_episode(zf):
                continue
        dst = out_root / src.relative_to(v33_root)
        extra_tasks.append((str(src), str(dst), None, None))

    # Clean any stale .tmp files in out_root from interrupted runs
    if out_root.exists():
        for tmp in out_root.rglob("*.npz.tmp"):
            tmp.unlink()

    summary: dict[str, list[dict]] = {"raw": [], "multicam": [], "extra": []}

    # 2. Repair raw + paired multicam in parallel
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_repair_pair_task, t) for t in pair_tasks]
        done = 0
        for fut in as_completed(futs):
            res_raw, res_mc = fut.result()
            summary["raw"].append(res_raw)
            if res_mc is not None:
                summary["multicam"].append(res_mc)
            done += 1
            if done % 25 == 0 or done == len(pair_tasks):
                print(f"  repaired raw+multicam: {done}/{len(pair_tasks)}", flush=True)

        # 3. Repair affected extra SONIC episodes
        extra_futs = [pool.submit(_repair_pair_task, t) for t in extra_tasks]
        for fut in as_completed(extra_futs):
            res_raw, _ = fut.result()
            summary["extra"].append(res_raw)
    print(f"Repaired {len(summary['extra'])}/{len(extra_files)} affected v33_raw_extra SONIC episodes", flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / "repair_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
