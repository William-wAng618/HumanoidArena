"""Unit tests for the unified refpose_v3_1 LeRobot converter package."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_DATA_TOOLS = Path(__file__).resolve().parent
_ISAACLAB_ROOT = _DATA_TOOLS.parents[1]
for _p in (_ISAACLAB_ROOT, _DATA_TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import smpl_lerobot_v3_common as common
from tools.data_tools.lerobot_convert import (
    ACTION_DIM,
    STATE_DIM,
    build_dataset_features,
    canonical_task_name,
    parse_camera_list,
    patch_gripper_action_stats,
)
from tools.data_tools.lerobot_convert.cli import build_parser, discover_subsets


def test_decode_mimic_hand_binary_from_json() -> None:
    payloads = np.array(
        [
            "null",
            json.dumps({"LeftController": {"grip_binary": True}, "RightController": {"grip_binary": False}}),
            json.dumps({"LeftController": {"grip_binary": False}, "RightController": {"grip_binary": True}}),
            "None",
        ],
        dtype=object,
    )
    left, right, valid = common.decode_mimic_hand_binary(
        {"human_raw_controller_data_json": payloads},
        num_frames=4,
    )
    assert valid == 2
    np.testing.assert_array_equal(left, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(right, np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))


def test_decode_mimic_hand_binary_fast_path() -> None:
    hand = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    left, right, valid = common.decode_mimic_hand_binary(
        {"vla_action_hand_binary_2": hand},
        num_frames=3,
    )
    assert valid == 3
    np.testing.assert_array_equal(left, hand[:, 0])
    np.testing.assert_array_equal(right, hand[:, 1])


def test_decode_mimic_hand_binary_errors() -> None:
    with pytest.raises(KeyError):
        common.decode_mimic_hand_binary({}, num_frames=2)
    with pytest.raises(ValueError):
        common.decode_mimic_hand_binary(
            {"human_raw_controller_data_json": np.array(["null"], dtype=object)},
            num_frames=2,
        )


def test_mimic_as_sonic_view_backward_compat_and_hand_injection() -> None:
    raw = {
        "human_raw_body_pos": np.zeros((2, 3), dtype=np.float32),
        "human_raw_body_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32),
        "human_raw_joint_pos": np.zeros((2, 29), dtype=np.float32),
    }
    view1 = common.MimicAsSonicView(raw)
    assert "human_body_pos" in view1
    assert "human_joint_pos" in view1
    assert "pico_left_grip_binary" not in view1
    assert view1.get("missing", "fallback") == "fallback"

    left = np.array([1.0, 0.0], dtype=np.float32)
    right = np.array([0.0, 1.0], dtype=np.float32)
    view3 = common.MimicAsSonicView(raw, left, right)
    assert "pico_left_grip_binary" in view3
    assert "pico_right_grip_binary" in view3
    np.testing.assert_array_equal(view3["pico_left_grip_binary"], left)
    np.testing.assert_array_equal(view3["pico_right_grip_binary"], right)


def test_build_dataset_features_uses_tuples() -> None:
    features = build_dataset_features((480, 640, 3), ("front", "left_wrist"), use_videos=True)
    assert features["observation.images.front"]["dtype"] == "video"
    assert features["observation.images.front"]["shape"] == (480, 640, 3)
    assert isinstance(features["observation.images.front"]["shape"], tuple)
    assert features["observation.images.left_wrist"]["shape"] == (480, 640, 3)
    assert features["observation.state"]["shape"] == (STATE_DIM,)
    assert isinstance(features["observation.state"]["shape"], tuple)
    assert features["action"]["shape"] == (ACTION_DIM,)
    assert isinstance(features["action"]["shape"], tuple)


def test_patch_gripper_action_stats_in_place_no_backup(tmp_path: Path) -> None:
    meta = tmp_path / "meta"
    meta.mkdir()
    names = [f"a{i}" for i in range(ACTION_DIM - 2)] + [
        "action.hand_binary.left",
        "action.hand_binary.right",
    ]
    (meta / "info.json").write_text(
        json.dumps({"features": {"action": {"names": names}}}),
        encoding="utf-8",
    )
    stats = {
        "action": {
            key: [0.25] * ACTION_DIM
            for key in ("min", "max", "mean", "std", "q01", "q99")
        }
    }
    (meta / "stats.json").write_text(json.dumps(stats), encoding="utf-8")

    patch_gripper_action_stats(tmp_path)

    assert not list(meta.glob("*.bak"))
    updated = json.loads((meta / "stats.json").read_text(encoding="utf-8"))["action"]
    for idx in (ACTION_DIM - 2, ACTION_DIM - 1):
        assert updated["min"][idx] == 0.0
        assert updated["max"][idx] == 1.0
        assert updated["mean"][idx] == 0.5
        assert updated["std"][idx] == 0.5
        assert updated["q01"][idx] == 0.0
        assert updated["q99"][idx] == 1.0
    assert updated["mean"][0] == 0.25


def test_canonical_task_and_camera_parsing() -> None:
    assert canonical_task_name("HOI_football_v2") == "HOI_football"
    assert canonical_task_name("HOI_grapcup") == "HOI_grap_cup"
    assert canonical_task_name("HSI_open_door") == "HSI_open_door"
    assert parse_camera_list("front, left_wrist,front") == ("front", "left_wrist")
    with pytest.raises(ValueError):
        parse_camera_list("overhead")


def test_discover_subsets_and_cli_parser(tmp_path: Path) -> None:
    in_root = tmp_path / "raw"
    out_root = tmp_path / "ds"
    for task, be in (("HOI_football_v2", "sonic"), ("HSI_open_door", "mimic_lite")):
        d = in_root / task / be / "op"
        d.mkdir(parents=True)
        (d / "ep0.npz").write_bytes(b"")

    jobs = discover_subsets(in_root, out_root)
    assert [(j.task, j.backend, j.npz_count) for j in jobs] == [
        ("HOI_football", "sonic", 1),
        ("HSI_open_door", "mimic_lite", 1),
    ]
    assert jobs[0].output_dir == out_root / "HOI_football" / "sonic_refpose_v3_1"

    filtered = discover_subsets(in_root, out_root, tasks_filter={"HOI_football"}, backends_filter=("sonic",))
    assert len(filtered) == 1 and filtered[0].task == "HOI_football"

    args = build_parser().parse_args(
        ["--input-root", str(in_root), "--output-root", str(out_root), "--jobs", "2", "--list"]
    )
    assert args.jobs == 2 and args.list is True
