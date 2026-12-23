from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_ISAACLAB_ROOT = _THIS_DIR.parents[1]
for _path in (_ISAACLAB_ROOT, _THIS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from action_provider.action_provider_mimic_lite import (
    MimicLiteActionProvider,
    _organize_mimic_lite_episode,
)
from action_provider.action_provider_sonic import (
    SonicActionProvider,
    _default_vla_action,
    _organize_sonic_episode,
)
from mimic_lite2lerobot_refpose_v3_1 import MimicAsSonicView
import smpl_lerobot_v3_common as v3_common


NUM_FRAMES = 4


def _v31_sonic_action_builder():
    for value in vars(v3_common).values():
        if not callable(value) or getattr(value, "__module__", "") != v3_common.__name__:
            continue
        if list(inspect.signature(value).parameters) == [
            "data",
            "num_frames",
            "robot_root_orientation",
        ]:
            return value
    raise AssertionError("refpose v3.1 sonic action builder not found")


def _build_action(data, *, num_frames: int, mimic: bool) -> np.ndarray:
    builder = _v31_sonic_action_builder()
    orientation = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (num_frames, 1))
    view = MimicAsSonicView(data) if mimic else data
    return builder(view, num_frames=num_frames, robot_root_orientation=orientation)


class _FakeRobotData:
    def __init__(self, n_joints: int = 29) -> None:
        self.root_state_w = torch.zeros(1, 13, dtype=torch.float32)
        self.root_state_w[0, 3] = 1.0
        self.joint_pos = torch.zeros(1, n_joints, dtype=torch.float32)
        self.joint_vel = torch.zeros(1, n_joints, dtype=torch.float32)
        self.root_lin_vel_b = torch.zeros(1, 3, dtype=torch.float32)
        self.root_ang_vel_b = torch.zeros(1, 3, dtype=torch.float32)


def _fake_env(n_joints: int = 29):
    return SimpleNamespace(
        physics_dt=0.005,
        cfg=SimpleNamespace(decimation=4),
        scene={"robot": SimpleNamespace(data=_FakeRobotData(n_joints))},
    )


_NO_VISION = {
    "rgb": None,
    "depth": None,
    "world_rgb": None,
    "world_depth": None,
    "left_wrist_rgb": None,
    "left_wrist_depth": None,
    "right_wrist_rgb": None,
    "right_wrist_depth": None,
}


def _make_sonic_provider(npz_path: Path, replay_mode: str = "direct_replay") -> SonicActionProvider:
    provider = SonicActionProvider.__new__(SonicActionProvider)
    provider.env = _fake_env()
    provider.device = torch.device("cpu")
    provider._sonic_idx = torch.arange(29, dtype=torch.long)
    provider.task_name = "test_task"
    provider._episode_id = 7
    provider._decimation = 4
    provider._pose_source = "replay"
    provider.encoder_path = ""
    provider.decoder_path = ""
    provider._replay_file = str(npz_path)
    provider._replay_mode = replay_mode
    provider._replay_enabled = True
    provider._replay_loop = False
    provider._record_during_replay = False
    provider._exit_when_replay_complete = False
    provider._latest_human_smplx_frame = None
    provider._raw_controller_data = None
    provider._consumed_controller_data = None
    provider._latest_recording_control = None
    provider._left_hand_target = np.zeros(7, dtype=np.float32)
    provider._right_hand_target = np.zeros(7, dtype=np.float32)
    provider._smpl_joints_buf = np.zeros((1, 24, 3), dtype=np.float32)
    provider._smpl_pose_buf = np.zeros((1, 21, 3), dtype=np.float32)
    provider._latest_aligned_body_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    provider._latest_consumed_anchor_rot6d = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    provider._vr_3pt_position = np.zeros(9, dtype=np.float32)
    provider._vr_3pt_orientation = np.zeros(12, dtype=np.float32)
    provider._latest_heading_increment = 0.0
    provider._anchor_heading_initialized = False
    provider._anchor_use_heading_align = False
    provider._anchor_init_base_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    provider._anchor_init_ref_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    provider._anchor_heading_align_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    provider._latest_encoder_input = np.zeros(1762, dtype=np.float32)
    provider._latest_smpl_joint_window = np.zeros((10, 24, 3), dtype=np.float32)
    provider._latest_anchor_window = np.zeros((10, 6), dtype=np.float32)
    provider._latest_wrist_window = np.zeros((10, 6), dtype=np.float32)
    provider._motion_joint_pos_hist = np.zeros((46, 29), dtype=np.float32)
    provider._motion_joint_vel_hist = np.zeros((46, 29), dtype=np.float32)
    provider._motion_root_z_hist = np.zeros(46, dtype=np.float32)
    provider._motion_anchor_rot6d_hist = np.zeros((46, 6), dtype=np.float32)
    provider._robot_joint_pos_hist = np.zeros((10, 29), dtype=np.float32)
    provider._robot_joint_vel_hist = np.zeros((10, 29), dtype=np.float32)
    provider._latent = None
    provider._latest_decoder_obs = np.zeros(994, dtype=np.float32)
    provider._ang_vel_hist = np.zeros((10, 3), dtype=np.float32)
    provider._grav_dir_hist = np.zeros((10, 3), dtype=np.float32)
    provider._last_action_hist = np.zeros((10, 29), dtype=np.float32)
    provider._latest_decoder_raw_action = np.zeros(29, dtype=np.float32)
    provider._latest_decoder_target = np.zeros(29, dtype=np.float32)
    provider._latest_canonical_action_raw = _default_vla_action()
    provider._latest_canonical_action = _default_vla_action()
    provider._latest_executed_canonical_action_raw = _default_vla_action()
    provider._latest_executed_canonical_action = _default_vla_action()
    provider._episode_init_env_state = {}
    provider._raw_input_frame_index = -1
    provider._raw_input_timestamp_realtime = 0.0
    provider._raw_input_timestamp_monotonic = 0.0
    provider._latest_timestamp_realtime = 0.0
    provider._latest_timestamp_monotonic = 0.0
    provider._latest_consumed_new_this_step = False
    provider._latest_consumed_control_step = -1
    provider._latest_executed_source_frame_index = -1
    provider._latest_executed_source_timestamp_realtime = 0.0
    provider._latest_executed_source_timestamp_monotonic = 0.0
    provider._latest_executed_source_control_step = -1
    provider._command_edge_this_frame = "none"
    provider._waiting_for_reset_complete = False
    provider._reset_complete_received = False
    provider._latest_frame_index = -1
    provider._raw_pose_payload = {}
    provider._latest_pose_payload = {}
    provider.recording_manager = SimpleNamespace(frame_count=0)
    provider._collect_env_state = lambda: {}
    provider._collect_vision_state = lambda: dict(_NO_VISION)
    return provider


def _make_mimic_provider(npz_path: Path, replay_mode: str = "direct_replay") -> MimicLiteActionProvider:
    provider = MimicLiteActionProvider.__new__(MimicLiteActionProvider)
    provider.env = _fake_env()
    provider.device = torch.device("cpu")
    provider._body_idx = torch.arange(29, dtype=torch.long)
    provider.task_name = "test_task"
    provider._episode_id = 3
    provider._decimation = 4
    provider._onnx_path = ""
    provider._yaml_path = ""
    provider._replay_file = str(npz_path)
    provider._replay_mode = replay_mode
    provider._replay_enabled = True
    provider._replay_loop = False
    provider._record_during_replay = False
    provider._exit_when_replay_complete = False
    provider._replay_body_targets = None
    provider._replay_commands = None
    provider._replay_policies = None
    provider._replay_policy_actions = None
    provider._replay_recorded_joint_pos = None
    provider._replay_hand_left = None
    provider._replay_hand_right = None
    provider._replay_object_states = {}
    provider._replay_num_frames = 0
    provider._replay_cursor = 0
    provider._raw_controller_data = None
    provider._latest_recording_control = None
    provider._last_ref_body_pos = np.array([-1.6, -5.0, 0.8], dtype=np.float32)
    provider._last_ref_body_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    provider._last_ref_joint_pos = np.zeros(29, dtype=np.float32)
    provider._last_ref_joint_vel = np.zeros(29, dtype=np.float32)
    provider._frame_count = 0
    provider._command_edge_this_frame = "none"
    provider._waiting_for_reset_complete = False
    provider._reset_complete_received = False
    provider._episode_init_env_state = {}
    provider.runtime = SimpleNamespace(
        last_action=np.zeros(29, dtype=np.float32),
        last_target=np.zeros(29, dtype=np.float32),
        prev_action_hist=[],
        last_command=np.zeros(304, dtype=np.float32),
        last_policy=np.zeros(535, dtype=np.float32),
    )
    provider.recording_manager = SimpleNamespace(frame_count=0)
    provider._collect_env_state = lambda: {}
    provider._collect_vision_state = lambda: dict(_NO_VISION)
    return provider


def _rotating_quats(num_frames: int, offset: float = 0.0) -> np.ndarray:
    angles = offset + np.arange(1, num_frames + 1, dtype=np.float32) * 0.2
    quats = np.zeros((num_frames, 4), dtype=np.float32)
    quats[:, 0] = np.cos(angles / 2.0)
    quats[:, 3] = np.sin(angles / 2.0)
    return quats


def _sonic_source_arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1234)
    return {
        "final_body_action_29dof": rng.normal(size=(NUM_FRAMES, 29)).astype(np.float32),
        "hand_action_left": rng.normal(size=(NUM_FRAMES, 7)).astype(np.float32),
        "hand_action_right": rng.normal(size=(NUM_FRAMES, 7)).astype(np.float32),
        "human_body_pos": rng.normal(size=(NUM_FRAMES, 3)).astype(np.float32),
        "human_body_quat_w": _rotating_quats(NUM_FRAMES),
        "human_joint_pos": rng.normal(size=(NUM_FRAMES, 29)).astype(np.float32),
        "human_body_quat_w_aligned": _rotating_quats(NUM_FRAMES, offset=0.3),
        "consumed_anchor_rot6d": rng.normal(size=(NUM_FRAMES, 6)).astype(np.float32),
        "human_raw_body_pos": rng.normal(size=(NUM_FRAMES, 3)).astype(np.float32) + 0.5,
        "human_raw_body_quat_w": _rotating_quats(NUM_FRAMES, offset=0.6),
        "num_frames": np.array(NUM_FRAMES, dtype=np.int32),
    }


def _mimic_source_arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(4321)
    body_pos = rng.normal(size=(NUM_FRAMES, 3)).astype(np.float32)
    body_quat = _rotating_quats(NUM_FRAMES)
    joint_pos = rng.normal(size=(NUM_FRAMES, 29)).astype(np.float32)
    return {
        "action_body_29dof": rng.normal(size=(NUM_FRAMES, 29)).astype(np.float32),
        "human_raw_body_pos": body_pos,
        "human_raw_body_quat_w": body_quat,
        "human_raw_joint_pos": joint_pos,
        "human_raw_joint_vel": rng.normal(size=(NUM_FRAMES, 29)).astype(np.float32),
        "human_raw_full_qpos": np.concatenate([body_pos, body_quat, joint_pos], axis=1),
        "num_frames": np.array(NUM_FRAMES, dtype=np.int32),
    }


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    np.savez(path, **arrays)


class DirectReplayHumanReferenceTests(unittest.TestCase):
    def test_sonic_direct_replay_recording_keeps_source_human_reference(self) -> None:
        arrays = _sonic_source_arrays()
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "sonic_source.npz"
            _write_npz(npz_path, arrays)
            provider = _make_sonic_provider(npz_path)
            provider._setup_local_replay()

            frames = []
            for frame_idx in range(NUM_FRAMES):
                targets = provider._prepare_replay_frame(frame_idx)
                self.assertIsNotNone(targets)
                provider.recording_manager.frame_count = frame_idx
                frames.append(
                    provider._collect_recording_data(
                        full_action=torch.zeros(40, dtype=torch.float32),
                        sonic_targets=targets,
                        body_effort_target=np.zeros(29, dtype=np.float32),
                    )
                )

            organized = _organize_sonic_episode(
                frames,
                timestamp_us=0,
                save_dir=None,
                task_name="test_task",
            )

        for key in (
            "human_body_pos",
            "human_body_quat_w",
            "human_joint_pos",
            "human_body_quat_w_aligned",
            "consumed_anchor_rot6d",
            "human_raw_body_pos",
            "human_raw_body_quat_w",
        ):
            np.testing.assert_array_equal(organized[key], arrays[key], err_msg=key)

        source_action = _build_action(arrays, num_frames=NUM_FRAMES, mimic=False)
        recorded_action = _build_action(organized, num_frames=NUM_FRAMES, mimic=False)
        np.testing.assert_array_equal(recorded_action, source_action)
        self.assertGreater(float(np.ptp(recorded_action[:, :9], axis=0).max()), 0.0)

    def test_mimic_direct_replay_recording_keeps_source_human_reference(self) -> None:
        arrays = _mimic_source_arrays()
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "mimic_source.npz"
            _write_npz(npz_path, arrays)
            provider = _make_mimic_provider(npz_path)
            provider._setup_local_replay()

            frames = []
            for frame_idx in range(NUM_FRAMES):
                result = provider._run_replay_policy(frame_idx)
                provider.recording_manager.frame_count = frame_idx
                frames.append(
                    provider._collect_recording_data(
                        full_action=torch.zeros(40, dtype=torch.float32),
                        target_joint_pos=result["target_joint_pos"],
                        body_effort_target=np.zeros(29, dtype=np.float32),
                        left_hand=None,
                        right_hand=None,
                        command=result["command"],
                        policy=result["policy"],
                        policy_action=result["policy_action"],
                    )
                )

            organized = _organize_mimic_lite_episode(
                frames,
                timestamp_us=0,
                save_dir=None,
                task_name="test_task",
            )

        for key in (
            "human_raw_body_pos",
            "human_raw_body_quat_w",
            "human_raw_joint_pos",
            "human_raw_joint_vel",
            "human_raw_full_qpos",
        ):
            np.testing.assert_array_equal(organized[key], arrays[key], err_msg=key)

        source_action = _build_action(arrays, num_frames=NUM_FRAMES, mimic=True)
        recorded_action = _build_action(organized, num_frames=NUM_FRAMES, mimic=True)
        np.testing.assert_array_equal(recorded_action, source_action)
        self.assertGreater(float(np.ptp(recorded_action[:, :9], axis=0).max()), 0.0)

    def test_sonic_direct_replay_rejects_missing_human_reference(self) -> None:
        required = (
            "human_body_pos",
            "human_body_quat_w",
            "human_joint_pos",
        )
        for missing_key in required:
            with self.subTest(missing=missing_key), tempfile.TemporaryDirectory() as tmp_dir:
                arrays = _sonic_source_arrays()
                arrays.pop(missing_key)
                npz_path = Path(tmp_dir) / "sonic_source.npz"
                _write_npz(npz_path, arrays)
                provider = _make_sonic_provider(npz_path)
                with self.assertRaises(KeyError):
                    provider._setup_local_replay()

    def test_sonic_direct_replay_accepts_missing_optional_reference_fields(self) -> None:
        for optional_key in (
            "human_body_quat_w_aligned",
            "consumed_anchor_rot6d",
            "human_raw_body_pos",
            "human_raw_body_quat_w",
        ):
            with self.subTest(optional=optional_key), tempfile.TemporaryDirectory() as tmp_dir:
                arrays = _sonic_source_arrays()
                arrays.pop(optional_key)
                npz_path = Path(tmp_dir) / "sonic_source.npz"
                _write_npz(npz_path, arrays)
                provider = _make_sonic_provider(npz_path)
                provider._setup_local_replay()
                self.assertIsNotNone(provider._prepare_replay_frame(0))

    def test_sonic_direct_replay_collect_rejects_empty_pose_payload(self) -> None:
        arrays = _sonic_source_arrays()
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "sonic_source.npz"
            _write_npz(npz_path, arrays)
            provider = _make_sonic_provider(npz_path)
            provider._setup_local_replay()
            with self.assertRaises(KeyError):
                provider._collect_recording_data(
                    full_action=torch.zeros(40, dtype=torch.float32),
                    sonic_targets=arrays["final_body_action_29dof"][0],
                    body_effort_target=np.zeros(29, dtype=np.float32),
                )

    def test_sonic_inference_replay_does_not_require_human_reference(self) -> None:
        arrays = {
            "final_body_action_29dof": _sonic_source_arrays()["final_body_action_29dof"],
            "human_smpl_joints": np.zeros((NUM_FRAMES, 24, 3), dtype=np.float32),
            "human_smpl_pose": np.zeros((NUM_FRAMES, 21, 3), dtype=np.float32),
            "human_body_quat_w": _rotating_quats(NUM_FRAMES),
            "robot_qpos_before_decimation": np.zeros((NUM_FRAMES, 29), dtype=np.float32),
            "num_frames": np.array(NUM_FRAMES, dtype=np.int32),
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "sonic_inference_source.npz"
            _write_npz(npz_path, arrays)
            provider = _make_sonic_provider(npz_path, replay_mode="inference_replay")
            provider._setup_local_replay()

    def test_mimic_direct_replay_rejects_missing_human_reference(self) -> None:
        required = (
            "human_raw_body_pos",
            "human_raw_body_quat_w",
            "human_raw_joint_pos",
        )
        for missing_key in required:
            with self.subTest(missing=missing_key), tempfile.TemporaryDirectory() as tmp_dir:
                arrays = _mimic_source_arrays()
                arrays.pop(missing_key)
                npz_path = Path(tmp_dir) / "mimic_source.npz"
                _write_npz(npz_path, arrays)
                provider = _make_mimic_provider(npz_path)
                with self.assertRaises(KeyError):
                    provider._setup_local_replay()

    def test_mimic_direct_replay_accepts_missing_optional_joint_vel(self) -> None:
        arrays = _mimic_source_arrays()
        arrays.pop("human_raw_joint_vel")
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "mimic_source.npz"
            _write_npz(npz_path, arrays)
            provider = _make_mimic_provider(npz_path)
            provider._setup_local_replay()
            self.assertIsNotNone(provider._run_replay_policy(0))


if __name__ == "__main__":
    unittest.main()
