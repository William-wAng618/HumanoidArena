from __future__ import annotations

import inspect
import json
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
from common_env_objects import get_current_episode_object_seed_info
try:
    from mimic_lite2lerobot_refpose_v3_1 import MimicAsSonicView
except ModuleNotFoundError:
    MimicAsSonicView = None
from sim_runtime.scene_setup import ReplayStateRestorer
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
    if mimic and MimicAsSonicView is None:
        raise unittest.SkipTest("MimicAsSonicView requires lerobot.datasets")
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


class DirectReplayFullSchemaAndSeedTests(unittest.TestCase):
    def test_sonic_direct_replay_restores_all_model_io_timestamps_counters_and_vla(self) -> None:
        rng = np.random.default_rng(2026)
        arrays = _sonic_source_arrays()
        # Realistic SMPL frame-0 where no teleop frame arrived yet.
        arrays["frame_index"] = np.array([-1, 100, 101, 102], dtype=np.int64)
        arrays["human_body_pos"] = np.array(
            [
                [0.0, 0.0, 0.0],
                [-3.7, -1.2, 0.8],
                [-3.68, -1.19, 0.81],
                [-3.65, -1.18, 0.82],
            ],
            dtype=np.float32,
        )
        arrays["decoder_target_action"] = arrays["final_body_action_29dof"].copy()
        arrays["decoder_target_action"][0] += 0.25
        arrays["final_body_action_29dof_pre_delay"] = arrays["decoder_target_action"].copy()

        # 18 previously zeroed arrays
        smpl_joint_window = rng.normal(size=(NUM_FRAMES, 10, 24, 3)).astype(np.float32)
        anchor_window = rng.normal(size=(NUM_FRAMES, 10, 6)).astype(np.float32)
        wrist_window = rng.normal(size=(NUM_FRAMES, 10, 6)).astype(np.float32)
        arrays.update(
            {
                "human_smpl_joints": rng.normal(size=(NUM_FRAMES, 24, 3)).astype(np.float32),
                "human_smpl_pose": rng.normal(size=(NUM_FRAMES, 21, 3)).astype(np.float32),
                "human_vr_position": rng.normal(size=(NUM_FRAMES, 9)).astype(np.float32),
                "human_vr_orientation": rng.normal(size=(NUM_FRAMES, 12)).astype(np.float32),
                "encoder_input": rng.normal(size=(NUM_FRAMES, 1762)).astype(np.float32),
                "encoder_smpl_joint_window": smpl_joint_window,
                "encoder_anchor_window": anchor_window,
                "encoder_wrist_window": wrist_window,
                "encoder_motion_joint_vel_hist": rng.normal(size=(NUM_FRAMES, 46, 29)).astype(np.float32),
                "encoder_motion_root_z_hist": rng.normal(size=(NUM_FRAMES, 46)).astype(np.float32),
                "encoder_robot_joint_pos_hist": rng.normal(size=(NUM_FRAMES, 10, 29)).astype(np.float32),
                "encoder_robot_joint_vel_hist": rng.normal(size=(NUM_FRAMES, 10, 29)).astype(np.float32),
                "encoder_latent": rng.normal(size=(NUM_FRAMES, 64)).astype(np.float32),
                "decoder_obs": rng.normal(size=(NUM_FRAMES, 994)).astype(np.float32),
                "decoder_ang_vel_hist": rng.normal(size=(NUM_FRAMES, 10, 3)).astype(np.float32),
                "decoder_gravity_dir_hist": rng.normal(size=(NUM_FRAMES, 10, 3)).astype(np.float32),
                "decoder_raw_action": rng.normal(size=(NUM_FRAMES, 29)).astype(np.float32),
                "vla_action_body_token": np.concatenate(
                    [
                        smpl_joint_window[:, -1].reshape(NUM_FRAMES, -1),
                        anchor_window[:, -1].reshape(NUM_FRAMES, -1),
                        wrist_window[:, -1].reshape(NUM_FRAMES, -1),
                    ],
                    axis=1,
                ).astype(np.float32),
                # 3 previously frozen-to-default arrays
                "encoder_motion_joint_pos_hist": rng.normal(size=(NUM_FRAMES, 46, 29)).astype(np.float32),
                "encoder_motion_anchor_rot6d_hist": rng.normal(size=(NUM_FRAMES, 46, 6)).astype(np.float32),
                "decoder_last_action_hist": rng.normal(size=(NUM_FRAMES, 10, 29)).astype(np.float32),
                # 8 timestamp arrays
                "timestamp_monotonic": np.array([10.1, 10.2, 10.3, 10.4], dtype=np.float64),
                "timestamp_realtime": np.array([1700.1, 1700.2, 1700.3, 1700.4], dtype=np.float64),
                "raw_timestamp_monotonic": np.array([10.05, 10.15, 10.25, 10.35], dtype=np.float64),
                "raw_timestamp_realtime": np.array([1700.05, 1700.15, 1700.25, 1700.35], dtype=np.float64),
                "consumed_timestamp_monotonic": np.array([10.1, 10.2, 10.3, 10.4], dtype=np.float64),
                "consumed_timestamp_realtime": np.array([1700.1, 1700.2, 1700.3, 1700.4], dtype=np.float64),
                "executed_source_timestamp_realtime": np.array([1700.09, 1700.19, 1700.29, 1700.39], dtype=np.float64),
                "executed_source_timestamp_monotonic": np.array([10.09, 10.19, 10.29, 10.39], dtype=np.float64),
                # 3 previously -1 counters + consumed_new_this_step + executed_source_frame_index
                "raw_frame_index": np.array([99, 100, 101, 102], dtype=np.int64),
                "consumed_control_step": np.array([1, 2, 3, 4], dtype=np.int64),
                "executed_source_control_step": np.array([0, 1, 2, 3], dtype=np.int64),
                "executed_source_frame_index": np.array([-1, 99, 100, 101], dtype=np.int64),
                "consumed_new_this_step": np.array([False, True, True, False], dtype=np.bool_),
            }
        )
        vla_action = rng.normal(size=(NUM_FRAMES, 40)).astype(np.float32)
        vla_action[0, 2] = 0.8
        vla_action[1, 0:2] = 0.0
        arrays["vla_action"] = vla_action
        arrays["vla_action_raw"] = vla_action + 0.1
        arrays["vla_action_executed"] = vla_action + 0.2
        arrays["vla_action_executed_raw"] = vla_action + 0.3
        arrays["robot_qpos_before_decimation"] = np.zeros((NUM_FRAMES, 29), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "sonic_full_source.npz"
            _write_npz(npz_path, arrays)
            provider = _make_sonic_provider(npz_path, replay_mode="direct_replay")
            provider._setup_local_replay()

            frames = []
            for frame_idx in range(NUM_FRAMES):
                # Mirror get_action() resetting consumed_new_this_step before _prepare_replay_frame
                provider._latest_consumed_new_this_step = False
                targets = provider._prepare_replay_frame(frame_idx)
                np.testing.assert_array_equal(targets, arrays["final_body_action_29dof"][frame_idx])
                if hasattr(provider, "_apply_replay_canonical_actions"):
                    provider._apply_replay_canonical_actions(frame_idx)
                provider.recording_manager.frame_count = frame_idx
                frames.append(
                    provider._collect_recording_data(
                        full_action=torch.zeros(43, dtype=torch.float32),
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

            # Verify inference_replay still returns None from _prepare_replay_frame
            inf_provider = _make_sonic_provider(npz_path, replay_mode="inference_replay")
            inf_provider._setup_local_replay()
            self.assertIsNone(inf_provider._prepare_replay_frame(0))

        check_keys = (
            "human_smpl_joints",
            "human_smpl_pose",
            "human_vr_position",
            "human_vr_orientation",
            "encoder_input",
            "encoder_smpl_joint_window",
            "encoder_anchor_window",
            "encoder_wrist_window",
            "encoder_motion_joint_pos_hist",
            "encoder_motion_joint_vel_hist",
            "encoder_motion_root_z_hist",
            "encoder_motion_anchor_rot6d_hist",
            "encoder_robot_joint_pos_hist",
            "encoder_robot_joint_vel_hist",
            "encoder_latent",
            "decoder_obs",
            "decoder_ang_vel_hist",
            "decoder_gravity_dir_hist",
            "decoder_last_action_hist",
            "decoder_raw_action",
            "decoder_target_action",
            "final_body_action_29dof_pre_delay",
            "vla_action_body_token",
            "timestamp_monotonic",
            "timestamp_realtime",
            "raw_timestamp_monotonic",
            "raw_timestamp_realtime",
            "consumed_timestamp_monotonic",
            "consumed_timestamp_realtime",
            "executed_source_timestamp_realtime",
            "executed_source_timestamp_monotonic",
            "raw_frame_index",
            "consumed_control_step",
            "executed_source_control_step",
            "executed_source_frame_index",
            "consumed_new_this_step",
            "vla_action",
            "vla_action_raw",
            "vla_action_executed",
            "vla_action_executed_raw",
        )
        for key in check_keys:
            np.testing.assert_array_equal(organized[key], arrays[key], err_msg=f"mismatch in {key}")

    def test_mimic_direct_replay_restores_controller_and_emits_aligned_vla_and_rerecord_fields(
        self,
    ) -> None:
        arrays = _mimic_source_arrays()
        ctrl_frames = [
            {
                "LeftController": {
                    "grip_binary": i in (1, 2),
                    "close_trigger_binary": i == 1,
                    "open_trigger_binary": i == 3,
                },
                "RightController": {
                    "grip_binary": i in (2, 3),
                    "close_trigger_binary": i == 2,
                    "open_trigger_binary": i == 0,
                },
            }
            for i in range(NUM_FRAMES)
        ]
        arrays["human_raw_controller_data_json"] = np.array([json.dumps(c) for c in ctrl_frames])
        arrays["human_recording_control_json"] = np.array(
            [json.dumps({"sequence": i, "command": "none", "active": True}) for i in range(NUM_FRAMES)]
        )
        arrays["frame_index"] = np.array([10, 11, 12, 13], dtype=np.int64)
        rng = np.random.default_rng(77)
        arrays["mimic_command"] = rng.normal(size=(NUM_FRAMES, 304)).astype(np.float32)
        arrays["mimic_policy"] = rng.normal(size=(NUM_FRAMES, 535)).astype(np.float32)
        arrays["mimic_policy_action"] = rng.normal(size=(NUM_FRAMES, 29)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "mimic_full_source.npz"
            _write_npz(npz_path, arrays)
            provider = _make_mimic_provider(npz_path)
            provider._setup_local_replay()

            frames = []
            for frame_idx in range(NUM_FRAMES):
                result = provider._run_replay_policy(frame_idx)
                provider.recording_manager.frame_count = frame_idx
                frame = provider._collect_recording_data(
                    full_action=torch.zeros(43, dtype=torch.float32),
                    target_joint_pos=result["target_joint_pos"],
                    body_effort_target=np.zeros(29, dtype=np.float32),
                    left_hand=None,
                    right_hand=None,
                    command=result["command"],
                    policy=result["policy"],
                    policy_action=result["policy_action"],
                )
                frames.append(frame)

            frames[-1]["rerecord_final_reward"] = 0.02
            frames[-1]["rerecord_max_reward"] = 1.0
            frames[-1]["rerecord_any_success"] = True

            organized = _organize_mimic_lite_episode(
                frames,
                timestamp_us=0,
                save_dir=None,
                task_name="test_task",
            )

        self.assertNotIn("env", organized)
        self.assertNotIn("episode_object_seed", organized)
        np.testing.assert_array_equal(organized["frame_index"], arrays["frame_index"])
        np.testing.assert_array_equal(organized["mimic_command"], arrays["mimic_command"])
        np.testing.assert_array_equal(organized["mimic_policy"], arrays["mimic_policy"])
        np.testing.assert_array_equal(organized["mimic_policy_action"], arrays["mimic_policy_action"])

        decoded_ctrl = [json.loads(str(s)) for s in organized["human_raw_controller_data_json"]]
        self.assertEqual(decoded_ctrl, ctrl_frames)
        decoded_rc = [json.loads(str(s)) for s in organized["human_recording_control_json"]]
        self.assertEqual(decoded_rc, [{"sequence": i, "command": "none", "active": True} for i in range(NUM_FRAMES)])

        np.testing.assert_array_equal(
            organized["pico_left_grip_binary"], np.array([False, True, True, False], dtype=np.bool_)
        )
        np.testing.assert_array_equal(
            organized["pico_right_grip_binary"], np.array([False, False, True, True], dtype=np.bool_)
        )
        np.testing.assert_array_equal(
            organized["pico_left_close_trigger_binary"], np.array([False, True, False, False], dtype=np.bool_)
        )
        np.testing.assert_array_equal(
            organized["pico_right_close_trigger_binary"], np.array([False, False, True, False], dtype=np.bool_)
        )
        np.testing.assert_array_equal(
            organized["pico_left_open_trigger_binary"], np.array([False, False, False, True], dtype=np.bool_)
        )
        np.testing.assert_array_equal(
            organized["pico_right_open_trigger_binary"], np.array([True, False, False, False], dtype=np.bool_)
        )

        self.assertEqual(organized["vla_state"].shape, (NUM_FRAMES, 64))
        self.assertEqual(organized["vla_state_root_rot6d"].shape, (NUM_FRAMES, 6))
        self.assertEqual(organized["vla_state_dof_pos_29"].shape, (NUM_FRAMES, 29))
        self.assertEqual(organized["vla_state_dof_vel_29"].shape, (NUM_FRAMES, 29))
        self.assertEqual(organized["vla_action"].shape, (NUM_FRAMES, 40))
        self.assertEqual(organized["vla_action_root_xy_delta"].shape, (NUM_FRAMES, 2))
        self.assertEqual(organized["vla_action_root_z"].shape, (NUM_FRAMES, 1))
        self.assertEqual(organized["vla_action_root_rot6d"].shape, (NUM_FRAMES, 6))
        self.assertEqual(organized["vla_action_joint_pos_29"].shape, (NUM_FRAMES, 29))
        self.assertEqual(organized["vla_action_hand_binary"].shape, (NUM_FRAMES, 2))
        self.assertEqual(organized["vla_action_hand_binary_2"].shape, (NUM_FRAMES, 2))

        expected_hand_binary = np.stack(
            [
                organized["pico_left_grip_binary"].astype(np.float32),
                organized["pico_right_grip_binary"].astype(np.float32),
            ],
            axis=1,
        )
        np.testing.assert_array_equal(organized["vla_action_hand_binary"], expected_hand_binary)
        np.testing.assert_array_equal(organized["vla_action_hand_binary_2"], expected_hand_binary)
        np.testing.assert_array_equal(organized["vla_action"][:, 38:40], expected_hand_binary)
        np.testing.assert_array_equal(organized["vla_action_joint_pos_29"], arrays["human_raw_joint_pos"])
        np.testing.assert_allclose(
            organized["vla_action_root_xy_delta"][1:],
            arrays["human_raw_body_pos"][1:, :2] - arrays["human_raw_body_pos"][:-1, :2],
            atol=1e-6,
        )
        self.assertAlmostEqual(float(organized["rerecord_final_reward"]), 0.02, places=6)
        self.assertAlmostEqual(float(organized["rerecord_max_reward"]), 1.0, places=6)
        self.assertTrue(bool(organized["rerecord_any_success"]))

    def test_replay_state_restorer_propagates_episode_object_seed(self) -> None:
        class _DummyAsset:
            def __init__(self) -> None:
                self.data = SimpleNamespace(
                    default_root_state=torch.zeros(1, 13, dtype=torch.float32),
                    root_state_w=torch.zeros(1, 13, dtype=torch.float32),
                )
                self.writes = 0

            def write_root_state_to_sim(self, state, env_ids=None) -> None:
                self.writes += 1

        class _DummyScene:
            def __init__(self, assets: dict[str, _DummyAsset]) -> None:
                self._assets = assets

            def keys(self):
                return self._assets.keys()

            def __getitem__(self, key):
                return self._assets[key]

            def write_data_to_sim(self) -> None:
                pass

        # Case 1: scene_keys-only explicit restore (like HOI_football / HSI_sit_sofa)
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "football_src.npz"
            _write_npz(
                npz_path,
                {
                    "episode_object_seed": np.array(123456789, dtype=np.int64),
                    "episode_object_seed_source": np.array("time"),
                    "episode_init_env_obj_football_position": np.array([1.0, 2.0, 0.1], dtype=np.float32),
                },
            )
            football = _DummyAsset()
            env_cfg = SimpleNamespace(
                deterministic_object_resets=[
                    {"record_name": "football", "scene_keys": ["football"]},
                ]
            )
            env = SimpleNamespace(num_envs=1, device="cpu", cfg=env_cfg, scene=_DummyScene({"football": football}))
            ReplayStateRestorer(str(npz_path)).restore_if_needed(env)
            self.assertEqual(
                get_current_episode_object_seed_info(env_cfg),
                {"seed": 123456789, "source": "time"},
            )

        # Case 2: task-specific restore returns early without setting seed (like HSI_boxing)
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "boxing_src.npz"
            _write_npz(
                npz_path,
                {
                    "episode_object_seed": np.array(987654321, dtype=np.int64),
                    "episode_object_seed_source": np.array("env_seed"),
                    "episode_init_env_obj_boxing_target_position": np.array([0.0, 1.0, 1.2], dtype=np.float32),
                },
            )
            env_cfg = SimpleNamespace(
                recordable_env_objects=[
                    {"record_name": "boxing_target", "prim_paths": ["/World/envs/env_{env_idx}/BoxingTarget"]},
                ],
                restore_replay_initial_env_state=lambda *args, **kwargs: {"boxing_target"},
            )
            env = SimpleNamespace(num_envs=1, device="cpu", cfg=env_cfg, scene=_DummyScene({}))
            ReplayStateRestorer(str(npz_path)).restore_if_needed(env)
            self.assertEqual(
                get_current_episode_object_seed_info(env_cfg),
                {"seed": 987654321, "source": "env_seed"},
            )

        # Case 3: negative or missing seed does NOT overwrite with -1
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "neg_seed.npz"
            _write_npz(
                npz_path,
                {
                    "episode_object_seed": np.array(-1, dtype=np.int64),
                    "episode_object_seed_source": np.array(""),
                },
            )
            env_cfg = SimpleNamespace(deterministic_object_resets=[])
            env = SimpleNamespace(num_envs=1, device="cpu", cfg=env_cfg, scene=_DummyScene({}))
            ReplayStateRestorer(str(npz_path)).restore_if_needed(env)
            self.assertEqual(
                get_current_episode_object_seed_info(env_cfg),
                {"seed": None, "source": ""},
            )

    def test_source_field_passthrough_and_schema_validator(self) -> None:
        from action_provider.rerecord_core import (
            COMMON_ROBOT_KEYS,
            COMMON_VLA_ACTION_KEYS,
            COMMON_VLA_STATE_KEYS,
            PICO_BINARY_KEYS,
            SourceFieldPassthrough,
            validate_episode_dict,
        )

        source_npz = {
            "encoder_latent": np.arange(NUM_FRAMES * 4, dtype=np.float32).reshape(NUM_FRAMES, 4) + 1.0,
            "raw_frame_index": np.arange(NUM_FRAMES, dtype=np.int64) + 10,
            "timestamp_monotonic": np.linspace(1.0, 2.0, NUM_FRAMES, dtype=np.float64),
        }
        pt = SourceFieldPassthrough.from_npz(
            source_npz,
            ("encoder_latent", "raw_frame_index", "timestamp_monotonic", "missing_optional"),
        )
        self.assertEqual(
            pt.present_keys(),
            ("encoder_latent", "raw_frame_index", "timestamp_monotonic"),
        )
        sliced = pt.slice_frame(2)
        np.testing.assert_allclose(sliced["encoder_latent"], source_npz["encoder_latent"][2])
        self.assertEqual(int(sliced["raw_frame_index"]), 12)

        valid_ep: dict[str, np.ndarray] = {
            "schema_version": np.array("sonic_episode_v4_multicam"),
            "num_frames": np.array(NUM_FRAMES, dtype=np.int32),
            "episode_object_seed": np.array(42, dtype=np.int64),
            **source_npz,
        }
        for key in COMMON_ROBOT_KEYS:
            valid_ep[key] = np.zeros((NUM_FRAMES, 3), dtype=np.float32)
        for key in PICO_BINARY_KEYS:
            valid_ep[key] = np.zeros((NUM_FRAMES,), dtype=np.bool_)
        for key in COMMON_VLA_STATE_KEYS:
            valid_ep[key] = np.zeros((NUM_FRAMES, 64), dtype=np.float32)
        for key in COMMON_VLA_ACTION_KEYS:
            valid_ep[key] = np.zeros((NUM_FRAMES, 40), dtype=np.float32)

        self.assertEqual(
            validate_episode_dict(
                valid_ep,
                backend="sonic",
                source_npz=source_npz,
                passthrough_keys=("encoder_latent", "raw_frame_index", "timestamp_monotonic"),
            ),
            [],
        )

        # Silent zero-fill / -1 collapse and invalid seed MUST be caught
        broken_ep = dict(valid_ep)
        broken_ep["encoder_latent"] = np.zeros_like(source_npz["encoder_latent"])
        broken_ep["raw_frame_index"] = np.full((NUM_FRAMES,), -1, dtype=np.int64)
        broken_ep["episode_object_seed"] = np.array(-1, dtype=np.int64)
        errors = validate_episode_dict(
            broken_ep,
            backend="sonic",
            source_npz=source_npz,
            passthrough_keys=("encoder_latent", "raw_frame_index"),
        )
        self.assertTrue(any("collapsed to all-zero: encoder_latent" in e for e in errors), errors)
        self.assertTrue(any("collapsed to all -1: raw_frame_index" in e for e in errors), errors)
        self.assertTrue(any("invalid episode_object_seed=-1" in e for e in errors), errors)

    def test_sonic_and_mimic_direct_replay_passthrough_session_markers(self) -> None:
        markers = {
            "episode_id": np.array(77, dtype=np.int64),
            "reset_requested": np.array([False, False, False, True], dtype=np.bool_),
            "reset_completed": np.array([True, False, False, False], dtype=np.bool_),
            "save_triggered": np.array([False, False, False, True], dtype=np.bool_),
            "recording_command": np.array(["start", "none", "none", "save"]),
        }
        # SONIC
        with tempfile.TemporaryDirectory() as tmp_dir:
            src_path = Path(tmp_dir) / "sonic_markers.npz"
            payload = _sonic_source_arrays()
            payload.update(markers)
            _write_npz(src_path, payload)
            provider = _make_sonic_provider(src_path, "direct_replay")
            provider._setup_local_replay()
            frames = []
            for i in range(NUM_FRAMES):
                target = provider._prepare_replay_frame(i)
                frames.append(
                    provider._collect_recording_data(
                        full_action=torch.zeros(43, dtype=torch.float32),
                        sonic_targets=target,
                        body_effort_target=np.zeros(29, dtype=np.float32),
                    )
                )
            org = _organize_sonic_episode(frames, timestamp_us=1)
            self.assertEqual(int(np.asarray(org["episode_id"]).item()), 77)
            for k in ("reset_requested", "reset_completed", "save_triggered", "recording_command"):
                np.testing.assert_array_equal(org[k], markers[k])

        # MimicLite
        with tempfile.TemporaryDirectory() as tmp_dir:
            src_path = Path(tmp_dir) / "mimic_markers.npz"
            payload = _mimic_source_arrays()
            payload.update(markers)
            _write_npz(src_path, payload)
            provider = _make_mimic_provider(src_path, "direct_replay")
            provider._setup_local_replay()
            frames = []
            for i in range(NUM_FRAMES):
                provider._apply_replay_reference_state(i)
                provider._replay_cursor = i + 1
                frames.append(
                    provider._collect_recording_data(
                        full_action=torch.zeros(43, dtype=torch.float32),
                        target_joint_pos=np.zeros(29, dtype=np.float32),
                        body_effort_target=np.zeros(29, dtype=np.float32),
                        left_hand=np.zeros(7, dtype=np.float32),
                        right_hand=np.zeros(7, dtype=np.float32),
                        command=np.zeros(304, dtype=np.float32),
                        policy=np.zeros(535, dtype=np.float32),
                        policy_action=np.zeros(29, dtype=np.float32),
                    )
                )
            org = _organize_mimic_lite_episode(frames, timestamp_us=1)
            self.assertEqual(int(np.asarray(org["episode_id"]).item()), 77)
            for k in ("reset_requested", "reset_completed", "save_triggered", "recording_command"):
                np.testing.assert_array_equal(org[k], markers[k])


try:
    import action_provider.action_provider_wh_twist2 as _TWIST2_MOD
except Exception:
    _TWIST2_MOD = None


@unittest.skipUnless(_TWIST2_MOD is not None, "requires unitree_sim_env (redis/dds)")
class Twist2WorldCameraSchemaTests(unittest.TestCase):
    def test_organize_twist2_episode_data_writes_world_camera_stream(self) -> None:
        from unittest import mock

        num_frames = 2
        frames = [
            {
                "task": "Isaac-Move-PickPlace-Box-G129-Dex3-Wholebody",
                "human": {
                    "hand_control": {
                        "left": np.zeros(7, dtype=np.float32),
                        "right": np.zeros(7, dtype=np.float32),
                        "neck": np.zeros(2, dtype=np.float32),
                    },
                    "controller_binary": {},
                    "smplx_data_before_gmr": None,
                    "human_info": None,
                },
                "robot": {
                    "qpos_before_decimation": np.zeros(29, dtype=np.float32),
                    "qvel_before_decimation": np.zeros(29, dtype=np.float32),
                    "root_position": np.zeros(3, dtype=np.float32),
                    "root_orientation": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "root_lin_vel_local": np.zeros(3, dtype=np.float32),
                    "root_ang_vel_local": np.zeros(3, dtype=np.float32),
                    "root_lin_vel_world": np.zeros(3, dtype=np.float32),
                    "root_ang_vel_world": np.zeros(3, dtype=np.float32),
                    "twist2_inference_qpos": np.zeros(29, dtype=np.float32),
                    "action_mimic": np.zeros(35, dtype=np.float32),
                    "observation": {"obs_buf": np.zeros(1432, dtype=np.float32), "semantics": {}},
                    "vla_state": np.zeros(64, dtype=np.float32),
                    "vla_action": np.zeros(40, dtype=np.float32),
                    "vision": {
                        "rgb": np.zeros((4, 4, 3), dtype=np.uint8),
                        "depth": np.zeros((4, 4, 1), dtype=np.float16),
                        "world_rgb": np.full((4, 4, 3), 127, dtype=np.uint8),
                        "world_depth": np.full((4, 4, 1), 2.0, dtype=np.float16),
                        "left_wrist_rgb": None,
                        "left_wrist_depth": None,
                        "right_wrist_rgb": None,
                        "right_wrist_depth": None,
                    },
                },
                "system": {"control_frequency": 50.0, "decimation": 4, "physics_dt": 0.005, "timestamp": 1.0},
            }
            for _ in range(num_frames)
        ]
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch.object(
            _TWIST2_MOD, "write_rgb_video_mp4", return_value=num_frames
        ):
            organized = _TWIST2_MOD.organize_twist2_episode_data(
                frames, timestamp_us=123, save_dir=tmp_dir, task_name="test_task"
            )
        self.assertEqual(str(organized["schema_version"].item()), "twist2_episode_v3_multicam")
        for key in (
            "vision_world_rgb_video_path",
            "vision_world_rgb_video_fps",
            "vision_world_rgb_video_num_frames",
            "vision_world_frame_indices",
            "vision_world_depth",
        ):
            self.assertIn(key, organized)
        np.testing.assert_array_equal(organized["vision_world_frame_indices"], np.array([0, 1], dtype=np.int32))


if __name__ == "__main__":
    unittest.main()
