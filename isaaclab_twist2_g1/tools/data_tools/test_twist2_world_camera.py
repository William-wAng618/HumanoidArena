from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_ISAACLAB_ROOT = _THIS_DIR.parents[1]
if str(_ISAACLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_ISAACLAB_ROOT))

import action_provider.action_provider_wh_twist2 as twist2_mod


class Twist2WorldCameraSchemaTests(unittest.TestCase):
    def test_organize_twist2_episode_data_writes_world_camera_stream(self) -> None:
        num_frames = 2
        frames = []
        for _ in range(num_frames):
            frames.append(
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
                    "system": {
                        "control_frequency": 50.0,
                        "decimation": 4,
                        "physics_dt": 0.005,
                        "timestamp": 1.0,
                    },
                }
            )

        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch.object(
            twist2_mod, "write_rgb_video_mp4", return_value=num_frames
        ):
            organized = twist2_mod.organize_twist2_episode_data(
                frames,
                timestamp_us=123,
                save_dir=tmp_dir,
                task_name="test_task",
            )

        self.assertEqual(str(organized["schema_version"].item()), "twist2_episode_v3_multicam")
        self.assertIn("vision_world_rgb_video_path", organized)
        self.assertIn("vision_world_rgb_video_fps", organized)
        self.assertIn("vision_world_rgb_video_num_frames", organized)
        self.assertIn("vision_world_frame_indices", organized)
        self.assertIn("vision_world_depth", organized)
        np.testing.assert_array_equal(organized["vision_world_frame_indices"], np.array([0, 1], dtype=np.int32))


if __name__ == "__main__":
    unittest.main()
