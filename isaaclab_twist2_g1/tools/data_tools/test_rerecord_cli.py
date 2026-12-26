"""Unified CPU unit tests for the rerecord CLI, discovery, and worker utilities."""

from __future__ import annotations

import json
import os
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

from image_server.shared_memory_utils import DEFAULT_SHM_NAME, SHM_NAME_ENV_VAR, resolve_shm_name
from tools.data_tools.rerecord import (
    MANIFEST_FILENAME,
    build_sim_command,
    build_worker_runtime_config,
    chunk_round_robin,
    detect_backend_from_npz,
    discover_jobs,
    format_rerecord_summary_entry,
    main as rerecord_main,
    move_tree_contents,
    resolve_env_config,
)
from tools.data_tools.rerecord.worker import append_text_log, reset_text_log

TASK_BOX = "Isaac-Move-PickPlace-Box-G129-Dex3-Wholebody"


def _write_min_npz(path: Path, *, schema_version: str, task: str = TASK_BOX) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, schema_version=np.array(schema_version), task=np.array(task))


class RerecordCliAndDiscoveryTests(unittest.TestCase):
    def test_discover_skips_temp_bad_and_multicam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            src = tmp / "sonic"
            cfg = tmp / "configs"
            cfg.mkdir()
            (cfg / "pickplace_box_sonic.yaml").write_text("dummy: true\n", encoding="utf-8")
            good = src / "ok.npz"
            _write_min_npz(good, schema_version="sonic_episode_v3")
            (src / "broken.npz").write_bytes(b"not-a-zip")
            (src / "leftover_temp.npz").write_bytes(b"partial")
            _write_min_npz(src / "foo_multicam_rerecord" / "already.npz", schema_version="sonic_episode_v4_multicam")

            jobs = discover_jobs([src], backend="sonic", config_dir=cfg)
            self.assertEqual([j.source_file.resolve() for j in jobs], [good.resolve()])
            self.assertEqual(jobs[0].backend, "sonic")

    def test_auto_detect_mixed_backends_and_manifest_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            raw = tmp / "raw"
            cfg = tmp / "configs"
            cfg.mkdir()
            (cfg / "pickplace_box_sonic.yaml").write_text("dummy: true\n", encoding="utf-8")
            (cfg / "pickplace_box_twist2.yaml").write_text("dummy: true\n", encoding="utf-8")
            sonic_ep = raw / "sonic" / "ep1.npz"
            twist2_ep = raw / "twist2" / "ep2.npz"
            mimic_ep = raw / "mimic_lite" / "ep3.npz"
            _write_min_npz(sonic_ep, schema_version="sonic_episode_v3")
            _write_min_npz(twist2_ep, schema_version="twist2_episode_v2")
            _write_min_npz(mimic_ep, schema_version="mimic_lite_episode_v1")

            self.assertEqual(detect_backend_from_npz(sonic_ep), "sonic")
            self.assertEqual(detect_backend_from_npz(twist2_ep), "twist2")
            self.assertEqual(detect_backend_from_npz(mimic_ep), "mimic_lite")

            out = tmp / "raw_multicam_rerecord"
            out.mkdir()
            (out / MANIFEST_FILENAME).write_text(
                json.dumps({"status": "success", "source": str(sonic_ep.resolve())}) + "\n",
                encoding="utf-8",
            )
            jobs = discover_jobs([raw], backend="auto", config_dir=cfg)
            self.assertEqual([j.backend for j in jobs], ["mimic_lite", "twist2"])
            self.assertEqual(len(discover_jobs([raw], backend="auto", overwrite=True, config_dir=cfg)), 3)

    def test_filters_limit_and_env_config_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            src = tmp / "twist2"
            cfg = tmp / "configs"
            cfg.mkdir()
            (cfg / "pickplace_box_twist2.yaml").write_text("dummy: true\n", encoding="utf-8")
            custom_yaml = cfg / "custom_task_sonic.yaml"
            custom_yaml.write_text("dummy: true\n", encoding="utf-8")
            for name in ("keep_a.npz", "keep_b.npz", "drop_c.npz"):
                _write_min_npz(src / name, schema_version="twist2_episode_v2")

            jobs = discover_jobs(
                [src], backend="twist2", include_patterns=["keep_*.npz"], exclude_patterns=["*b.npz"], config_dir=cfg
            )
            self.assertEqual([j.source_file.name for j in jobs], ["keep_a.npz"])
            self.assertEqual(len(discover_jobs([src], backend="twist2", limit=2, config_dir=cfg)), 2)
            self.assertEqual(
                resolve_env_config("Isaac-Move-Custom-Task-G129-Dex3-Wholebody", "sonic", config_dir=cfg),
                custom_yaml.resolve(),
            )

    def test_build_sim_command_and_cli_dry_run(self) -> None:
        rcfg = build_worker_runtime_config(
            worker_index=0, image_port_base=5600, image_port_stride=10, process_id=4321, session_token="deadbeef"
        )
        cmd = build_sim_command(
            python_bin="/usr/bin/python",
            gmt_backend="sonic",
            replay_file=Path("/tmp/source.npz"),
            output_dir=Path("/tmp/output"),
            task_name=TASK_BOX,
            env_config_yaml=Path("/tmp/env.yaml"),
            runtime_config=rcfg,
            replay_mode="direct_replay",
            task_runtime_profile="replay_compat",
            enable_perspective_camera=True,
            disable_front_camera=True,
            disable_wrist_cameras=True,
            disable_dex3=True,
            extra_backend_args=["--sonic_encoder_path", "/tmp/enc.onnx"],
            extra_sim_args=["--foo", "bar"],
        )
        for flag in ("--enable_cameras", "--disable_front_camera", "--disable_wrist_cameras", "--enable_perspective_camera", "5601", "--sonic_encoder_path"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--enable_wrist_cameras", cmd)
        self.assertEqual(cmd[-2:], ["--foo", "bar"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            src = tmp / "ep.npz"
            _write_min_npz(src, schema_version="sonic_episode_v3")
            rc = rerecord_main(
                [str(src), "--backend", "auto", "--output-root", str(tmp / "out"), "--dry-run", "--python-bin", sys.executable]
            )
            self.assertEqual(rc, 0)


class RerecordWorkerUtilsTests(unittest.TestCase):
    def test_resolve_shm_name_prefers_explicit_then_env(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(SHM_NAME_ENV_VAR, None)
            self.assertEqual(resolve_shm_name(), DEFAULT_SHM_NAME)
            os.environ[SHM_NAME_ENV_VAR] = "env_shm_name"
            self.assertEqual(resolve_shm_name(), "env_shm_name")
            self.assertEqual(resolve_shm_name("explicit_shm_name"), "explicit_shm_name")

    def test_worker_runtime_ports_chunk_move_and_logs(self) -> None:
        cfg0 = build_worker_runtime_config(
            worker_index=0, image_port_base=5600, image_port_stride=10, shm_prefix="custom_shm", process_id=4321, session_token="deadbeef"
        )
        cfg1 = build_worker_runtime_config(
            worker_index=1, image_port_base=5600, image_port_stride=10, shm_prefix="custom_shm", process_id=4321, session_token="deadbeef"
        )
        self.assertEqual((cfg0.image_zmq_port, cfg0.world_camera_port, cfg0.left_wrist_camera_port, cfg0.right_wrist_camera_port), (5600, 5601, 5602, 5603))
        self.assertEqual((cfg1.image_zmq_port, cfg1.left_wrist_camera_port), (5610, 5612))
        self.assertEqual(cfg0.shm_name, "custom_shm_w00_p4321_deadbeef")
        self.assertTrue(cfg0.image_redis_key_prefix.endswith(cfg0.runtime_tag))
        self.assertTrue(cfg1.image_dds_topic.endswith(cfg1.runtime_tag))
        self.assertEqual(chunk_round_robin(list(range(7)), 3), [[0, 3, 6], [1, 4], [2, 5]])

        entry = format_rerecord_summary_entry(
            index=2, total_jobs=17, source_file="/tmp/source.npz", output_dir="/tmp/out",
            log_path="/tmp/out/logs/source.log", status="success", rerecorded_npz="/tmp/out/result.npz",
            final_reward=0.02, max_reward=0.04, any_success=True,
        )
        self.assertIn("success -> /tmp/out/result.npz final_reward=0.0200 max_reward=0.0400 any_success=true", entry)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            src_dir, dst_dir = tmp / "src", tmp / "dst"
            (src_dir / "videos").mkdir(parents=True)
            (dst_dir / "videos").mkdir(parents=True)
            (src_dir / "episode.npz").write_bytes(b"npz")
            (src_dir / "videos" / "front.mp4").write_bytes(b"front")
            (dst_dir / "videos" / "existing.mp4").write_bytes(b"existing")
            move_tree_contents(src_dir, dst_dir)
            self.assertEqual((dst_dir / "episode.npz").read_bytes(), b"npz")
            self.assertEqual((dst_dir / "videos" / "front.mp4").read_bytes(), b"front")
            self.assertEqual(list(src_dir.iterdir()), [])

            log_path = tmp / "rerecord_conversion.log"
            reset_text_log(log_path, header_lines=["header"])
            append_text_log(log_path, "line1")
            append_text_log(log_path, "line2\n")
            self.assertEqual(log_path.read_text(encoding="utf-8"), "header\nline1\nline2\n")


if __name__ == "__main__":
    unittest.main()
