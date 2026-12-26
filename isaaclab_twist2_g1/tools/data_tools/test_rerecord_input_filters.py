from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_ISAACLAB_ROOT = _THIS_DIR.parents[1]
if str(_ISAACLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_ISAACLAB_ROOT))

from tools.data_tools.rerecord import (
    MANIFEST_FILENAME,
    build_sim_command,
    build_worker_runtime_config,
    detect_backend_from_npz,
    discover_jobs,
    main as rerecord_main,
    resolve_env_config,
)


TASK_BOX = "Isaac-Move-PickPlace-Box-G129-Dex3-Wholebody"


def _write_min_npz(path: Path, *, schema_version: str, task: str = TASK_BOX, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=np.array(schema_version),
        task=np.array(task),
        **extra,
    )


class RerecordUnifiedPackageTests(unittest.TestCase):
    def test_discover_jobs_skips_temp_bad_and_multicam_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            source_root = tmp_path / "sonic"
            source_root.mkdir()
            config_dir = tmp_path / "configs"
            config_dir.mkdir()
            (config_dir / "pickplace_box_sonic.yaml").write_text("dummy: true\n", encoding="utf-8")

            good_file = source_root / "ok.npz"
            _write_min_npz(good_file, schema_version="sonic_episode_v3")
            (source_root / "broken.npz").write_bytes(b"not-a-zip")
            (source_root / "leftover_temp.npz").write_bytes(b"partial")
            nested_mc = source_root / "foo_multicam_rerecord" / "already.npz"
            _write_min_npz(nested_mc, schema_version="sonic_episode_v4_multicam")

            jobs = discover_jobs(
                [source_root],
                backend="sonic",
                config_dir=config_dir,
            )

            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].source_file.resolve(), good_file.resolve())
            self.assertEqual(jobs[0].backend, "sonic")

    def test_discover_jobs_auto_detects_mixed_backends_and_resumes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            raw_root = tmp_path / "raw"
            config_dir = tmp_path / "configs"
            config_dir.mkdir()
            (config_dir / "pickplace_box_sonic.yaml").write_text("dummy: true\n", encoding="utf-8")
            (config_dir / "pickplace_box_twist2.yaml").write_text("dummy: true\n", encoding="utf-8")

            sonic_ep = raw_root / "sonic" / "ep1.npz"
            twist2_ep = raw_root / "twist2" / "ep2.npz"
            mimic_ep = raw_root / "mimic_lite" / "ep3.npz"
            _write_min_npz(sonic_ep, schema_version="sonic_episode_v3")
            _write_min_npz(twist2_ep, schema_version="twist2_episode_v2")
            _write_min_npz(mimic_ep, schema_version="mimic_lite_episode_v1")

            self.assertEqual(detect_backend_from_npz(sonic_ep), "sonic")
            self.assertEqual(detect_backend_from_npz(twist2_ep), "twist2")
            self.assertEqual(detect_backend_from_npz(mimic_ep), "mimic_lite")

            output_root = tmp_path / "raw_multicam_rerecord"
            output_root.mkdir()
            (output_root / MANIFEST_FILENAME).write_text(
                json.dumps({"status": "success", "source": str(sonic_ep.resolve())}) + "\n",
                encoding="utf-8",
            )

            jobs = discover_jobs(
                [raw_root],
                backend="auto",
                config_dir=config_dir,
            )
            self.assertEqual([j.backend for j in jobs], ["mimic_lite", "twist2"])
            self.assertEqual(jobs[0].env_config.name, "pickplace_box_sonic.yaml")
            self.assertEqual(jobs[1].env_config.name, "pickplace_box_twist2.yaml")

            # Overwrite ignores manifest and returns all 3
            all_jobs = discover_jobs(
                [raw_root],
                backend="auto",
                overwrite=True,
                config_dir=config_dir,
            )
            self.assertEqual(len(all_jobs), 3)

    def test_include_and_exclude_patterns_and_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            src = tmp_path / "twist2"
            cfg = tmp_path / "configs"
            cfg.mkdir()
            (cfg / "pickplace_box_twist2.yaml").write_text("dummy: true\n", encoding="utf-8")
            for name in ("keep_a.npz", "keep_b.npz", "drop_c.npz"):
                _write_min_npz(src / name, schema_version="twist2_episode_v2")

            jobs = discover_jobs(
                [src],
                backend="twist2",
                include_patterns=["keep_*.npz"],
                exclude_patterns=["*b.npz"],
                config_dir=cfg,
            )
            self.assertEqual([j.source_file.name for j in jobs], ["keep_a.npz"])

            limited = discover_jobs(
                [src],
                backend="twist2",
                limit=2,
                config_dir=cfg,
            )
            self.assertEqual(len(limited), 2)

    def test_resolve_env_config_uses_convention_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = Path(tmp_dir)
            expected = cfg / "custom_task_sonic.yaml"
            expected.write_text("dummy: true\n", encoding="utf-8")
            resolved = resolve_env_config(
                "Isaac-Move-Custom-Task-G129-Dex3-Wholebody",
                "sonic",
                config_dir=cfg,
            )
            self.assertEqual(resolved, expected.resolve())

    def test_build_sim_command_camera_flags_and_ports(self) -> None:
        runtime_config = build_worker_runtime_config(
            worker_index=0,
            image_port_base=5600,
            image_port_stride=10,
            process_id=4321,
            session_token="deadbeef",
        )
        command = build_sim_command(
            python_bin="/usr/bin/python",
            gmt_backend="sonic",
            replay_file=Path("/tmp/source.npz"),
            output_dir=Path("/tmp/output"),
            task_name=TASK_BOX,
            env_config_yaml=Path("/tmp/env.yaml"),
            runtime_config=runtime_config,
            replay_mode="direct_replay",
            task_runtime_profile="replay_compat",
            enable_perspective_camera=True,
            disable_front_camera=True,
            disable_wrist_cameras=True,
            disable_dex3=True,
            extra_backend_args=["--sonic_encoder_path", "/tmp/enc.onnx"],
            extra_sim_args=["--foo", "bar"],
        )
        self.assertIn("--enable_cameras", command)
        self.assertIn("--disable_front_camera", command)
        self.assertIn("--disable_wrist_cameras", command)
        self.assertNotIn("--enable_wrist_cameras", command)
        self.assertIn("--enable_perspective_camera", command)
        self.assertIn("--world_camera_port", command)
        self.assertIn("5601", command)
        self.assertIn("--sonic_encoder_path", command)
        self.assertEqual(command[-2:], ["--foo", "bar"])

    def test_cli_dry_run_auto_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            src = tmp_path / "ep.npz"
            _write_min_npz(src, schema_version="sonic_episode_v3")
            rc = rerecord_main(
                [
                    str(src),
                    "--backend",
                    "auto",
                    "--output-root",
                    str(tmp_path / "out"),
                    "--dry-run",
                    "--python-bin",
                    sys.executable,
                ]
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
