from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from task_runtime_profiles import (
    OPEN_DOOR_DOOR_ASSET_VARIANT_ENV,
    OPEN_DOOR_DOOR_ASSET_VARIANT_INFERENCE_VALI,
    OPEN_DOOR_DOOR_ASSET_VARIANT_RECORDED_COMPAT,
    OPEN_DOOR_TASK,
    RUNTIME_CONTEXT_DIRECT_REPLAY,
    RUNTIME_CONTEXT_INFERENCE_REPLAY,
    RUNTIME_CONTEXT_LIVE_INFERENCE,
    RUNTIME_CONTEXT_RERECORD,
    TASK_RUNTIME_PROFILE_AUTO,
    TASK_RUNTIME_PROFILE_INFERENCE,
    TASK_RUNTIME_PROFILE_REPLAY_COMPAT,
    VISION_NAVI_TASK,
    apply_task_runtime_profile,
    detect_runtime_context,
    read_replay_recording_timestamp_us,
    resolve_open_door_door_usd_path,
    resolve_recording_aware_profile,
)


class TaskRuntimeProfilesTests(unittest.TestCase):
    def test_detect_runtime_context_prefers_rerecord(self) -> None:
        args = SimpleNamespace(
            record_during_replay=True,
            input_source="replay",
            replay_file="/tmp/episode.npz",
            replay_mode="inference_replay",
        )

        self.assertEqual(detect_runtime_context(args), RUNTIME_CONTEXT_RERECORD)

    def test_detect_runtime_context_resolves_replay_modes(self) -> None:
        direct_args = SimpleNamespace(
            record_during_replay=False,
            input_source="replay",
            replay_file="",
            replay_mode="direct_replay",
        )
        inference_args = SimpleNamespace(
            record_during_replay=False,
            input_source="",
            replay_file="/tmp/episode.npz",
            replay_mode="inference_replay",
        )
        live_args = SimpleNamespace(
            record_during_replay=False,
            input_source="",
            replay_file="",
            replay_mode="",
        )

        self.assertEqual(detect_runtime_context(direct_args), RUNTIME_CONTEXT_DIRECT_REPLAY)
        self.assertEqual(detect_runtime_context(inference_args), RUNTIME_CONTEXT_INFERENCE_REPLAY)
        self.assertEqual(detect_runtime_context(live_args), RUNTIME_CONTEXT_LIVE_INFERENCE)

    def test_apply_task_runtime_profile_open_door_live_inference(self) -> None:
        args = SimpleNamespace(
            task=OPEN_DOOR_TASK,
            task_runtime_profile=TASK_RUNTIME_PROFILE_AUTO,
            record_during_replay=False,
            input_source="",
            replay_file="",
            replay_mode="",
        )
        env: dict[str, str] = {}

        applied = apply_task_runtime_profile(args, env=env)

        self.assertEqual(applied.context, RUNTIME_CONTEXT_LIVE_INFERENCE)
        self.assertEqual(applied.profile, "inference")
        self.assertEqual(env["OPEN_DOOR_LATCH_DISABLE"], "0")
        # The door stays on AssetBaseCfg: ArticulationCfg moves the door frame and
        # gate, so re-enabling it needs a visual asset regression test first.
        self.assertEqual(env["OPEN_DOOR_SCENE_AS_ARTICULATION"], "0")
        self.assertEqual(env[OPEN_DOOR_DOOR_ASSET_VARIANT_ENV], OPEN_DOOR_DOOR_ASSET_VARIANT_INFERENCE_VALI)

    def test_apply_task_runtime_profile_open_door_inference_replay_uses_replay_compat(self) -> None:
        args = SimpleNamespace(
            task=OPEN_DOOR_TASK,
            task_runtime_profile=TASK_RUNTIME_PROFILE_AUTO,
            record_during_replay=False,
            input_source="replay",
            replay_file="/tmp/episode.npz",
            replay_mode="inference_replay",
        )
        env: dict[str, str] = {}

        applied = apply_task_runtime_profile(args, env=env)

        self.assertEqual(applied.context, RUNTIME_CONTEXT_INFERENCE_REPLAY)
        self.assertEqual(applied.profile, TASK_RUNTIME_PROFILE_REPLAY_COMPAT)
        self.assertEqual(env["OPEN_DOOR_LATCH_DISABLE"], "1")
        self.assertEqual(env["OPEN_DOOR_SCENE_AS_ARTICULATION"], "0")
        self.assertEqual(env[OPEN_DOOR_DOOR_ASSET_VARIANT_ENV], OPEN_DOOR_DOOR_ASSET_VARIANT_RECORDED_COMPAT)

    def test_resolve_open_door_door_usd_path_by_variant(self) -> None:
        project_root = "/tmp/HumanoidArena"

        inference_path = resolve_open_door_door_usd_path(
            project_root,
            OPEN_DOOR_DOOR_ASSET_VARIANT_INFERENCE_VALI,
        )
        replay_path = resolve_open_door_door_usd_path(
            project_root,
            OPEN_DOOR_DOOR_ASSET_VARIANT_RECORDED_COMPAT,
        )

        self.assertTrue(inference_path.endswith("model_door001_vali_gate_welded.usd"))
        self.assertTrue(replay_path.endswith("model_door001.usd"))

    def test_explicit_profile_on_unsupported_task_raises(self) -> None:
        args = SimpleNamespace(
            task="Isaac-Move-Football-Single-G129-Dex3-Wholebody",
            task_runtime_profile="replay_compat",
            record_during_replay=False,
            input_source="",
            replay_file="",
            replay_mode="",
        )

        with self.assertRaises(ValueError):
            apply_task_runtime_profile(args, env={})


class RecordingAwareProfileTests(unittest.TestCase):
    """Replay has to load the scene variant the episode was recorded with.

    open_door and vision_navi each ship two scene variants; replaying against the
    wrong one stays bit-exact until the robot touches the changed geometry, so a
    wrong pick looks like bad data instead of a configuration mismatch.
    """

    def _episode(self, tmp, timestamp_us, name="episode.npz"):
        path = os.path.join(tmp, name)
        if timestamp_us is None:
            np.savez(path, num_frames=np.array([1], dtype=np.int64))
        else:
            np.savez(path, save_timestamp_us=np.array([timestamp_us], dtype=np.int64))
        return path

    def test_reads_the_stamp_without_loading_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                read_replay_recording_timestamp_us(self._episode(tmp, 1789714756278439)),
                1789714756278439,
            )
            self.assertIsNone(read_replay_recording_timestamp_us(self._episode(tmp, None, "bare.npz")))
            self.assertIsNone(read_replay_recording_timestamp_us(os.path.join(tmp, "absent.npz")))
            self.assertIsNone(read_replay_recording_timestamp_us(""))

    def test_auto_follows_the_recording_date(self) -> None:
        cases = (
            (OPEN_DOOR_TASK, 1797046539330093, 1776662381932619),
            (VISION_NAVI_TASK, 1788945279133068, 1776476438549275),
        )
        for task, new_ts, old_ts in cases:
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(
                    resolve_recording_aware_profile(
                        task, self._episode(tmp, new_ts, "new.npz"), TASK_RUNTIME_PROFILE_AUTO),
                    TASK_RUNTIME_PROFILE_INFERENCE,
                )
                # "auto" leaves the context based replay_compat selection in place.
                self.assertEqual(
                    resolve_recording_aware_profile(
                        task, self._episode(tmp, old_ts, "old.npz"), TASK_RUNTIME_PROFILE_AUTO),
                    TASK_RUNTIME_PROFILE_AUTO,
                )

    def test_explicit_profile_and_plain_tasks_are_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            new = self._episode(tmp, 1797046539330093)
            self.assertEqual(
                resolve_recording_aware_profile(
                    OPEN_DOOR_TASK, new, TASK_RUNTIME_PROFILE_REPLAY_COMPAT),
                TASK_RUNTIME_PROFILE_REPLAY_COMPAT,
            )
            self.assertEqual(
                resolve_recording_aware_profile(
                    "Isaac-Move-Football-Single-G129-Dex3-Wholebody",
                    new,
                    TASK_RUNTIME_PROFILE_AUTO,
                ),
                TASK_RUNTIME_PROFILE_AUTO,
            )

    def test_apply_picks_the_variant_from_the_replay_file(self) -> None:
        """The seam every entrypoint shares: no explicit profile, decided from the npz."""
        with tempfile.TemporaryDirectory() as tmp:
            cases = (
                (self._episode(tmp, 1797046539330093, "new.npz"),
                 TASK_RUNTIME_PROFILE_INFERENCE, "0"),
                (self._episode(tmp, 1776662381932619, "old.npz"),
                 TASK_RUNTIME_PROFILE_REPLAY_COMPAT, "1"),
            )
            for path, profile, latch in cases:
                env: dict[str, str] = {}
                applied = apply_task_runtime_profile(
                    SimpleNamespace(
                        task=OPEN_DOOR_TASK,
                        task_runtime_profile=TASK_RUNTIME_PROFILE_AUTO,
                        record_during_replay=False,
                        input_source="replay",
                        replay_file=path,
                        replay_mode="direct_replay",
                    ),
                    env=env,
                )
                self.assertEqual(applied.profile, profile)
                self.assertEqual(env["OPEN_DOOR_LATCH_DISABLE"], latch)


if __name__ == "__main__":
    unittest.main()
