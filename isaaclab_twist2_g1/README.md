# IsaacLab TWIST2 G1

`isaaclab_twist2_g1/` contains the Isaac Lab environments, teleoperation and replay entrypoints, data collection utilities, evaluation scripts, and real-scene integration used by HumanoidArena. TWIST2 and SONIC remain the baseline backends; MimicLite supports teleoperation, data collection, and evaluation, while SONIC low-latency is currently evaluation-only.

## Start Here

- [Environment setup](../docs/04_environment_setup.md)
- [Teleoperation and recording](../docs/01_teleoperation.md)
- [Data processing](../docs/02_data_pipeline.md)
- [Evaluation](../docs/03_evaluation.md)
- [Archived real-scene experiments](../docs/archive/real_scene/README.md)

## Main Directories

- `action_provider/`: TWIST2, SONIC, and MimicLite control, recording, and replay logic.
- `tasks/`: Isaac Lab task definitions and environment configuration.
- `pico_server/`: Pico bridge and Redis/ZMQ data publishing.
- `image_server/`: camera streaming helpers.
- `tools/data_tools/`: rerecording and LeRobot conversion tools.
- `script/eval_scripts/`: single-run and batch evaluation launch scripts.
- `sim_runtime/`: the simulation entrypoint split into `cli`, `scene_setup`, `io_bridges`,
  `eval_video`, and `runner`; `sim_main.py` is a thin four-phase wrapper around it.
- `script/common/`: shared launch helpers (`launch_common.sh`, `runtime_paths.sh`).
- `compat/`: runtime shims for behaviour the pinned IsaacLab release gets wrong.

## Common Entrypoints

- `run_twist2.sh`: launch TWIST2 teleoperation and recording.
- `run_sonic.sh`: launch SONIC teleoperation and recording.
- `run_sonic_joint29.sh`: launch the canonical SONIC 29-joint recording route.
- `run_mimic_lite.sh`: launch MimicLite teleoperation and recording.
- `run_replay_twist2.sh` / `run_replay_sonic.sh` / `run_mimic_lite_replay.sh`: replay a
  recorded episode. All three require `REPLAY_FILE` and infer the task, backend, and
  env config from it: `REPLAY_FILE=/path/to/episode.npz bash run_replay_sonic.sh`.
- `run_rerecord.sh`: forwards to the unified `tools/data_tools/rerecord_multicam.py`
  CLI (`--backend auto|sonic|twist2|mimic_lite`, `--output-root`, `--overwrite`,
  `--dry-run`, `--stop-on-error` to abort on the first failure instead of finishing the batch).
- `run_sonic_teleop_server.sh` / `run_twist2_teleop_server.sh`: teleoperation server launchers.

All launch scripts share one runtime entry layer. `script/common/runtime_paths.sh`
resolves the conda env and interpreters, `script/common/launch_common.sh` holds the
task/YAML lookup, robot USD selection, Redis cleanup, and command assembly. Every
script supports `DRY_RUN=1` to print the command it would run and forwards extra
flags to `sim_main.py`.

For current canonical SONIC V3.1 data, start the GMR server with:

```bash
bash isaaclab_twist2_g1/run_twist2_teleop_server.sh \
  --target_backend sonic_joint29
```

Pair it with `run_sonic_joint29.sh`. `run_sonic_teleop_server.sh` is the normal pose-only SONIC server and does not accept `--target_backend`.

Maintained MimicLite and low-latency campaign evaluation entrypoints are:

```text
batch_test_scripts/batch_eval_mimic_lite_v3_1.sh
batch_test_scripts/batch_eval_0529_v3_1.sh
```

SONIC low-latency should currently be used for evaluation, not as a released collection format.

## Replay Modes

The backends share the `sim_main.py` replay entrypoint:

- `direct_replay`: execute targets stored in the recording.
- `inference_replay`: rerun backend inference from recorded model input or observations.

## Format and Protocol References

- [Scene randomization seed rules](docs/SCENE_RANDOMIZATION_SEED_RULES.md)
- [TWIST2 raw NPZ format](docs/TWIST2_DATA_FORMAT.md)
- [SONIC raw NPZ format](docs/SONIC_DATA_FORMAT.md)
- [LeRobot V3.1 dataset protocol](docs/UNITREE_G1_GMT_REFPOSE_V3_1_DATA_PROTOCOL.md)

Most launch scripts keep task, checkpoint, and path parameters near the top of the file. Update them for the target environment before launching. Tasks with randomized scene initialization must use one authoritative episode object seed.
