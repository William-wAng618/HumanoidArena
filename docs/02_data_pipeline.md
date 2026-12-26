# Data Pipeline

This guide describes the recording data path used by HumanoidArena: live recordings, replay, rerecord, NPZ inspection, and conversion into LeRobot-compatible training data.

## 1. Data Flow

The maintained data flow is:

```text
teleoperation -> NPZ recording -> replay / rerecord -> multicam data -> LeRobot dataset
```

The repository keeps code and small examples in git. Large generated datasets should be published through the Hugging Face dataset release.

## 2. NPZ Recording Format

TWIST2 and SONIC recordings use `.npz` containers. The exact keys depend on the backend and recording profile.

Reference documents:

- [TWIST2 data format](../isaaclab_twist2_g1/docs/TWIST2_DATA_FORMAT.md)
- [SONIC data format](../isaaclab_twist2_g1/docs/SONIC_DATA_FORMAT.md)
- [LeRobot V3.1 format](../isaaclab_twist2_g1/docs/UNITREE_G1_GMT_REFPOSE_V3_1_DATA_PROTOCOL.md)

For a quick local inspection:

```bash
python - <<'PY'
import numpy as np
path = "/path/to/recording.npz"
data = np.load(path, allow_pickle=True)
for key in data.files:
    value = data[key]
    print(key, getattr(value, "shape", None), value.dtype if hasattr(value, "dtype") else type(value))
PY
```

## 3. Replay

Use replay to validate a recorded `.npz` without creating a new dataset.

Replay and video capture are best run on a workstation with a working Isaac Sim rendering interface. Headless execution is not recommended for release validation, especially when cameras or video recording are enabled.

All replay launchers take the episode through `REPLAY_FILE`. They read the task and
backend from the npz metadata, so the same command works for any task:

```bash
REPLAY_FILE=/path/to/episode.npz bash isaaclab_twist2_g1/run_replay_twist2.sh
REPLAY_FILE=/path/to/episode.npz bash isaaclab_twist2_g1/run_replay_sonic.sh
REPLAY_FILE=/path/to/episode.npz bash isaaclab_twist2_g1/run_mimic_lite_replay.sh
```

Useful knobs, all settable in front of the command:

| Variable | Effect |
| --- | --- |
| `DRY_RUN=1` | print the assembled `sim_main.py` command and exit |
| `EVAL_VIDEO_PATH=/tmp/x.mp4` | record the front camera while replaying |
| `EVAL_VIDEO_CAMERA=world` | with `EVAL_VIDEO_PATH`, record the scene's third-person camera instead of the front camera |
| `EXIT_WHEN_REPLAY_COMPLETE=1` | stop at end of episode instead of idling |
| `ENV_CONFIG_YAML=...` | override the inferred per-task config |
| `TASK_NAME=...` | override the task read from the npz |

Extra `sim_main.py` flags go after the script name, e.g.
`... run_replay_sonic.sh --max_steps 30`.

For direct SONIC replay, pass the target recording through `--replay_file`:

```bash
python isaaclab_twist2_g1/sim_main.py \
  --device cpu \
  --env_config_yaml isaaclab_twist2_g1/tasks/common_env_config/opendoor_sonic.yaml \
  --task Isaac-Move-Open-Door-G129-Dex3-Wholebody \
  --robot_type g129 \
  --input_source replay \
  --gmt_backend sonic \
  --replay_file /path/to/open_door_sonic_recording.npz \
  --replay_mode direct_replay \
  --enable_cameras \
  --enable_dex3_dds \
  --seed 42
```

Common replay modes:

```text
direct_replay
inference_replay
```

## 4. Rerecord

Use rerecord to regenerate observations, cameras, or normalized outputs from existing recordings.

Rerecord depends on simulator rendering and camera capture. Run it on a machine with a visual/rendering-capable Isaac Sim setup; headless containers may stall or skip camera outputs depending on the deployment.

Unified wrapper (forwards all arguments to `tools/data_tools/rerecord_multicam.py`):

```bash
UNITREE_SIM_PYTHON=/home/dreams/miniconda3/envs/unitree_sim_env/bin/python \
bash isaaclab_twist2_g1/run_rerecord.sh \
  --backend auto \
  --parallel-jobs 4 \
  /path/to/raw_root
```

Unified CLI (supports `--backend auto|sonic|twist2|mimic_lite`, `--output-root`, `--overwrite`, `--dry-run`, `--stop-on-error`):

```bash
python isaaclab_twist2_g1/tools/data_tools/rerecord_multicam.py \
  --backend sonic \
  --parallel-jobs 1 \
  /path/to/sonic_source_root
```

TWIST2 rerecord with perspective (`vision_world_*`) camera:

```bash
python isaaclab_twist2_g1/tools/data_tools/rerecord_multicam.py \
  --backend twist2 \
  --enable-perspective-camera \
  --parallel-jobs 1 \
  /path/to/twist2_input_root
```

MimicLite rerecord (writes aligned `vla_state`/`vla_action`, `pico_*_binary`, and native `rerecord_*` metrics):

```bash
python isaaclab_twist2_g1/tools/data_tools/rerecord_multicam.py \
  --backend mimic_lite \
  --parallel-jobs 1 \
  /path/to/mimic_lite_source_root
```

Open-door SONIC rerecord with perspective camera only:

```bash
python isaaclab_twist2_g1/tools/data_tools/rerecord_multicam.py \
  --backend sonic \
  --enable-perspective-camera \
  --disable-front-camera \
  --disable-wrist-cameras \
  --parallel-jobs 1 \
  --overwrite \
  ${ISAACLAB_ROOT}/recording_data/perspective-use/
```

## 5. Convert NPZ to LeRobot

The conversion entrypoint depends on the exact dataset release layout. Use the maintained converter under `isaaclab_twist2_g1/tools/data_tools/` when preparing the public Hugging Face dataset.

Recommended checklist before conversion:

- Replay a sample of each task successfully.
- Verify camera views and timestamps after rerecord.
- Confirm train/validation split policy.
- Confirm task names and episode metadata match the Hugging Face dataset card.
- Keep raw and multicam release plans separate from the git commit.

After conversion, validate the dataset from the `lerobot` environment:

```bash
cd lerobot
PYTHONPATH=src python - <<'PY'
import lerobot
print("lerobot import ok")
PY
```

## 6. Release Notes for Data

The README release checklist tracks these data artifacts separately:

- LeRobot dataset: released.
- Model checkpoints: released.
- Raw data: planned.
- Multicam data: planned.

Large data artifacts should remain outside this git repository and be linked from the README.
