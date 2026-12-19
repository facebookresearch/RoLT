# LIBERO

Qwen3.5-4B fine-tuned to write 8-step end-effector plans as text (keyframes of the commanded path, tolerance 25 mm),
from 2 cameras x 2 history frames (0.4 s apart), 256 x 256 images, no proprioception in the prompt.

One command per step: `bash scripts/setup.sh <train|serve|libero>`, `bash scripts/train.sh libero`,
`bash scripts/eval.sh libero [checkpoint]`. The sections below are what they run.

## Install

Three environments: training (`envs/train`, Python 3.10), vLLM serving (`envs/serve`, Python 3.12) and the LIBERO
simulator (`envs/libero`, Python 3.10, LIBERO cloned into `third_party/LIBERO`). The evaluator runs in the simulator
environment and starts the vLLM server with the serving environment's python; the two talk over a Unix socket.
Rendering uses EGL (`MUJOCO_GL=egl`). LIBERO's path config is written to `$LIBERO_CONFIG_PATH` (default
`/tmp/libero_config`) when missing.

## Data

`physical-intelligence/libero` (LeRobot format; 1,693 episodes, 273,465 frames at 10 fps), read as is:

```bash
hf download physical-intelligence/libero --repo-type dataset --local-dir data/libero
```

The first training run converts the parquet files into the `datasets` cache (~33 GB under
`~/.cache/huggingface/datasets`, or `$HF_DATASETS_CACHE`).

## Training

| Config | Init | Global batch | Steps | Peak LR | Warmup |
|---|---|---|---|---|---|
| `configs/libero/k0.yaml` | `Qwen/Qwen3.5-4B` | 384 | 5,000 | 2.45e-4 | 500 |
| `configs/libero/k2_forced_start.yaml` | `outputs/libero_k0/final` | 384 | 3,000 | 1.25e-4 | 100 |

```bash
torchrun --nproc-per-node 8 scripts/train_libero.py --config configs/libero/k0.yaml \
    --per_device_train_batch_size 24 --gradient_accumulation_steps 2
torchrun --nproc-per-node 8 scripts/train_libero.py --config configs/libero/k2_forced_start.yaml \
    --per_device_train_batch_size 12 --gradient_accumulation_steps 4 --model_id outputs/libero_k0/final
```

Keep per-GPU batch x GPUs x gradient accumulation = 384 (`train.sh` does this for the visible GPUs). Any config key can
be overridden on the command line. The K=2 forced-start samples start their target with K ~ U[1, 3] committed commands
on half of the non-first frames. Checkpoints are weights-only; a restarted run resumes from the newest one in
`output_dir`. `<output_dir>/final` holds the model, the processor and `dataset_stats.json`.

## Evaluation

```bash
# K=0
envs/libero/bin/python scripts/eval_libero.py --model outputs/libero_k0/final --server_python envs/serve/bin/python
# K=2 with forced start
envs/libero/bin/python scripts/eval_libero.py --model outputs/libero_k2_forced_start/final \
    --server_python envs/serve/bin/python --plan_ahead 2 --plan_ahead_prefix
```

With `RANK`, `WORLD_SIZE` and `LOCAL_RANK` set, each process takes its share of the 40 tasks and starts its own server
on GPU `LOCAL_RANK` (`eval.sh` runs one process per GPU; don't use torchrun, whose environment breaks vLLM's start-up).
Smoke test: `--suites libero_spatial --max_episodes_per_task 10`. Finished tasks are skipped on a rerun. Results:
`<log_dir>/<suite>/<task>/results.json` and `<log_dir>/summary.json` (suite rate = mean over its tasks; overall = mean
over suites).

Protocol: greedy decoding with vLLM in bf16, batch 1, constrained to the plan grammar; each plan executed as delta OSC
commands from the commanded setpoint and replaced every 8 steps; per-suite step budgets 220 / 280 / 300 / 520;
environment seed 7; 10 settling steps before the first plan. Plan-ahead (`--plan_ahead K`): the next plan is requested
K control steps before the current one ends, while the robot keeps executing (the simulator pauses during generation);
`--plan_ahead_prefix` writes the K committed commands as the start of the new plan (forced start). Real time:
`--realtime`, see [README](README.md#real-time-evaluation-optional).

| Checkpoint | Evaluation | Success (2,000 episodes) |
|---|---|---|
| `rolt-libero-k0` | K=0 | 98.86% (mean of 4 runs) |
| `rolt-libero-k2` | `--plan_ahead 2 --plan_ahead_prefix` | 98.97% (mean of 3 runs) |

Single runs vary by about ±0.3 points.
