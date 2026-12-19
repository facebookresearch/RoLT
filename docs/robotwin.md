# RoboTwin 2.0

One command per step: `bash scripts/setup.sh <train|serve|robotwin>`, `bash scripts/train.sh robotwin`,
`bash scripts/eval.sh robotwin [checkpoint]`. The sections below are what they run.

## Install

Evaluation uses the vLLM plan server (`envs/serve`, Python 3.12) and the simulator (`envs/robotwin`, Python 3.10, x86
Linux with an NVIDIA GPU and Vulkan). `setup.sh robotwin` clones RoboTwin 2.0 at commit
`bf44be51cf5717a5595ce59447f2cf5263d2aa95` into `third_party/RoboTwin` and runs its `script/_install.sh` (sapien
3.0.0b1, mujoco, CuRobo, ...) and `script/_download_assets.sh`. SAPIEN renders with Vulkan: the NVIDIA ICD must be
visible (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` or your driver's path).

## Data

Training reads a small pack of per-frame joint targets (built once from the LeRobot parquet files) plus the raw LeRobot
mp4 videos (decoded on the fly).

```bash
hf download StarVLA/RoboTwin-Randomized --repo-type dataset --local-dir data/robotwin --include "Clean/*" "Randomized/*"
python scripts/prepare_robotwin.py --src data/robotwin --out data/robotwin_pack
```

The release has 27,500 episodes (Clean + Randomized, 50 tasks each), 6.08M frames at 15 fps, 3 cameras. The pack
(~340 MB, about 10 minutes on CPU) holds `L_joints.npy`, `R_joints.npy` (rad), `L_grip.npy`, `R_grip.npy` (+1 closed /
-1 open), `episodes.npz` and `meta.json`; dataset roots in `meta.json` are relative to `--video_root`.

## Training

| Config | Init | Steps | Peak LR | Warmup | Forced start |
|---|---|---|---|---|---|
| `configs/robotwin/k0.yaml` | `Qwen/Qwen3.5-4B` | 95,000 (one pass) | 1e-4 | 3,000 | off |
| `configs/robotwin/k3_forced_start.yaml` | `outputs/robotwin_k0/final` | 28,500 | 2e-5 | 100 | K ~ U[1, 4] on half the non-first frames |

Both: global batch 64, Muon (2-D matrices) + AdamW (rest), cosine schedule, bf16, FSDP2, activation checkpointing,
packed flash-attention varlen micro-batches, loss on the plan tokens only.

```bash
torchrun --nproc-per-node 8 scripts/train_robots.py --config configs/robotwin/k0.yaml
torchrun --nproc-per-node 8 scripts/train_robots.py --config configs/robotwin/k3_forced_start.yaml \
    --model_id outputs/robotwin_k0/final
```

Keep per-GPU batch x GPUs x gradient accumulation = 64 (`train.sh` does this for the visible GPUs; multi-node via
`NNODES`, `NODE_RANK`, `MASTER_ADDR`). Checkpoints are written every 5,000 steps; a restarted job resumes from the newest
complete one. The final model is `<output_dir>/final` with `dataset_stats.json`.

## Evaluation

One plan server per GPU, then the evaluator (3 simulator processes per server):

```bash
CUDA_VISIBLE_DEVICES=0 envs/serve/bin/python scripts/serve_robots.py --ckpt checkpoints/rolt-robotwin-k3 \
    --socket /tmp/rolt_rt.sock &
ROBOTWIN_ROOT=third_party/RoboTwin envs/robotwin/bin/python scripts/eval_robotwin.py --socket /tmp/rolt_rt.sock \
    --out_dir outputs/robotwin_eval_k3 --concurrency 3 --plan_ahead 3 --forced_start
```

Drop `--plan_ahead 3 --forced_start` for the K=0 model. The full protocol is 50 tasks x {demo_clean, demo_randomized} x
100 episodes (RoboTwin's expert-checked test seeds from 100000); split it over GPUs with `--tasks a:b:...` per process.
Episodes are appended to `<out>/episodes/<config>__<task>.jsonl`; a rerun resumes, and a job without a finished episode
for `--episode_timeout` seconds is restarted from its next seed. `<out>/summary.json` holds the success rate. Smoke
test: `--tasks click_bell:adjust_bottle --configs demo_clean --num_episodes 2`.

Plan-ahead K: the next plan is requested K control steps before the current one ends, anchored at the commanded joints
and executed from its index K; with `--forced_start` the K steps still running are written as the start of the new plan.
The simulator pauses during generation. Real time: `--realtime` on both server and evaluator, see
[README](README.md#real-time-evaluation-optional).

| Checkpoint | Evaluation | Success (10,000 episodes) |
|---|---|---|
| `rolt-robotwin-k0` | K=0 | 87.8% |
| `rolt-robotwin-k3` | `--plan_ahead 3 --forced_start` | 88.4% |
