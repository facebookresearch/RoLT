# RoboTwin 2.0

## Install

Evaluation uses two environments that talk over a Unix socket: the vLLM plan server (`requirements/serve.txt`, Python
3.12) and the simulator (`requirements/robotwin.txt`, Python 3.10, x86 Linux with an NVIDIA GPU and Vulkan; SAPIEN has no
aarch64 build).

```bash
# plan server
python3.12 -m venv envs/serve && envs/serve/bin/pip install -r requirements/serve.txt
# RoboTwin 2.0 at the commit the reported numbers used, its assets and CuRobo (follow the RoboTwin install guide)
git clone https://github.com/RoboTwin-Platform/RoboTwin && cd RoboTwin && git checkout bf44be51cf5717a5595ce59447f2cf5263d2aa95
conda create -n robotwin python=3.10 -y && conda activate robotwin
bash script/_install.sh            # sapien 3.0.0b1, mujoco, CuRobo, ...
bash script/_download_assets.sh    # embodiments, objects, textures
python script/update_embodiment_config_path.py   # absolute asset paths (again after moving the checkout)
cd .. && pip install -r requirements/robotwin.txt
export ROBOTWIN_ROOT=$PWD/RoboTwin
```

SAPIEN renders with Vulkan: the NVIDIA ICD must be visible (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`
or your driver's path).

## Data

Training reads a small pack of per-frame joint targets (built once from the LeRobot parquet files) plus the raw LeRobot
mp4 videos (decoded on the fly, never repacked).

1. Download the StarVLA RoboTwin 2.0 LeRobot release (Clean + Randomized demonstrations, 50 tasks each, 27,500
   episodes, 6.08M frames at 15 fps, 3 cameras):

   ```bash
   pip install -U "huggingface_hub[cli]"
   hf download StarVLA/RoboTwin-Randomized --repo-type dataset --local-dir data/robotwin \
       --include "Clean/*" "Randomized/*"
   ```

   Result: `data/robotwin/{Clean,Randomized}/<task>/{data,meta,videos}`. (`StarVLA/RoboTwin-Clean` holds only the Clean
   half and `StarVLA/RoboTwin-Randomized-targz` the same data as per-task tarballs; neither is needed.)

2. Build the training pack (CPU only; needs `numpy`, `pandas`, `pyarrow`):

   ```bash
   python scripts/prepare_robotwin.py --src data/robotwin --out data/robotwin_pack
   ```

   It reads `observation.state` (14-D: left 6 joints, left gripper, right 6 joints, right gripper) of every episode and
   writes `L_joints.npy`, `R_joints.npy` (rad), `L_grip.npy`, `R_grip.npy` (+1 closed / -1 open, gripper state
   binarized at 0.5), `episodes.npz` and `meta.json` (~340 MB). The recorded joint angles are exactly the targets
   RoboTwin executes, so no kinematics are involved. It takes about 10 minutes (bound by reading 27,500 small parquet
   files; `--threads`, default 64, sets the read parallelism) and a few GB of RAM.

Training then uses `--pack_dir data/robotwin_pack --video_root data/robotwin`; dataset roots in `meta.json` are
relative to `--video_root`.

## Training

Two runs: the K=0 model from Qwen3.5-4B, then the forced-start fine-tune of its final checkpoint (used with plan-ahead
K=3 at evaluation).

| Config | Init | Steps | Peak LR | Warmup | Forced start |
|---|---|---|---|---|---|
| `configs/robotwin/k0.yaml` | `Qwen/Qwen3.5-4B` | 95,000 (one pass over 6.08M frames) | 1e-4 | 3,000 | off |
| `configs/robotwin/k3_forced_start.yaml` | `outputs/robotwin_k0/final` | 28,500 | 2e-5 | 100 | K ~ U[1, 4] on half the non-first frames |

Both: global batch 64, Muon (2-D matrices) + AdamW (rest), cosine schedule, weight decay 1e-10, grad clip 1.0, bf16,
FSDP2 (sharded within a node, replicated across nodes), activation checkpointing, all samples of a micro-batch packed
into one flash-attention varlen row, loss on the plan tokens only (the forced start is not a target). Frames are drawn
uniformly with replacement, each index seeded independently. Images are decoded directly from the raw LeRobot mp4s.

The released checkpoints were trained on 2 nodes x 4 GPUs x 8 per GPU, gradient accumulation 1 (FSDP2 shard group 4):

```bash
# on each of the 2 nodes
torchrun --nnodes 2 --nproc-per-node 4 --node-rank $NODE_RANK --master-addr $MASTER --master-port 29500 \
    scripts/train_robots.py --config configs/robotwin/k0.yaml --fsdp_shard_size 4 \
    --pack_dir data/robotwin_pack --video_root data/robotwin --output_dir outputs/robotwin_k0
torchrun --nnodes 2 --nproc-per-node 4 --node-rank $NODE_RANK --master-addr $MASTER --master-port 29500 \
    scripts/train_robots.py --config configs/robotwin/k3_forced_start.yaml --fsdp_shard_size 4 \
    --model_id outputs/robotwin_k0/final --output_dir outputs/robotwin_k3_forced_start
```

On one 8-GPU node: `torchrun --nproc-per-node 8 scripts/train_robots.py --config configs/robotwin/k0.yaml` (8 x 8 = 64).
With other GPU counts keep `per_device_train_batch_size x GPUs x gradient_accumulation_steps = 64`; the schedule is
in optimizer steps, so a different global batch changes the recipe. `--fsdp_shard_size` (default: GPUs per node) only
changes how the weights are split, not the math.

Checkpoints are written every 5,000 steps (full weights; optimizer / scheduler state only in the newest two). A restarted
job resumes from the newest complete checkpoint in `output_dir`. The final model is `<output_dir>/final` with
`dataset_stats.json`, which the evaluator reads.

## Evaluation

Start one plan server per GPU (it batches the requests of all simulator processes on that GPU), then the evaluator:

```bash
# K=0 model, plan executed whole (50 steps)
CUDA_VISIBLE_DEVICES=0 envs/serve/bin/python scripts/serve_robots.py --ckpt checkpoints/rolt-robotwin-k0 \
    --socket /tmp/rolt_rt.sock &
python scripts/eval_robotwin.py --socket /tmp/rolt_rt.sock --out_dir outputs/robotwin_eval_k0 --concurrency 3

# K=3 forced-start model: plan-ahead K=3, forced start
CUDA_VISIBLE_DEVICES=0 envs/serve/bin/python scripts/serve_robots.py --ckpt checkpoints/rolt-robotwin-k3 \
    --socket /tmp/rolt_rt.sock &
python scripts/eval_robotwin.py --socket /tmp/rolt_rt.sock --out_dir outputs/robotwin_eval_k3 --concurrency 3 \
    --plan_ahead 3 --forced_start
```

The full protocol is 50 tasks x {demo_clean, demo_randomized} x 100 episodes = 10,000 episodes (RoboTwin's expert-checked
test seeds starting at 100000). Split it over GPUs with `--tasks a:b:...` / `--configs` per process (one server per GPU;
3 simulator processes per server). The reported runs used `--max_batch 3` (the default) and prefix caching (always on).
Episodes are appended to `<out>/episodes/<config>__<task>.jsonl`; rerunning the same command resumes, and a job with no
finished episode for `--episode_timeout` seconds (default 1200) is restarted from the seed after its last finished
episode, so the stalled episode is rerun (not skipped). `<out>/summary.json` holds the success rate. Smoke test:

```bash
python scripts/eval_robotwin.py --socket /tmp/rolt_rt.sock --out_dir outputs/robotwin_smoke --tasks click_bell:adjust_bottle \
    --configs demo_clean --num_episodes 2 [--plan_ahead 3 --forced_start]
```

Plan-ahead K emulates real-time execution: the next plan is requested K control steps before the current one ends,
anchored at the commanded joints at that moment, and executed from its index K; with `--forced_start` the K steps still
running are written as the start of the new plan and the model continues it. The simulator pauses during generation.

Real time (`--realtime` on both `serve_robots.py` and `eval_robotwin.py`): the server generates one request at a time
(batch 1, as for a single robot) and streams each plan, recording when every keyframe is complete. The robot keeps
executing the K committed steps; whenever the plan step it needs has not been generated yet, it holds its last command
for as many 1/15 s control steps as the wait lasts. Hold steps do not count toward the task's step limit.
`episodes/*.policy.jsonl` records motion and hold steps per episode and `summary.json` adds `control_rate`.
`--prefetch_history` (evaluator) and `--encoder_graphs` (server) speed generation up. Measured on H100 with DFlash, K=3,
forced start, all speed-ups: 15.0 Hz, 88.5% (official protocol).

## Expected results

| Checkpoint | Evaluation | Success (10,000 episodes) |
|---|---|---|
| `rolt-robotwin-k0` | K=0 | 87.8% |
| `rolt-robotwin-k3` | `--plan_ahead 3 --forced_start` | 88.4% |

Greedy decoding, bf16, vLLM 0.23 on H100.
