# RoboCasa GR-1

One command per step: `bash scripts/setup.sh <train|serve|gr1>`, `bash scripts/train.sh gr1`,
`bash scripts/eval.sh gr1 [checkpoint]`. The sections below are what they run.

## Install

Evaluation uses the vLLM plan server (`envs/serve`, Python 3.12, GPU) and the simulator (`envs/gr1`, Python 3.10, CPU
only, rendering via OSMesa), which runs StarVLA's RoboCasa GR-1 tabletop client with the RoLT policy in-process. Pin the
simulator stack; other versions change the scenes and the physics:

| Package | Version |
|---|---|
| robosuite | v1.5.1 (`51cc01785bab80ffeed20da15e67d7dd4140e76a`) |
| robocasa-gr1-tabletop-tasks | `4840e671596f93ca03651524b9f72ffb1aadfeff` |
| mujoco | 3.2.6 |
| StarVLA (client code only, not installed) | `236f584ef603817e019b002924b2506a71311f2b` |

`setup.sh gr1` clones the three repositories into `third_party/`, installs robosuite and robocasa with
`requirements/gr1.txt`, downloads the tabletop assets and installs OSMesa from conda-forge if the system has none.
`scripts/eval_gr1.py` puts `$STARVLA_ROOT` on `PYTHONPATH` and imports its GR-1 client unchanged.

## Data

```bash
hf download nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim --repo-type dataset --local-dir data/gr1 \
    --include "gr1_unified.*"
python scripts/prepare_gr1.py --src data/gr1 --out data/gr1_pack
```

The 24 GR-1 tabletop datasets (1,000 demonstrations per task, 6.02M frames at 20 fps, ego camera) are part of NVIDIA's
GR00T simulation release. The pack (~1.1 GB, about 20 minutes on CPU) holds the commanded arm / waist joints
(`L_joints.npy`, `R_joints.npy`, `W_joints.npy`, rad), the hand commands as levels (`LH_level.npy`, `RH_level.npy`:
open / close / idle), the measured joints `state_{L,R,W,LH,RH}.npy`, `episodes.npz` and `meta.json`.

## Training

| Config | Init | Steps | Peak LR | Warmup | Forced start |
|---|---|---|---|---|---|
| `configs/gr1/k0.yaml` | `Qwen/Qwen3.5-4B` | 23,516 (one pass) | 2.5e-5 | 10% | off |
| `configs/gr1/k5_forced_start.yaml` | `outputs/gr1_k0/final` | 7,055 | 2.5e-5 | 100 | K ~ U[1, 6] on half the non-first frames |

Both: global batch 256, Muon (2-D matrices) + AdamW (rest), cosine schedule, bf16, FSDP2, activation checkpointing,
packed flash-attention varlen micro-batches, loss on the plan tokens only. Sampling: a task uniformly, then the next
frame of its fixed permutation.

```bash
torchrun --nproc-per-node 8 scripts/train_robots.py --config configs/gr1/k0.yaml \
    --per_device_train_batch_size 16 --gradient_accumulation_steps 2
torchrun --nproc-per-node 8 scripts/train_robots.py --config configs/gr1/k5_forced_start.yaml \
    --per_device_train_batch_size 16 --gradient_accumulation_steps 2 --model_id outputs/gr1_k0/final
```

Keep per-GPU batch x GPUs x gradient accumulation = 256; 64 per GPU (the config default) needs more than 80 GB
(`train.sh` picks the batch and accumulation for the visible GPUs). Checkpoints are written every 1,200 steps; a
restarted job resumes from the newest complete one. The final model is `<output_dir>/final` with `dataset_stats.json`.

## Evaluation

StarVLA's 24-task protocol: 50 episodes per task, 720 control steps per episode, a 16-step plan per request of which 12
are executed. Scenes are fixed per scene set (`--scene_seed`), so every model sees the same 1,200 scenes per set;
reported numbers are the mean over scene sets 0, 1 and 2.

```bash
CUDA_VISIBLE_DEVICES=0 envs/serve/bin/python scripts/serve_robots.py --ckpt checkpoints/rolt-gr1-k5 \
    --socket /tmp/rolt_gr1.sock --max_batch 32 &
for s in 0 1 2; do
  STARVLA_ROOT=third_party/starVLA envs/gr1/bin/python scripts/eval_gr1.py --socket /tmp/rolt_gr1.sock \
      --scene_seed $s --out_dir outputs/gr1_eval_k5_s$s --plan_ahead 5 --forced_start
done
```

Drop `--plan_ahead 5 --forced_start` for the K=0 model. Each task runs in simulator processes of 10 episodes,
`--num_workers` (default 24) at a time, sharing the plan server. Results: `<out_dir>/tasks/<task>.json` and
`<out_dir>/summary.json`; a rerun skips finished work. Smoke test: `--tasks PnPCupToDrawerClose:PnPCanToDrawerClose
--num_episodes 2 --num_workers 2`.

Plan-ahead K: each plan is made from the observation K control steps before the current one ends and executed from its
index K; with forced start the K commands executed meanwhile are written as the start of the plan. Real time:
`--realtime` on both server and evaluator, see [README](README.md#real-time-evaluation-optional).

| Checkpoint | Evaluation | Scene set 0 | 1 | 2 | Mean (3,600 episodes) |
|---|---|---|---|---|---|
| `rolt-gr1-k0` | K=0 | 58.5% | 56.6% | 56.9% | 57.3% |
| `rolt-gr1-k5` | `--plan_ahead 5 --forced_start` | 62.5% | 59.0% | 60.5% | 60.7% |

Reruns of a scene set move by a few points per task (vLLM batching is not bit-deterministic); compare means over the
three sets.
