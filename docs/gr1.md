# RoboCasa GR-1

## Install

Two environments: the vLLM plan server (`requirements/serve.txt`, Python 3.12, GPU) and the simulator, which runs
StarVLA's RoboCasa GR-1 tabletop client with the RoLT policy in-process (Python 3.10, CPU only; rendering via OSMesa).
The reported numbers used this simulator stack (pin it: other robosuite / robocasa / mujoco versions change the scenes
and the physics):

| Package | Version |
|---|---|
| robosuite | v1.5.1 (`51cc01785bab80ffeed20da15e67d7dd4140e76a`) |
| robocasa-gr1-tabletop-tasks | `4840e671596f93ca03651524b9f72ffb1aadfeff` (installs as robocasa 0.2.0) |
| mujoco | 3.2.6 |
| gymnasium | 1.3.0 |
| numpy | 1.26.4 |
| StarVLA (client code only: `examples/Robocasa_tabletop/eval_files`) | `236f584ef603817e019b002924b2506a71311f2b` |

```bash
python3.12 -m venv envs/serve && envs/serve/bin/pip install -r requirements/serve.txt

conda create -n gr1 python=3.10 -y && conda activate gr1
sudo apt-get install -y libosmesa6-dev        # OSMesa software rendering (or conda install -c conda-forge mesalib)
git clone https://github.com/ARISE-Initiative/robosuite && git -C robosuite checkout 51cc01785bab80ffeed20da15e67d7dd4140e76a
git clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks
git -C robocasa-gr1-tabletop-tasks checkout 4840e671596f93ca03651524b9f72ffb1aadfeff
pip install -e robosuite -e robocasa-gr1-tabletop-tasks -r requirements/gr1.txt
(cd robocasa-gr1-tabletop-tasks && python robocasa/scripts/download_tabletop_assets.py -y)
git clone https://github.com/starVLA/starVLA && git -C starVLA checkout 236f584ef603817e019b002924b2506a71311f2b
export STARVLA_ROOT=$PWD/starVLA
```

Nothing of StarVLA is installed: `scripts/eval_gr1.py` puts `$STARVLA_ROOT` on `PYTHONPATH` and imports its GR-1 client
(`simulation_env.py`, `model2robocasa_interface.py`, `wrappers/`) unchanged.

## Data

Training reads a small pack of per-frame joint commands and measured joints (built once from the LeRobot parquet
files) plus the raw LeRobot mp4 videos (decoded on the fly, never repacked).

1. Download the 24 GR-1 tabletop datasets (`gr1_unified.*`, 1,000 demonstrations per task, 24,000 episodes, 6.02M
   frames at 20 fps, ego camera) used by StarVLA's RoboCasa GR-1 recipe. They are part of NVIDIA's GR00T simulation
   release (StarVLA does not re-host them):

   ```bash
   pip install -U "huggingface_hub[cli]"
   hf download nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim --repo-type dataset --local-dir data/gr1 \
       --include "gr1_unified.*"
   ```

   Result: `data/gr1/gr1_unified.<task>/{data,meta,videos}` (24 directories).

2. Build the training pack (CPU only; needs `numpy`, `pandas`, `pyarrow`):

   ```bash
   python scripts/prepare_gr1.py --src data/gr1 --out data/gr1_pack
   ```

   It reads the 44-D `action` and `observation.state` columns of every episode and writes the commanded arm / waist
   joints (`L_joints.npy`, `R_joints.npy`, `W_joints.npy`, rad), the hand commands as discrete levels (`LH_level.npy`,
   `RH_level.npy`: index of the nearest of open / close / idle; every recorded hand command is exactly one of them), the
   measured joints `state_{L,R,W,LH,RH}.npy`, `episodes.npz` and `meta.json` (~1.1 GB). No kinematics are involved.
   `--joints_out DIR` additionally writes the raw joint-command pack (hands as continuous joints); training does not use
   it. It takes about 20 minutes (bound by reading 24,000 parquet files; `--threads`, default 64, sets the read
   parallelism) and a few GB of RAM.

Training then uses `--pack_dir data/gr1_pack --video_root data/gr1`; dataset roots in `meta.json` are relative to
`--video_root`.

## Training

Two runs: the K=0 model from Qwen3.5-4B, then the forced-start fine-tune of its final checkpoint (used with plan-ahead
K=5 at evaluation).

| Config | Init | Steps | Peak LR | Warmup | Forced start |
|---|---|---|---|---|---|
| `configs/gr1/k0.yaml` | `Qwen/Qwen3.5-4B` | 23,516 (one pass over 6.02M frames) | 2.5e-5 | 10% (2,352) | off |
| `configs/gr1/k5_forced_start.yaml` | `outputs/gr1_k0/final` | 7,055 | 2.5e-5 | 100 | K ~ U[1, 6] on half the non-first frames |

Both: global batch 256, Muon (2-D matrices) + AdamW (rest), cosine schedule, weight decay 1e-10, grad clip 1.0, bf16,
FSDP2, activation checkpointing, all samples of a micro-batch packed into one flash-attention varlen row, loss on the
plan tokens only (the forced start is not a target). Sampling: a source dataset (task) uniformly, then a frame of it;
each source walks a fixed permutation of its frames, so one pass sees every frame once. Images are decoded directly
from the raw LeRobot mp4s.

The released checkpoints were trained on 1 node x 4 GPUs x 64 per GPU, gradient accumulation 1:

```bash
torchrun --nproc-per-node 4 scripts/train_robots.py --config configs/gr1/k0.yaml \
    --pack_dir data/gr1_pack --video_root data/gr1 --output_dir outputs/gr1_k0
torchrun --nproc-per-node 4 scripts/train_robots.py --config configs/gr1/k5_forced_start.yaml \
    --model_id outputs/gr1_k0/final --output_dir outputs/gr1_k5_forced_start
```

64 samples per GPU needs more than 80 GB; on 8 x 80 GB GPUs use
`torchrun --nproc-per-node 8 scripts/train_robots.py --config configs/gr1/k0.yaml --per_device_train_batch_size 16 --gradient_accumulation_steps 2`
(8 x 16 x 2 = 256). Always keep `per_device_train_batch_size x GPUs x gradient_accumulation_steps = 256`; the schedule
is in optimizer steps, so a different global batch changes the recipe.

Checkpoints are written every 1,200 steps (full weights; optimizer / scheduler state only in the newest two). A restarted
job resumes from the newest complete checkpoint in `output_dir`. The final model is `<output_dir>/final` with
`dataset_stats.json`, which the evaluator reads.

## Evaluation

StarVLA's 24-task GR-1 tabletop protocol: 50 episodes per task, 720 control steps per episode, a 16-step plan per
request of which 12 steps are executed, one environment per process, greedy decoding with the plan grammar. Scenes are
fixed per scene set (`--scene_seed`): before every episode RoboCasa's scene generator and the global / unseeded numpy
and `random` generators are re-seeded from (scene seed, task, episode index), so every model sees the same 1,200
scenes per set. Reported numbers are the mean over scene sets 0, 1 and 2 (3,600 episodes).

```bash
# 1. plan server (one GPU); K=0 model
CUDA_VISIBLE_DEVICES=0 envs/serve/bin/python scripts/serve_robots.py --ckpt checkpoints/rolt-gr1-k0 \
    --socket /tmp/rolt_gr1.sock --max_batch 32 &
# 2. simulator side (gr1 env), one run per scene set
for s in 0 1 2; do
  python scripts/eval_gr1.py --socket /tmp/rolt_gr1.sock --scene_seed $s --out_dir outputs/gr1_eval_k0_s$s
done
```

For the K=5 model serve `checkpoints/rolt-gr1-k5` and add `--plan_ahead 5 --forced_start` (output dirs
`outputs/gr1_eval_k5_s$s`). Plan-ahead K: each plan is made from the observation K control steps before the current
one ends and executed from its index K; with forced start the K commands executed meanwhile are written as the start of
the plan.

`eval_gr1.py` runs each task's episodes in simulator processes of 10 episodes, `--num_workers` (default 24) at a time,
all sharing the plan server, which batches their requests. It sets `MUJOCO_GL=osmesa`, `PYOPENGL_PLATFORM=osmesa` and
`PYTHONHASHSEED=0` for them. Results go to `<out_dir>/chunks/<task>__c<k>.json` (per process),
`<out_dir>/tasks/<task>.json` (per-episode success) and `<out_dir>/summary.json` (overall and per-task success); a
rerun into the same `out_dir` skips finished processes and tasks. Per-process logs and plan logs (generated text,
tokens, seconds) are under `<out_dir>/logs/`. Options: `--tasks A:B:C` (subset), `--num_episodes`, `--num_workers`.
The simulators are CPU-bound; in the reported runs (15 simulators per GPU, one plan server per GPU) a 10-episode
process took about 30 min (K=0) to 60 min (K=5).

Smoke test (3 tasks x 2 episodes):

```bash
python scripts/eval_gr1.py --socket /tmp/rolt_gr1.sock --scene_seed 0 --num_episodes 2 --num_workers 3 \
    --tasks PnPCupToDrawerClose:PosttrainPnPNovelFromPlateToPlateSplitA:PnPCanToDrawerClose --out_dir outputs/gr1_smoke
```

Real time (`--realtime` on both `serve_robots.py` and `eval_gr1.py`): the server generates one request at a time
(batch 1) and streams each plan, recording when every keyframe is complete. Where a plan step is not generated by the
time it is due, the executed chunk gets hold steps (the previous command repeated, 50 ms each) before it, so each
request still executes its 12 plan steps; hold steps do not count toward the 720-step limit. `logs/*.plans.jsonl`
records the hold steps per request and `summary.json` adds `control_rate`. `--prefetch_history` (evaluator),
`--prune_lm_head` and `--encoder_graphs` (server) speed generation up. Measured on H100 with DFlash, K=5, forced start,
all speed-ups: 20.0 Hz with one simulator per GPU (18.7 Hz with 15), 59.9% (3 scene sets). With `--draft` the server
uses FlashAttention 2; `--fa3_no_aot` (FlashAttention 3 without its ahead-of-time scheduler) measured 59.3%, no better.

## Expected results

| Checkpoint | Evaluation | Scene set 0 | Scene set 1 | Scene set 2 | Mean (3,600 episodes) |
|---|---|---|---|---|---|
| `rolt-gr1-k0` | K=0 | 58.5% | 56.6% | 56.9% | 57.3% |
| `rolt-gr1-k5` | `--plan_ahead 5 --forced_start` | 62.5% | 59.0% | 60.5% | 60.7% |

The same scene set rerun moves by a few points per task (small object placement offsets remain between processes and
vLLM batching is not bit-deterministic), so compare means over the three sets.
