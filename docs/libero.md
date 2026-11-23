# LIBERO

RoLT on LIBERO: Qwen3.5-4B fine-tuned to write 8-step end-effector plans as text (keyframes of the commanded path,
tolerance 25 mm), from 2 cameras x 2 history frames (0.4 s apart), 256 x 256 images, no proprioception in the prompt.

| Checkpoint | Setting | Success (4 suites x 10 tasks x 50 initial states) |
|---|---|---|
| `rolt-libero-k0` | K=0: each plan executed whole, the robot waits for the next | 98.86% (mean of 4 runs) |
| `rolt-libero-k2` | K=2: plan-ahead with forced start (fine-tune of `rolt-libero-k0`) | 98.97% (mean of 3 runs: 99.05 / 99.05 / 98.80) |

Single-run noise is about +/-0.3 points; compare runs with a McNemar test paired by initial state.

## Install

Three environments: training (python 3.10), vLLM serving (python 3.12, its own torch) and the LIBERO simulator
(python 3.10). The evaluator runs in the simulator environment and starts the vLLM server with the serving
environment's python; the two talk over a Unix socket.

```bash
# training
python3.10 -m venv envs/train && envs/train/bin/pip install -r requirements/train.txt
# serving
python3.12 -m venv envs/serve && envs/serve/bin/pip install -r requirements/serve.txt
# simulator
conda create -n libero python=3.10 && conda activate libero
git clone https://github.com/Lifelong-Robot-Learning/LIBERO
pip install -r LIBERO/requirements.txt -e LIBERO
pip install -r requirements/libero.txt
```

Rendering uses EGL (`MUJOCO_GL=egl`, set by the evaluator unless already set). LIBERO's path config is written to
`$LIBERO_CONFIG_PATH` (default `/tmp/libero_config`) when missing or stale.

## Data

`physical-intelligence/libero` from Hugging Face (LeRobot format; 1,693 episodes, 273,465 frames at 10 fps), read as is:

```bash
huggingface-cli download physical-intelligence/libero --repo-type dataset --local-dir data/libero
```

The first run converts the parquet files into the `datasets` cache (~33 GB under `~/.cache/huggingface/datasets`).

## Training

```bash
# K=0: 16 GPUs x 24 per GPU (global batch 384), 5,000 steps, peak lr 2.45e-4, 500 warmup steps
torchrun --nnodes 2 --nproc-per-node 8 ... scripts/train_libero.py --config configs/libero/k0.yaml

# K=2 forced start: fine-tune of the K=0 model, 4 GPUs x 12 x 8 accumulation (global batch 384), 3,000 steps, lr 1.25e-4
torchrun --nproc-per-node 4 scripts/train_libero.py --config configs/libero/k2_forced_start.yaml \
    --model_id outputs/libero_k0/final
```

Keep the global batch (per-GPU batch x GPUs x gradient accumulation = 384) when changing the GPU count, e.g. 8 GPUs:
`--per_device_train_batch_size 24 --gradient_accumulation_steps 2` (K=0) or `12 ... 4` (K=2).
Any key can be overridden on the command line (`--root`, `--output_dir`, ...). Optimizer: Muon on the 2-D hidden
matrices and AdamW on embeddings / LM head / 1-D parameters; cosine schedule; bf16; SDPA attention; DDP. Reported
training: K=0 on 16 B200 for 8.5 h, K=2 on 4 GB300 for 9.6 h. Checkpoints are weights-only; a restarted run resumes from
the newest one in `output_dir` (the LR schedule continues, with a 200-step re-warmup).

`<output_dir>/final` holds the model, the processor and `dataset_stats.json` (history and plan settings the evaluator
reads).

## Evaluation

```bash
conda activate libero
# K=0
python scripts/eval_libero.py --model outputs/libero_k0/final --server_python envs/serve/bin/python
# K=2 with forced start
python scripts/eval_libero.py --model outputs/libero_k2_forced_start/final --server_python envs/serve/bin/python \
    --plan_ahead 2 --plan_ahead_prefix
```

`torchrun --nproc-per-node N scripts/eval_libero.py ...` shards the 40 tasks over N GPUs (one server per GPU).
Smoke test: `--suites libero_spatial --max_episodes_per_task 10`. Finished tasks are skipped on a rerun.
Results: `<log_dir>/<suite>/<task>/results.json` and `<log_dir>/summary.json` with per-suite and overall success rates
(suite rate = mean over its tasks; overall = mean over suites). Default `log_dir`: `outputs/eval_libero/<model>_k<K>`.

Fixed protocol (no flags): greedy decoding with vLLM in bf16, batch 1; decoding constrained to the plan grammar
(at least one keyframe; after a forced start, the continuation grammar); LM head pruned to the 19 plan tokens; CUDA
graphs for the LLM prefill but not for the vision encoder (encoder graphs caused runaway plans); the older history
frame is encoded ahead of time while the robot moves; each plan is executed as delta OSC commands from the commanded
setpoint and replaced every 8 steps; per-suite step budgets 220 / 280 / 300 / 520; environment seed 7; 10 settling
steps before the first plan.

Plan-ahead (`--plan_ahead K`): the next plan is requested K control steps before the current one ends, from the
observation at that moment, while the robot keeps executing (the simulator pauses during generation, emulating a
model fast enough to finish in K steps); the new plan takes over from the step that corresponds to "now". With
`--plan_ahead_prefix` the K committed commands are written as the beginning of the new plan's text and the model
continues it (forced start). Without the forced start the K=2 checkpoint scores 98.00% at K=2.

Real time (`--realtime`): the simulator no longer stands in for a fast enough model. Each plan is scheduled against its
own measured generation: the server streams the plan and records when every keyframe is complete, the robot keeps
executing the K committed steps, and whenever the step it needs next has not been generated yet it holds its setpoint
for as many 50 ms control steps as the wait lasts. Hold steps do not count toward the step budget. `summary.json` then
adds `control_rate` (motion steps / all steps x 20 Hz; the wait for an episode's first plan is reported separately as
`startup_hold_steps`). Measured on H100 with `rolt-libero-k2` and forced start (means of 3 runs): real-time K=3 with
`--draft rolt-libero-k2-dflash` 19.95 Hz, 98.45%; real-time K=3 without a draft 19.9 Hz, 98.5%; K=2 with the simulator
paused 99.0%. The difference comes from K=3 itself (98.55% with the simulator paused), not from real time or DFlash. `--encoder_graphs` (vision-encoder CUDA
graphs) adds ~0.7 Hz but cost about 0.3 points of accuracy, so it is off by default.
