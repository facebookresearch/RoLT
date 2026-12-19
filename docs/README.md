# RoLT documentation

Per-benchmark guides (install, data, training, evaluation, expected results): [LIBERO](libero.md) · [RoboTwin 2.0](robotwin.md) · [RoboCasa GR-1](gr1.md).

## Overview

RoLT fine-tunes a vision-language model (Qwen3.5-4B) to write the robot's next motion as **text**: a compact plan of
keyframes (step count + target values) chosen so that linear interpolation between them stays within a tolerance of the
demonstrated trajectory. Plans are decoded greedily under a grammar and executed by the robot.

- **K=0:** each plan is executed whole; the robot waits while the next plan is generated.
- **K>0:** the next plan is requested K control steps before the current one ends, so the robot never waits. The K
  steps already committed are given to the model as a **forced start** of its answer. The K>0 model is the K=0 model
  fine-tuned with forced-start samples.

| Benchmark | Protocol | K=0 | K>0 (forced start) |
|---|---|---|---|
| LIBERO | 4 suites x 10 tasks x 50 initial states (2,000 episodes) | 98.86% (`rolt-libero-k0`) | 98.97% at K=2 (`rolt-libero-k2`) |
| RoboTwin 2.0 | 50 tasks x {clean, randomized} x 100 seeds (10,000 episodes) | 87.8% (`rolt-robotwin-k0`) | 88.4% at K=3 (`rolt-robotwin-k3`) |
| RoboCasa GR-1 | 24 tasks x 50 episodes x 3 scene sets (3,600 episodes) | 57.3% (`rolt-gr1-k0`) | 60.7% at K=5 (`rolt-gr1-k5`) |

Greedy decoding, bf16, vLLM 0.23.

## Repository layout

```
scripts/setup.sh, train.sh, eval.sh  one-command environments, training (both stages) and evaluation
configs/{libero,robotwin,gr1}/       one YAML per setting (K=0 and the K>0 forced-start fine-tune)
rolt/libero/                         LIBERO: dataset, plan codec + grammar, collator, model, Muon, trainer, evaluator
rolt/robots/                         RoboTwin 2.0 + GR-1: dataset, plan codec + grammar, embodiments, collator, FSDP2
                                     trainer, Muon, policies
scripts/train_*.py, serve_*.py,      training, vLLM plan servers, closed-loop evaluators, data packing
  eval_*.py, prepare_*.py
requirements/                        train / serve / per-simulator requirements
```

## Environments

| Purpose | Python | Key packages |
|---|---|---|
| Training | 3.10 | torch 2.6.0, transformers 5.18.0, trl 0.29.1, accelerate 1.5.2, flash-attn 2.7.4.post1, lerobot 0.3.3 |
| vLLM serving | 3.12 | vllm 0.23.0, transformers 5.14.1 |
| LIBERO simulator | 3.10 | LIBERO, robosuite 1.4.0, mujoco 3.2.3 |
| RoboTwin 2.0 simulator | 3.10 | RoboTwin 2.0, sapien 3.0.0b1 (x86 only), mujoco 3.2.3, CuRobo |
| RoboCasa GR-1 simulator | 3.10 | robosuite v1.5.1, robocasa-gr1-tabletop-tasks (`4840e671`), mujoco 3.2.6, StarVLA GR-1 client |

The vLLM server runs in its own environment and talks to the simulators over a Unix socket. If vLLM fails with
`cuda_runtime.h: No such file or directory`, set `VLLM_USE_FLASHINFER_SAMPLER=0` (greedy decoding is unaffected); if it
fails with `undefined symbol: cublasGemmEx`, preload the pip cuBLAS libraries
(`LD_PRELOAD=<env>/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13:...libcublasLt.so.13`).

## DFlash speculative decoding (optional)

Both plan servers take `--draft <dflash draft>`: speculative decoding with a small draft model trained for the
checkpoint, verified greedily by the full model.

```bash
python scripts/eval_libero.py --model checkpoints/rolt-libero-k2 --draft checkpoints/rolt-libero-k2-dflash \
    --server_python envs/serve/bin/python --plan_ahead 2 --plan_ahead_prefix
python scripts/serve_robots.py --ckpt checkpoints/rolt-robotwin-k3 --draft checkpoints/rolt-robotwin-k3-dflash --socket /tmp/rolt_rt.sock
```

| Benchmark | Plan length | Generation per plan, no draft → DFlash | Accuracy with DFlash | Without |
|---|---|---|---|---|
| RoboTwin 2.0, K=3 | ~216 tokens | 1,634 → 412 ms, 4.0× | 88.8% | 88.8% |
| RoboCasa GR-1, K=5 | ~90 tokens | 494 → 299 ms, 1.7× | 59.2% | 59.9% |
| LIBERO, K=2 | ~25 tokens | 133 → 106 ms, 1.25× | 98.7% | 99.0% |

## Real-time evaluation (optional)

By default the simulator pauses while a plan is generated. With `--realtime` (on the plan server and the evaluator) the
server generates one request at a time and streams the plan; the robot keeps executing the K committed steps and holds
its last command whenever the step it needs has not been generated yet. Control rate = motion steps / (motion + hold
steps) x the nominal rate; the wait for an episode's first plan is reported separately (`startup_hold_steps`).
Optional speed-ups: `--prefetch_history` (robot evaluators), `--prune_lm_head` (GR-1 server), `--encoder_graphs`
(servers).

Measured on H100 with DFlash and forced start:

| Benchmark | K | Control rate | Plan latency p50 / p90 | Accuracy | Simulator paused |
|---|---|---|---|---|---|
| LIBERO | 3 | 19.95 of 20 Hz | first keyframe 102 / 120 ms | 98.45% | 99.0% (K=2) |
| RoboTwin 2.0 | 3 | 15.0 of 15 Hz | 205 / 376 ms | 88.5% | 88.8% |
| RoboCasa GR-1 | 5 | 20.0 of 20 Hz | 163 / 209 ms | 59.9% | 59.2% |

## Checkpoints

Each checkpoint is a Hugging Face directory (`model.safetensors`, config, tokenizer / processor, `dataset_stats.json`,
which holds the plan settings the evaluators read).

| Name | Benchmark | Setting | Initialized from |
|---|---|---|---|
| `rolt-libero-k0` | LIBERO | K=0 | Qwen/Qwen3.5-4B |
| `rolt-libero-k2` | LIBERO | K=2 forced start | `rolt-libero-k0` |
| `rolt-robotwin-k0` | RoboTwin 2.0 | K=0 | Qwen/Qwen3.5-4B |
| `rolt-robotwin-k3` | RoboTwin 2.0 | K=3 forced start | `rolt-robotwin-k0` |
| `rolt-gr1-k0` | RoboCasa GR-1 | K=0 | Qwen/Qwen3.5-4B |
| `rolt-gr1-k5` | RoboCasa GR-1 | K=5 forced start | `rolt-gr1-k0` |

DFlash drafts (~1.2 GB each): `rolt-libero-k2-dflash`, `rolt-robotwin-k3-dflash`, `rolt-gr1-k5-dflash`, each serving
the checkpoint of the same name.
