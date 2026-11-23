# RoLT: Robot Learning with Text

RoLT fine-tunes a vision-language model (Qwen3.5-4B) to write the robot's next motion as **text**: a compact plan of
keyframes (step count + target values) chosen so that linear interpolation between them stays within a tolerance of the
demonstrated trajectory. Plans are decoded greedily under a grammar and executed by the robot.

This repository reproduces training and evaluation of the best models on three benchmarks, each in two settings:

- **K=0:** each plan is executed whole; the robot waits while the next plan is generated.
- **K>0 (real time):** the next plan is requested K control steps before the current one ends, so the robot never
  waits. The K steps already committed are given to the model as a **forced start** of its answer and it writes the
  continuation. The K>0 model is the K=0 model fine-tuned with forced-start samples.

| Benchmark | Protocol | K=0 | K>0 (forced start) |
|---|---|---|---|
| LIBERO | 4 suites x 10 tasks x 50 initial states (2,000 episodes) | **98.86%** (`rolt-libero-k0`) | **98.97%** at K=2 (`rolt-libero-k2`) |
| RoboTwin 2.0 | official: 50 tasks x {clean, randomized} x 100 seeds (10,000 episodes) | **87.8%** (`rolt-robotwin-k0`) | **88.4%** at K=3 (`rolt-robotwin-k3`) |
| RoboCasa GR-1 | StarVLA protocol: 24 tasks x 50 episodes x 3 fixed scene sets (3,600 episodes) | **57.3%** (`rolt-gr1-k0`) | **60.7%** at K=5 (`rolt-gr1-k5`) |

All numbers: greedy decoding, bf16, vLLM 0.23.

## Repository layout

```
configs/{libero,robotwin,gr1}/       one YAML per setting (K=0 and the K>0 forced-start fine-tune)
rolt/libero/                         LIBERO: dataset, plan codec + grammar, collator, model, Muon, trainer, evaluator,
                                     vLLM LM-head pruning, socket IPC
rolt/robots/                         RoboTwin 2.0 + GR-1: dataset, plan codec + grammar, embodiments, packing collator,
                                     FSDP2 trainer, Muon, vLLM LM-head pruning, policies (plan-ahead, forced start)
scripts/train_libero.py              LIBERO training (torchrun)
scripts/serve_libero.py              LIBERO vLLM plan server (started by eval_libero.py)
scripts/eval_libero.py               LIBERO closed-loop evaluation
scripts/prepare_robotwin.py          RoboTwin training pack from the LeRobot release
scripts/prepare_gr1.py               GR-1 training pack from the LeRobot release
scripts/train_robots.py              RoboTwin / GR-1 training (torchrun)
scripts/serve_robots.py              RoboTwin / GR-1 vLLM plan server
scripts/eval_robotwin.py             RoboTwin 2.0 closed-loop evaluation (official protocol)
scripts/eval_gr1.py                  RoboCasa GR-1 closed-loop evaluation (StarVLA protocol)
docs/{libero,robotwin,gr1}.md        install, data, training, evaluation and expected results per benchmark
requirements/                        train / serve / per-simulator requirements
```

The LIBERO and robot libraries are kept separate on purpose: each matches the code that trained its checkpoints.

## Environments

| Purpose | Python | Key packages |
|---|---|---|
| Training | 3.10 | torch 2.6.0, transformers 5.18.0, trl 0.29.1, accelerate 1.5.2, flash-attn 2.7.4.post1 (robots), lerobot 0.3.3 (LIBERO) |
| vLLM serving (evaluation) | 3.12 | vllm 0.23.0, transformers 5.14.1 |
| LIBERO simulator | 3.10 | LIBERO, robosuite 1.4.0, mujoco 3.2.3 |
| RoboTwin 2.0 simulator | 3.10 | RoboTwin 2.0, sapien 3.0.0b1 (x86 only), mujoco 3.2.3, CuRobo |
| RoboCasa GR-1 simulator | 3.10 | robosuite v1.5.1, robocasa-gr1-tabletop-tasks (`4840e671`), mujoco 3.2.6, StarVLA GR-1 client code |

The vLLM server runs in its own environment and talks to the simulator processes over a Unix socket.

Troubleshooting the serving environment (seen on hosts whose CUDA install lacks headers or whose cuBLAS is not loaded
globally; not needed on a standard CUDA 13 setup): if vLLM fails with `cuda_runtime.h: No such file or directory` while
compiling a FlashInfer sampling kernel, set `VLLM_USE_FLASHINFER_SAMPLER=0` (greedy decoding is unaffected) or point
`CUDA_HOME` at a full CUDA toolkit; if it fails with `undefined symbol: cublasGemmEx`, preload the pip cuBLAS libraries
(`LD_PRELOAD=<venv>/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13:...libcublasLt.so.13`).

## Quick start

```bash
# LIBERO, K=0 model, evaluated at K=0
python scripts/eval_libero.py --model checkpoints/rolt-libero-k0 --server_python envs/serve/bin/python
# LIBERO, K=2 model, real-time plan-ahead with forced start
python scripts/eval_libero.py --model checkpoints/rolt-libero-k2 --server_python envs/serve/bin/python \
    --plan_ahead 2 --plan_ahead_prefix
```

See `docs/libero.md`, `docs/robotwin.md` and `docs/gr1.md` for data preparation, the training commands of each
setting (GPU counts, per-GPU batch and gradient accumulation; keep the global batch when changing the GPU count) and
the evaluation commands.

## DFlash speculative decoding (optional, faster inference)

Both plan servers take `--draft <dflash draft>`: DFlash speculative decoding with a small draft model trained for the
checkpoint (15 drafted tokens per step, verified greedily by the full model). Accuracy stays at the level of decoding
without the draft; the plan servers then also switch to the settings DFlash needs (prefix caching off for the robot
server, FlashAttention 2 and the Triton linear-attention kernel; `--fa3_no_aot` keeps FlashAttention 3 with its
ahead-of-time scheduler off instead, which measured no better on GR-1).

```bash
python scripts/eval_libero.py --model checkpoints/rolt-libero-k2 --draft checkpoints/rolt-libero-k2-dflash \
    --server_python envs/serve/bin/python --plan_ahead 2 --plan_ahead_prefix
python scripts/serve_robots.py --ckpt checkpoints/rolt-robotwin-k3 --draft checkpoints/rolt-robotwin-k3-dflash --socket /tmp/rolt_rt.sock
```

Measured with this code (full protocols, greedy, bf16, vLLM 0.23, H100):

| Benchmark | Plan length | Generation per plan, no draft → DFlash | Accuracy with DFlash | Without |
|---|---|---|---|---|
| RoboTwin 2.0, K=3 forced start | ~216 tokens | 1,634 → 412 ms (episode mean, median), 4.0× | 88.8% | 88.8% |
| RoboCasa GR-1, K=5 forced start | ~90 tokens | 494 → 299 ms (median), 1.7× | 59.2% | 59.9% |
| LIBERO, K=2 forced start (mean of 3 runs) | ~25 tokens | 133 → 106 ms (median), 1.25× | 98.7% | 99.0% |

DFlash pays off for long plans (RoboTwin, GR-1). On LIBERO most of the time is the image prefill, which DFlash does not
shorten. Every evaluator reports per-request generation times (LIBERO: `summary.json`; RoboTwin: `episodes/*.policy.jsonl`;
GR-1: `logs/*.plans.jsonl`).

## Real-time evaluation (optional)

By default the simulator pauses while a plan is generated. With `--realtime` (on the plan server and the evaluator) each
plan is instead scheduled against its own measured generation:
- **Server:** generates one request at a time (batch 1, as for a single robot), streams the plan, and records when every
  keyframe is complete.
- **Robot:** keeps executing the K committed steps. Whenever the plan step it needs next has not been generated yet, it
  holds its last command for whole control steps until it has.
- **Accounting:** control rate = motion steps / (motion + hold steps) x the nominal rate, over every plan request. The
  wait for an episode's first plan can't be hidden by plan-ahead, so it is logged separately (`startup_hold_steps`) and
  not counted. Hold steps never count toward step limits.

Speed-ups:
- **History prefetch** (`--prefetch_history`, robots): encodes the older history frame before the request. LIBERO always
  does this.
- **Output-layer pruning** (`--prune_lm_head`, GR-1): logits only for the plan's tokens. RoboTwin and LIBERO always prune.
- **Vision-encoder CUDA graphs** (`--encoder_graphs`, both servers): vLLM 0.23 has shown rare runaway replies with them,
  so every summary counts `runaway_plans` (0 in all runs below). On LIBERO they cost about 0.3 points of accuracy (both
  models tested) for ~0.7 Hz, so the LIBERO rows below leave them off.

Measured on H100 with DFlash and forced start. Robot rows use all speed-ups, with one simulator per GPU for the control
rate (LIBERO uses one per GPU anyway); accuracy comes from the full protocols.

| Benchmark | K | Control rate | Plan latency p50 / p90 | Accuracy | Without real-time |
|---|---|---|---|---|---|
| LIBERO (`rolt-libero-k2` + `rolt-libero-k2-dflash`) | 2 | 18.6 of 20 Hz | first keyframe 105 / 123 ms | 98.45% | 99.0% |
| LIBERO (mean of 3 runs) | 3 | 19.95 of 20 Hz | first keyframe 102 / 120 ms | 98.45% | 99.0% |
| LIBERO, no draft (mean of 3 runs) | 3 | 19.9 of 20 Hz | first keyframe 132 / 141 ms | 98.5% | 99.0% |
| RoboTwin 2.0 (`rolt-robotwin-k3`) | 3 | 15.0 of 15 Hz | 205 / 376 ms | 88.5% | 88.8% |
| RoboTwin 2.0 | 4 | 15.0 of 15 Hz | 195 / 346 ms | 88.5% | 88.8% |
| RoboCasa GR-1 (`rolt-gr1-k5`) | 5 | 20.0 of 20 Hz | 163 / 209 ms | 59.9% | 59.2% |
| RoboCasa GR-1 | 6 | 20.0 of 20 Hz | 163 / 204 ms | 58.9% | 59.2% |

"Without real-time" is the same checkpoint and draft with the simulator paused during generation, except LIBERO, where it
is the checkpoint at K=2 without DFlash (99.0% over 3 runs; the reported number is 98.97%). On the robots none of the
differences is significant (paired by episode). On LIBERO, 3 runs per setting locate a small real cost in K itself:
planning 3 steps ahead instead of 2 costs about 0.5 points even with the simulator paused (98.55%, p=0.05), while
real-time execution (98.52% vs 98.55%) and DFlash at K=3 (98.45% vs 98.52%) cost nothing measurable. LIBERO needs K=3
for full rate because no setting generates the first keyframe within K=2's 100 ms. Many simulators sharing one server slow generation down: with the eval's default 15 simulators per GPU,
GR-1 runs at 18.7 Hz (K=5) and 19.3 Hz (K=6).

## Checkpoints

Each checkpoint is a Hugging Face directory (`model.safetensors`, config, tokenizer / processor, `dataset_stats.json`).
`dataset_stats.json` is required: it holds the plan format and normalization settings the evaluators read.

| Name | Benchmark | Setting | Initialized from |
|---|---|---|---|
| `rolt-libero-k0` | LIBERO | K=0 | Qwen/Qwen3.5-4B |
| `rolt-libero-k2` | LIBERO | K=2 forced start | `rolt-libero-k0` |
| `rolt-robotwin-k0` | RoboTwin 2.0 | K=0 | Qwen/Qwen3.5-4B |
| `rolt-robotwin-k3` | RoboTwin 2.0 | K=3 forced start | `rolt-robotwin-k0` |
| `rolt-gr1-k0` | RoboCasa GR-1 | K=0 | Qwen/Qwen3.5-4B |
| `rolt-gr1-k5` | RoboCasa GR-1 | K=5 forced start | `rolt-gr1-k0` |

Optional DFlash drafts (`config.json` + `model.safetensors`, ~1.2 GB each), self-distilled onto the checkpoint they serve
from the public z-lab Qwen3.5-4B-DFlash draft:

| Name | Serves |
|---|---|
| `rolt-libero-k2-dflash` | `rolt-libero-k2` |
| `rolt-robotwin-k3-dflash` | `rolt-robotwin-k3` |
| `rolt-gr1-k5-dflash` | `rolt-gr1-k5` |

## License

See `LICENSE` and `NOTICE`. Parts of the LIBERO code derive from NVlabs VLA-0 and vla0-trl (CC BY-NC 4.0).

## Citation

```bibtex
@misc{rolt,
  title  = {RoLT: Robot Learning with Text},
  year   = {2026}
}
```
