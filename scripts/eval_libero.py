#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (CC BY-NC 4.0); see NOTICE.
"""Evaluate a RoLT checkpoint on LIBERO: 4 suites x 10 tasks x 50 fixed initial states, batch 1.

Runs in the simulator environment and starts ``scripts/serve_libero.py`` with the serving environment's python.

    python scripts/eval_libero.py --model <ckpt> --server_python <serve-venv>/bin/python                # K=0
    python scripts/eval_libero.py --model <ckpt> --server_python ... --plan_ahead 2 --plan_ahead_prefix  # K=2
    add --draft <dflash draft> for DFlash speculative decoding; --realtime to let the robot run during generation (it holds
    whenever the plan step it needs has not been generated yet; summary.json then reports the control rate)

Several GPUs: ``torchrun --nproc-per-node N scripts/eval_libero.py ...`` shards tasks over ranks (one server per GPU).
Results: <log_dir>/<suite>/<task>/results.json and <log_dir>/summary.json (per-suite and overall success rates, and the
per-request generation latency).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint dir with dataset_stats.json")
    p.add_argument("--plan_ahead", type=int, default=0, help="request each plan K control steps before the current ends")
    p.add_argument("--plan_ahead_prefix", action="store_true", help="forced start: the K committed commands begin the plan")
    p.add_argument("--suites", default=",".join(("libero_spatial", "libero_object", "libero_goal", "libero_10")))
    p.add_argument("--max_episodes_per_task", type=int, default=0, help="first N initial states per task (0 = all 50)")
    p.add_argument("--log_dir", default=None, help="default: outputs/eval_libero/<checkpoint name>_k<K>")
    p.add_argument("--server_python", default=os.environ.get("ROLT_SERVE_PYTHON", sys.executable))
    p.add_argument("--gpu_mem", type=float, default=0.4, help="vLLM gpu_memory_utilization")
    p.add_argument("--draft", default=None, help="DFlash draft trained for --model (speculative decoding)")
    p.add_argument("--realtime", action="store_true", help="robot keeps running during generation; report control rate")
    p.add_argument("--encoder_graphs", action="store_true", help="server: CUDA graphs for the vision encoder")
    return p.parse_args()


def start_server(args: argparse.Namespace, gpu: str, sock: str, log_path: str) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = [args.server_python, str(REPO / "scripts" / "serve_libero.py"), "--model", args.model, "--socket", sock,
           "--gpu_mem", str(args.gpu_mem)] + (["--draft", args.draft] if args.draft else [])  # fmt: skip
    cmd += ["--encoder_graphs"] if args.encoder_graphs else []
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    while "[rolt] server ready" not in Path(log_path).read_text():
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}; see {log_path}")
        time.sleep(5)
    return proc


def latency(timings: list[dict]) -> dict:
    """Median / p90 (ms) of the generation time per plan request and of the time to its first new keyframe."""
    def stats(xs):
        xs = sorted(xs)
        return {"median_ms": round(1000 * xs[len(xs) // 2], 1), "p90_ms": round(1000 * xs[int(0.9 * (len(xs) - 1))], 1)}

    if not timings:
        return {}
    return {"requests": len(timings), "plan": stats([t["seconds"] for t in timings]),
            "first_keyframe": stats([t["first_keyframe_s"] for t in timings]),
            "tokens_mean": round(sum(t["tokens"] for t in timings) / len(timings), 1),
            "runaway_plans": sum(bool(t.get("runaway")) for t in timings)}  # fmt: skip


def summarize(log_dir: str, suites: list[str]) -> dict:
    """Per-suite success (mean of task rates, as VLA-0's parse_libero_results.py) and overall (mean of suites)."""
    out = {"suites": {}}
    for suite in suites:
        tasks = {}
        for f in sorted(Path(log_dir, suite).glob("*/results.json")):
            r = json.loads(f.read_text())
            tasks[f.parent.name] = {"success": r["success"], "total": r["total"], "success_rate": r["success"] / r["total"]}
        if tasks:
            out["suites"][suite] = {
                "success_rate": sum(t["success_rate"] for t in tasks.values()) / len(tasks),
                "success": sum(t["success"] for t in tasks.values()),
                "total": sum(t["total"] for t in tasks.values()),
                "tasks": tasks,
            }
    rates = [s["success_rate"] for s in out["suites"].values()]
    out["overall"] = {
        "success_rate": sum(rates) / len(rates) if rates else None,
        "success": sum(s["success"] for s in out["suites"].values()),
        "total": sum(s["total"] for s in out["suites"].values()),
    }
    timings = [t for f in Path(log_dir).glob("*/*/results.json") for t in json.loads(f.read_text()).get("timings", [])]
    out["latency"] = latency(timings)
    steps = [s for f in Path(log_dir).glob("*/*/results.json") for s in json.loads(f.read_text()).get("steps", [])]
    if steps:
        from rolt.libero.evaluator import CONTROL_HZ

        rates = [CONTROL_HZ * s[0] / (s[0] + s[1]) for s in steps if s[0] + s[1]]
        motion, hold = sum(s[0] for s in steps), sum(s[1] for s in steps)
        out["control_rate"] = {"hz_mean_over_episodes": round(sum(rates) / len(rates), 2),
                               "hz_overall": round(CONTROL_HZ * motion / (motion + hold), 2), "nominal_hz": CONTROL_HZ,
                               "motion_steps": motion, "hold_steps": hold,
                               "startup_hold_steps": sum(s[2] for s in steps if len(s) > 2)}  # fmt: skip
    return out


def main() -> None:
    args = parse_args()
    from rolt.libero.evaluator import Episode, make_env, MAX_STEPS, suite_tasks
    from rolt.libero.ipc import PlanClient

    import numpy as np

    suites = args.suites.split(",")
    name = f"{Path(args.model).resolve().name}_k{args.plan_ahead}{'fs' if args.plan_ahead_prefix else ''}"
    log_dir = args.log_dir or str(REPO / "outputs" / "eval_libero" / name)
    stats = json.loads((Path(args.model) / "dataset_stats.json").read_text())

    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    visible = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    gpu = visible[local_rank] if visible else str(local_rank)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = gpu  # a physical device index, like CUDA_VISIBLE_DEVICES entries
    pairs = [(s, t) for s in suites for t in suite_tasks(s)][rank::world]

    os.makedirs(log_dir, exist_ok=True)
    sock = f"/tmp/rolt_libero_{os.getpid()}.sock"
    server = start_server(args, gpu, sock, os.path.join(log_dir, f"server_rank{rank}.log"))
    try:
        client = PlanClient(sock)
        for suite, task in pairs:
            task_dir = os.path.join(log_dir, suite, task)
            if os.path.exists(os.path.join(task_dir, "results.json")):
                continue
            np.random.seed(7)
            env, init_states, instruction = make_env(suite, task)
            n = len(init_states) if args.max_episodes_per_task <= 0 else min(args.max_episodes_per_task, len(init_states))
            outcomes, steps = [], []
            client.timings = []
            for i in range(n):
                ep = Episode(env, client, stats, instruction, args.plan_ahead, args.plan_ahead_prefix, args.realtime)
                outcomes.append(ep.run(init_states[i], MAX_STEPS[suite]))
                steps.append([ep.motion_steps, ep.hold_steps, ep.startup_hold_steps])
                print(f"{suite}/{task} episode {i}: {'success' if outcomes[-1] else 'failure'}", flush=True)
            env.close()
            os.makedirs(task_dir, exist_ok=True)
            with open(os.path.join(task_dir, "results.json"), "w") as f:
                json.dump({"success": sum(outcomes), "total": len(outcomes), "episodes": outcomes,
                           "timings": client.timings, **({"steps": steps} if args.realtime else {})}, f)  # fmt: skip
        client.shutdown()
    finally:
        server.terminate()
        server.wait()

    summary = summarize(log_dir, suites)
    with open(os.path.join(log_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for suite, s in summary["suites"].items():
        print(f"{suite}: {100 * s['success_rate']:.2f}% ({s['success']}/{s['total']})")
    if summary["overall"]["success_rate"] is not None:
        o = summary["overall"]
        print(f"overall: {100 * o['success_rate']:.2f}% ({o['success']}/{o['total']})")
    if summary["latency"]:
        lat = summary["latency"]
        print(f"latency per plan request: plan {lat['plan']['median_ms']} ms median ({lat['plan']['p90_ms']} p90), "
              f"first keyframe {lat['first_keyframe']['median_ms']} ms median ({lat['first_keyframe']['p90_ms']} p90)")
    if "control_rate" in summary:
        c = summary["control_rate"]
        print(f"control rate: {c['hz_mean_over_episodes']} Hz of {c['nominal_hz']:g} (mean over episodes); "
              f"{c['hold_steps']} hold / {c['motion_steps']} motion steps")


if __name__ == "__main__":
    main()
