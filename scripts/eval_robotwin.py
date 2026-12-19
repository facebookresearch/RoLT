# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboTwin 2.0 closed-loop evaluation (official protocol: 50 tasks x {demo_clean, demo_randomized} x 100 episodes).

Needs a RoboTwin 2.0 install (``--robotwin_root`` or ``$ROBOTWIN_ROOT``, with assets) and a running plan server
(scripts/serve_robots.py, ``--socket``). Each (config, task) job runs RoboTwin's own ``script/eval_policy.py`` loop
(expert-checked test seeds from 100000) in a subprocess, ``--concurrency`` jobs at a time. Finished episodes are
recorded in ``<out>/episodes/<config>__<task>.jsonl``, so a relaunch resumes exactly; a job whose episode makes no
progress for ``--episode_timeout`` seconds is restarted from the seed after its last finished episode.

  python scripts/eval_robotwin.py --socket /tmp/rolt.sock --out_dir outputs/robotwin_eval [--plan_ahead 3 --forced_start]

``--realtime`` (with ``serve_robots.py --realtime``): the robot runs during generation and holds whenever the plan step it
needs has not been generated yet; summary.json then reports the control rate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TASKS = [
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size", "click_alarmclock",
    "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block", "handover_mic", "hanging_mug", "lift_pot",
    "move_can_pot", "move_pillbottle_pad", "move_playingcard_away", "move_stapler_pad", "open_laptop",
    "open_microwave", "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket", "place_cans_plasticbox",
    "place_container_plate", "place_dual_shoes", "place_empty_cup", "place_fan", "place_mouse_pad",
    "place_object_basket", "place_object_scale", "place_object_stand", "place_phone_stand", "place_shoe",
    "press_stapler", "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object",
    "shake_bottle_horizontally", "shake_bottle", "stack_blocks_three", "stack_blocks_two", "stack_bowls_three",
    "stack_bowls_two", "stamp_seal", "turn_switch",
]  # fmt: skip
EPISODE = re.compile(r"Success rate: (?:\x1b\[\d+m)?(\d+)/(\d+)(?:\x1b\[0m)? =>.*?current seed: (?:\x1b\[\d+m)?(\d+)")


def run_job(a) -> None:
    """Inside the RoboTwin root: RoboTwin's eval loop from seed ``a.start_seed`` for ``a.num_episodes`` episodes."""
    root = Path(a.robotwin_root).resolve()
    os.chdir(root)
    sys.path[:0] = [str(root / "script"), str(root), str(REPO)]
    from rolt.robots.policy import RoboTwinPolicy

    import eval_policy as ep

    mod = types.ModuleType("rolt_policy")
    mod.get_model = lambda usr: RoboTwinPolicy(a.socket, a.plan_ahead, a.forced_start, a.episode_log, a.realtime, a.prefetch_history)
    mod.reset_model = lambda model: model.reset()
    mod.eval = lambda task_env, model, obs: model.step(task_env, obs)
    sys.modules["rolt_policy"] = mod
    loop = ep.eval_policy

    def eval_from_seed(task_name, task_env, args, model, st_seed, **kw):
        kw["test_num"] = a.num_episodes
        return loop(task_name, task_env, args, model, a.start_seed, **kw)

    ep.eval_policy = eval_from_seed
    ep.main({"task_name": a.task, "task_config": a.config, "ckpt_setting": "rolt", "policy_name": "rolt_policy",
             "instruction_type": "unseen", "policy_ckpt_path": "", "seed": 0, "eval_num_episodes": a.num_episodes,
             "eval_output_dir": a.result_dir})  # fmt: skip


def job_cmd(a, cfg: str, task: str, start_seed: int, n: int, out: Path) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--job", "--robotwin_root", a.robotwin_root, "--socket",
           a.socket, "--config", cfg, "--task", task, "--start_seed", str(start_seed), "--num_episodes", str(n),
           "--plan_ahead", str(a.plan_ahead), "--episode_log", str(out / "episodes" / f"{cfg}__{task}.policy.jsonl"),
           "--result_dir", str(out / "robotwin_results" / f"{cfg}__{task}")]  # fmt: skip
    return cmd + (["--forced_start"] if a.forced_start else []) + (["--realtime"] if a.realtime else []) + (["--prefetch_history"] if a.prefetch_history else [])


class Job:
    def __init__(self, a, cfg: str, task: str, out: Path):
        self.a, self.cfg, self.task, self.out = a, cfg, task, out
        self.rec_path = out / "episodes" / f"{cfg}__{task}.jsonl"
        self.recs = [json.loads(line) for line in open(self.rec_path)] if self.rec_path.exists() else []
        self.proc, self.stalls = None, 0

    def done(self) -> bool:
        return len(self.recs) >= self.a.num_episodes

    def start(self) -> None:
        start_seed = self.recs[-1]["seed"] + 1 if self.recs else 100000
        n = self.a.num_episodes - len(self.recs)
        self.log = open(self.out / "logs" / f"{self.cfg}__{self.task}.log", "a")
        self.proc = subprocess.Popen(job_cmd(self.a, self.cfg, self.task, start_seed, n, self.out),
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)  # fmt: skip
        os.set_blocking(self.proc.stdout.fileno(), False)
        self.t_last, self.base, self.prev = time.time(), len(self.recs), 0

    def poll(self) -> bool:
        """Read new output; True while the job still runs."""
        for line in iter(self.proc.stdout.readline, ""):
            self.log.write(line)
            m = EPISODE.search(line)
            if m:
                suc, k, seed = (int(g) for g in m.groups())
                rec = {"seed": seed, "success": suc > self.prev}
                self.prev = suc
                self.recs.append(rec)
                with open(self.rec_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                self.t_last, self.stalls = time.time(), 0
        self.log.flush()
        if self.proc.poll() is not None:
            return False
        if time.time() - self.t_last > self.a.episode_timeout:
            self.stalls += 1
            print(f"{self.cfg}/{self.task}: no episode finished in {self.a.episode_timeout}s, restarting", flush=True)
            self.proc.kill()
            self.proc.wait()
            return False
        return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robotwin_root", default=os.environ.get("ROBOTWIN_ROOT", ""))
    ap.add_argument("--socket", required=True, help="Unix socket of scripts/serve_robots.py")
    ap.add_argument("--out_dir", default="outputs/robotwin_eval")
    ap.add_argument("--plan_ahead", type=int, default=0, help="K: request the next plan K steps early (K=3 model: 3)")
    ap.add_argument("--forced_start", action="store_true", help="write the K steps still running as the plan start")
    ap.add_argument("--realtime", action="store_true", help="robot keeps running during generation; report control rate")
    ap.add_argument("--prefetch_history", action="store_true", help="have the server encode the history frame early")
    ap.add_argument("--tasks", default=":".join(TASKS))
    ap.add_argument("--configs", default="demo_clean:demo_randomized")
    ap.add_argument("--num_episodes", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=3, help="simulator processes at a time")
    ap.add_argument("--episode_timeout", type=int, default=1200, help="seconds without a finished episode")
    ap.add_argument("--max_restarts", type=int, default=3, help="restarts of a stalled job without progress")
    ap.add_argument("--job", action="store_true", help=argparse.SUPPRESS)
    for k in ("config", "task", "episode_log", "result_dir"):
        ap.add_argument(f"--{k}", default="", help=argparse.SUPPRESS)
    ap.add_argument("--start_seed", type=int, default=100000, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if not a.robotwin_root or not (Path(a.robotwin_root) / "script" / "eval_policy.py").exists():
        raise SystemExit("set --robotwin_root / ROBOTWIN_ROOT to the RoboTwin 2.0 checkout")
    if a.job:
        run_job(a)
        return 0
    out = Path(a.out_dir).resolve()
    for d in ("episodes", "logs", "robotwin_results"):
        (out / d).mkdir(parents=True, exist_ok=True)
    a.socket = str(Path(a.socket).resolve())
    todo = [Job(a, c, t, out) for c in a.configs.split(":") for t in a.tasks.split(":")]
    todo = [j for j in todo if not j.done()]
    running: list[Job] = []
    while todo or running:
        while todo and len(running) < a.concurrency:
            j = todo.pop(0)
            j.start()
            running.append(j)
        time.sleep(2)
        for j in list(running):
            if j.poll():
                continue
            running.remove(j)
            if not j.done() and j.stalls and j.stalls <= a.max_restarts:
                todo.append(j)
            elif not j.done():
                print(f"{j.cfg}/{j.task}: stopped after {len(j.recs)}/{a.num_episodes} episodes", flush=True)
            else:
                print(f"{j.cfg}/{j.task}: {sum(r['success'] for r in j.recs)}/{len(j.recs)}", flush=True)
    summary = {}
    for c in a.configs.split(":"):
        for t in a.tasks.split(":"):
            p = out / "episodes" / f"{c}__{t}.jsonl"
            recs = [json.loads(line) for line in open(p)] if p.exists() else []
            summary[f"{c}/{t}"] = {"episodes": len(recs), "successes": sum(r["success"] for r in recs)}
    n = sum(v["episodes"] for v in summary.values())
    s = sum(v["successes"] for v in summary.values())
    summary["total"] = {"episodes": n, "successes": s, "success_rate": s / max(n, 1)}
    if a.realtime:
        eps = [json.loads(line) for p in (out / "episodes").glob("*.policy.jsonl") for line in open(p) if line.strip()]
        rates = [15.0 * e["motion_steps"] / (e["motion_steps"] + e["hold_steps"]) for e in eps if e["motion_steps"]]
        motion, hold = sum(e["motion_steps"] for e in eps), sum(e["hold_steps"] for e in eps)
        summary["control_rate"] = {"hz_mean_over_episodes": round(sum(rates) / max(len(rates), 1), 2),
                                   "hz_overall": round(15.0 * motion / max(motion + hold, 1), 2), "nominal_hz": 15.0,
                                   "motion_steps": motion, "hold_steps": hold,
                                   "startup_hold_steps": sum(e.get("startup_hold_steps", 0) for e in eps),
                                   "runaway_plans": sum(e.get("runaway_plans", 0) for e in eps)}  # fmt: skip
        print(f"control rate {summary['control_rate']['hz_mean_over_episodes']} Hz of 15", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"success rate {s}/{n} = {100 * s / max(n, 1):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
