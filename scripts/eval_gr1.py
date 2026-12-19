# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboCasa GR-1 tabletop evaluation, StarVLA protocol: 24 tasks x 50 episodes, 720-step episodes, 12 of the 16 plan
steps executed per request, fixed scene sets.

Needs a running scripts/serve_robots.py (``--socket``) and a StarVLA checkout (``--starvla_root`` or ``$STARVLA_ROOT``)
whose RoboCasa GR-1 client (examples/Robocasa_tabletop/eval_files) runs the simulator unchanged. Three inputs are added
to StarVLA's client: the history frames (``video_delta_indices``; with plan-ahead K every frame of the last K + 4 steps
and the state K steps ago), the native 256 x 256 frames, and the episode boundaries. The policy (rolt.robots.policy
.GR1Policy) runs inside each client process instead of behind StarVLA's websocket server; the plans come from the
shared plan server, which batches the concurrent clients.

Each task's episodes run in client processes of 10 episodes (``--num_workers`` at once). Results: chunks/<task>__c<k>
.json, tasks/<task>.json (per-episode success), summary.json; a rerun skips finished chunks and tasks.

  python scripts/eval_gr1.py --socket /tmp/rolt_gr1.sock --scene_seed 0 --out_dir outputs/gr1_k0_s0
  python scripts/eval_gr1.py --socket /tmp/rolt_gr1.sock --scene_seed 0 --out_dir outputs/gr1_k5_s0 \
      --plan_ahead 5 --forced_start
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rolt.robots.embodiments import GR1  # noqa: E402

TASKS = [
    "PnPCupToDrawerClose", "PnPPotatoToMicrowaveClose", "PnPMilkToMicrowaveClose", "PnPBottleToCabinetClose",
    "PnPWineToCabinetClose", "PnPCanToDrawerClose",
    "PosttrainPnPNovelFromCuttingboardToBasketSplitA", "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA",
    "PosttrainPnPNovelFromCuttingboardToPanSplitA", "PosttrainPnPNovelFromCuttingboardToPotSplitA",
    "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA", "PosttrainPnPNovelFromPlacematToBasketSplitA",
    "PosttrainPnPNovelFromPlacematToBowlSplitA", "PosttrainPnPNovelFromPlacematToPlateSplitA",
    "PosttrainPnPNovelFromPlacematToTieredshelfSplitA", "PosttrainPnPNovelFromPlateToBowlSplitA",
    "PosttrainPnPNovelFromPlateToCardboardboxSplitA", "PosttrainPnPNovelFromPlateToPanSplitA",
    "PosttrainPnPNovelFromPlateToPlateSplitA", "PosttrainPnPNovelFromTrayToCardboardboxSplitA",
    "PosttrainPnPNovelFromTrayToPlateSplitA", "PosttrainPnPNovelFromTrayToPotSplitA",
    "PosttrainPnPNovelFromTrayToTieredbasketSplitA", "PosttrainPnPNovelFromTrayToTieredshelfSplitA",
]  # fmt: skip
N_ACTION_STEPS = 12
MAX_EPISODE_STEPS = 720
FRAME_SIZE = 256
EPISODES_PER_CLIENT = 10
CLIENT_TIMEOUT_S = 3 * 3600
UNSEEDED_DEFAULT_RNG = np.random.default_rng


def env_id(task: str) -> str:
    return f"gr1_unified/{task}_GR1ArmsAndWaistFourierHands_Env"


class SceneSeeder:
    """A deterministic scene per (scene_seed, task, episode index), applied before every reset.

    RoboCasa samples layouts, textures and objects from the env's own generator (env.rng), and several fixtures /
    samplers create unseeded np.random.default_rng() generators; the gym reset seed controls neither. Small placement
    offsets remain between processes.
    """

    def __init__(self, scene_seed: int, env_name: str, episode_offset: int) -> None:
        self.base = scene_seed * 1_000_003 + (zlib.crc32(env_name.encode()) % 100_003) * 1_009
        self.episode = episode_offset
        self.counter = [0, 0]

        def seeded_default_rng(seed=None):
            if seed is None:
                self.counter[1] += 1
                seed = (self.counter[0] * 100_003 + self.counter[1]) % 2**63
            return UNSEEDED_DEFAULT_RNG(seed)

        np.random.default_rng = seeded_default_rng

    def before_reset(self, wrapper) -> None:
        sd = (self.base + self.episode) % 2**32
        self.episode += 1
        self.counter[0], self.counter[1] = sd, 0
        np.random.seed(sd)
        random.seed(sd)
        e = getattr(wrapper, "unwrapped", wrapper)
        while e is not None:
            if isinstance(getattr(e, "rng", None), np.random.Generator):
                e.rng.bit_generator.state = UNSEEDED_DEFAULT_RNG(sd).bit_generator.state
                return
            e = getattr(e, "env", None)
        raise RuntimeError("no RoboCasa env with an .rng generator under the wrapper")


def history_indices(plan_ahead: int) -> tuple[np.ndarray, np.ndarray]:
    """StarVLA multistep-wrapper (video, state) delta indices. Plan-ahead: every frame of the window, since the policy
    picks the frames K + i * stride steps back, and the state rows K steps ago and now."""
    hist, stride, K = GR1.history, GR1.history_stride, plan_ahead
    if K:
        return np.arange(-(K + (hist - 1) * stride), 1), np.array([-K, 0])
    return np.arange(-(hist - 1), 1) * stride, np.array([0])


def run_client(a) -> int:
    """One process, one env: ``--num_episodes`` episodes of ``--client_task`` from episode ``--episode_offset``."""
    from examples.Robocasa_tabletop.eval_files import model2robocasa_interface as M2R
    from examples.Robocasa_tabletop.eval_files import simulation_env as SE
    from examples.Robocasa_tabletop.eval_files.wrappers.multistep_wrapper import MultiStepWrapper

    from rolt.robots.policy import GR1Policy

    env_name = env_id(a.client_task)
    video_idx, state_idx = history_indices(a.plan_ahead)
    SE.MultiStepConfig = functools.partial(SE.MultiStepConfig, video_delta_indices=video_idx,
                                           state_delta_indices=state_idx)  # fmt: skip
    scene = SceneSeeder(a.scene_seed, env_name, a.episode_offset)
    resets: list[float] = []
    orig_reset = MultiStepWrapper.reset

    def reset(self, *ra, **kw):
        scene.before_reset(self)
        resets.append(time.time())
        return orig_reset(self, *ra, **kw)

    MultiStepWrapper.reset = reset
    policy = GR1Policy(a.socket, a.plan_ahead, a.forced_start, N_ACTION_STEPS, a.plan_log, a.realtime, a.prefetch_history)
    if a.realtime:  # chunks grow by their hold steps, which do not count toward the episode's step limit
        orig_step = MultiStepWrapper.step

        def step(self, action):
            self.n_action_steps = N_ACTION_STEPS + policy.chunk_holds
            if self.max_episode_steps is not None:
                self.max_episode_steps += policy.chunk_holds
            return orig_step(self, action)

        def reset_limit(self, *ra, **kw):
            self.max_episode_steps = MAX_EPISODE_STEPS
            return reset(self, *ra, **kw)

        MultiStepWrapper.step, MultiStepWrapper.reset = step, reset_limit
    session = f"{env_name}:{os.getpid()}"
    seen = [0]

    class LocalPolicy:  # stands in for StarVLA's WebsocketClientPolicy
        def __init__(self, *_, **__):
            pass

        def get_server_metadata(self) -> dict:
            return {}

        def predict_action(self, vla_input: dict) -> dict:
            reset_now = len(resets) > seen[0]  # an env reset happened since the last request
            seen[0] = len(resets)
            rows = [policy.act(list(ex["image"]), ex["lang"], ex["state"], session, reset_now)
                    for ex in vla_input["examples"]]  # fmt: skip
            model.n_action_steps = len(rows[0]) if a.realtime else N_ACTION_STEPS
            return {"data": {"actions": np.stack(rows)}}

    M2R.WebsocketClientPolicy = LocalPolicy
    model = M2R.PolicyWarper(policy_ckpt_path=None, image_size=[FRAME_SIZE, FRAME_SIZE], n_action_steps=N_ACTION_STEPS)
    t0 = time.time()
    _, successes = SE.run_evaluation(env_name=env_name, model=model, video_dir=None, n_episodes=a.num_episodes,
                                     n_envs=1, n_action_steps=N_ACTION_STEPS, max_episode_steps=MAX_EPISODE_STEPS)  # fmt: skip
    # resets: the initial one, one per finished episode (autoreset) and run_simulation's final cleanup
    with open(a.result_json, "w") as f:
        json.dump({"successes": [bool(s) for s in successes[: a.num_episodes]],
                   "episode_seconds": np.diff(resets).round(1).tolist()[: a.num_episodes],
                   "seconds": round(time.time() - t0, 1)}, f)  # fmt: skip
    return 0


def merge_task(out: Path, task: str, chunks: list[str]) -> None:
    parts = [out / "chunks" / f"{c}.json" for c in chunks]
    if not all(p.exists() for p in parts):
        return
    rs = [json.loads(p.read_text()) for p in parts]
    succ = [s for r in rs for s in r["successes"]]
    rec = {"task": task, "episodes": len(succ), "successes": sum(succ), "success_rate": sum(succ) / len(succ),
           "per_episode": succ, "episode_seconds": [x for r in rs for x in r["episode_seconds"]]}  # fmt: skip
    (out / "tasks" / f"{task}.json").write_text(json.dumps(rec, indent=1))


def write_summary(out: Path, tasks: list[str], a) -> None:
    recs = {t: json.loads((out / "tasks" / f"{t}.json").read_text()) for t in tasks
            if (out / "tasks" / f"{t}.json").exists()}  # fmt: skip
    n = sum(r["episodes"] for r in recs.values())
    s = sum(r["successes"] for r in recs.values())
    summary = {"tasks_done": len(recs), "tasks": len(tasks), "episodes": n, "successes": s,
               "success_rate": s / n if n else None, "mean_task_success_rate":
               float(np.mean([r["success_rate"] for r in recs.values()])) if recs else None,
               "per_task": {t: r["success_rate"] for t, r in recs.items()}, "scene_seed": a.scene_seed,
               "plan_ahead": a.plan_ahead, "forced_start": a.forced_start, "num_episodes": a.num_episodes}  # fmt: skip
    if a.realtime:
        reqs = [json.loads(line) for p in (out / "logs").glob("*.plans.jsonl") for line in open(p) if line.strip()]
        startup = sum(r.get("startup_hold_steps", 0) for r in reqs)  # waiting for an episode's first plan
        hold = sum(r.get("hold_steps", 0) for r in reqs) - startup
        motion = N_ACTION_STEPS * len(reqs)
        summary["control_rate"] = {"hz": round(20.0 * motion / max(motion + hold, 1), 2), "nominal_hz": 20.0,
                                   "motion_steps": motion, "hold_steps": hold, "startup_hold_steps": startup,
                                   "requests": len(reqs), "runaway_plans": sum(bool(r.get("runaway")) for r in reqs)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[rolt] {len(recs)}/{len(tasks)} tasks, {s}/{n} episodes = {summary['success_rate']}", flush=True)


def client_cmd(a, task: str, offset: int, n: int, res: Path, plan_log: Path) -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), "--client_task", task, "--episode_offset", str(offset),
            "--num_episodes", str(n), "--result_json", str(res), "--plan_log", str(plan_log), "--socket", a.socket,
            "--scene_seed", str(a.scene_seed), "--plan_ahead", str(a.plan_ahead),
            *(["--forced_start"] if a.forced_start else []), *(["--realtime"] if a.realtime else []), *(["--prefetch_history"] if a.prefetch_history else [])]  # fmt: skip


def run_all(a) -> int:
    out = Path(a.out_dir)
    for d in ("tasks", "chunks", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    tasks = [t for t in a.tasks.split(":") if t] or TASKS
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"unknown tasks {sorted(unknown)}")
    units, task_chunks = [], {}
    for t in tasks:
        names = []
        for k, off in enumerate(range(0, a.num_episodes, EPISODES_PER_CLIENT)):
            names.append(f"{t}__c{k}")
            if not (out / "tasks" / f"{t}.json").exists() and not (out / "chunks" / f"{names[-1]}.json").exists():
                units.append((t, names[-1], off, min(EPISODES_PER_CLIENT, a.num_episodes - off)))
        task_chunks[t] = names
    env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", PYTHONHASHSEED="0")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (a.starvla_root, str(REPO), env.get("PYTHONPATH", "")) if p)
    print(f"[rolt] {len(units)} client runs to do ({len(tasks)} tasks)", flush=True)
    running: dict[str, tuple] = {}
    failed = 0
    while units or running:
        while units and len(running) < a.num_workers:
            task, name, off, n = units.pop(0)
            res, log = out / "chunks" / f"{name}.tmp.json", out / "logs" / f"{name}.log"
            res.unlink(missing_ok=True)
            cmd = client_cmd(a, task, off, n, res, out / "logs" / f"{name}.plans.jsonl")
            proc = subprocess.Popen(cmd, cwd=a.starvla_root, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
            running[name] = (proc, task, res, time.time())
        time.sleep(5)
        for name in list(running):
            proc, task, res, t0 = running[name]
            if proc.poll() is None and time.time() - t0 > CLIENT_TIMEOUT_S:
                proc.kill()
                proc.wait()
            if proc.poll() is None:
                continue
            del running[name]
            if proc.returncode == 0 and res.exists():
                r = json.loads(res.read_text())
                res.rename(out / "chunks" / f"{name}.json")
                print(f"[rolt] {name}: {sum(r['successes'])}/{len(r['successes'])} ({r['seconds']} s)", flush=True)
                merge_task(out, task, task_chunks[task])
            else:
                failed += 1
                print(f"[rolt] {name}: FAILED rc={proc.returncode}, see logs/{name}.log (a rerun retries it)", flush=True)
    write_summary(out, tasks, a)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True, help="Unix socket of scripts/serve_robots.py")
    ap.add_argument("--starvla_root", default=os.environ.get("STARVLA_ROOT", ""))
    ap.add_argument("--plan_ahead", type=int, default=0, help="K (K=5 model: 5)")
    ap.add_argument("--forced_start", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="robot keeps running during generation; report control rate")
    ap.add_argument("--prefetch_history", action="store_true", help="have the server encode the history frame early")
    ap.add_argument("--scene_seed", type=int, default=0, help="fixed scene set (reported: mean over 0, 1, 2)")
    ap.add_argument("--tasks", default="", help="colon-separated subset (default: all 24)")
    ap.add_argument("--num_episodes", type=int, default=50, help="episodes per task")
    ap.add_argument("--num_workers", type=int, default=24, help="concurrent simulator processes")
    ap.add_argument("--out_dir", default="outputs/gr1_eval")
    ap.add_argument("--client_task", default="", help=argparse.SUPPRESS)
    ap.add_argument("--episode_offset", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--result_json", default="", help=argparse.SUPPRESS)
    ap.add_argument("--plan_log", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.client_task:
        return run_client(a)
    if not a.starvla_root:
        ap.error("--starvla_root (or $STARVLA_ROOT) is required")
    a.starvla_root = str(Path(a.starvla_root).resolve())
    return run_all(a)


if __name__ == "__main__":
    raise SystemExit(main())
