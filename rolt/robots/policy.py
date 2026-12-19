# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Closed-loop RoLT policies for RoboTwin 2.0 and GR-1: model inputs, plan execution, plan-ahead and forced start.

Both talk to scripts/serve_robots.py over its Unix socket. Plan-ahead K (K > 0): the next plan is requested K control
steps before the current one ends, from the observation at that moment, and executed from its index K (the simulator
pauses during generation, so this measures the accuracy effect of real-time execution). With forced start, the K steps
still being executed are written as the start of the new plan, encoded exactly like the training targets, and the model
continues from there.
"""

from __future__ import annotations

import json
from multiprocessing.connection import Client

import numpy as np
import torch
from PIL import Image

from . import plan
from .embodiments import Embodiment, GR1, ROBOTWIN


def resize(frames: list[np.ndarray], size: int) -> list[Image.Image]:
    """uint8 frames -> size x size: bilinear without antialiasing in float, truncated to uint8 (as in training)."""
    t = torch.from_numpy(np.stack(frames).astype(np.float32)).permute(0, 3, 1, 2)
    if t.shape[-2:] != (size, size):
        t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return [Image.fromarray(f.astype(np.uint8)) for f in t.permute(0, 2, 3, 1).numpy()]


class PlanClient:
    def __init__(self, socket: str):
        self.conn = Client(socket, family="AF_UNIX")
        self.last_marks: list = []
        self.last_finish = ""

    def __call__(self, images: list[Image.Image], instruction: str, prefix: str = "") -> tuple[str, int, float]:
        """-> (plan text including the forced start, generated tokens, seconds); the streaming marks of the generated
        text ([[seconds, characters], ...]) are left in ``last_marks``."""
        rgb = [im.convert("RGB") for im in images]
        msg = {"image_bytes": [im.tobytes() for im in rgb], "shapes": [[im.height, im.width] for im in rgb],
               "instruction": instruction}  # fmt: skip
        if prefix:
            msg["prefix"] = prefix
        self.conn.send(msg)
        text, ntok, dt, self.last_marks, self.last_finish = self.conn.recv()
        return prefix + text, ntok, dt

    def prefetch(self, images: list[Image.Image]) -> None:
        """Have the server encode future history frames now (they are then in its encoder cache)."""
        rgb = [im.convert("RGB") for im in images]
        self.conn.send({"op": "prefetch", "image_bytes": [im.tobytes() for im in rgb],
                        "shapes": [[im.height, im.width] for im in rgb]})  # fmt: skip
        self.conn.recv()


# ---------------------------------------------------------------------------------------------------- RoboTwin 2.0

ROBOTWIN_CAMERAS = ("head_camera", "left_camera", "right_camera")
ROBOTWIN_VIDEO_HW = (480, 640)  # training video resolution


def robotwin_rows(text: str, grip_now: dict) -> np.ndarray | None:
    """Plan -> (50, 14) rows [L joints change (deg), L grip, R joints change, R grip]; None if unparseable."""
    emb = ROBOTWIN
    start = {}
    for p in emb.spec:
        for t in p["types"]:
            start[f"{p['name']}.{t}"] = np.asarray(grip_now[p["name"]]) if t == "grip" else np.zeros(6)
    try:
        return plan.rows(text, emb.spec, start, emb.horizon)
    except (ValueError, IndexError, RuntimeError, KeyError):
        return None


def robotwin_forced_start(tail: np.ndarray, q_anchor: dict, q_new: dict, grip_now: dict) -> str:
    """The K rows still to run ((K, 14) joint changes from q_anchor, deg) as the start of a plan anchored at q_new."""
    parts = {}
    for s, o in (("L", 0), ("R", 7)):
        absolute = np.stack([np.asarray(q_anchor[s]) + np.deg2rad(tail[k, o : o + 6]) for k in range(len(tail))])
        parts[f"{s}_joints"] = np.concatenate([np.zeros((1, 6)), absolute - np.asarray(q_new[s])[None]])
        parts[f"{s}_grip"] = np.concatenate([[grip_now[s]], tail[:, o + 6]])
    return plan.encode(parts, ROBOTWIN.spec, ROBOTWIN.tau) + "; "


def robotwin_state(task_env) -> tuple[dict, dict]:
    """Arm joints (6 per arm) and grippers (+1 closed; RoboTwin reports 1 = open)."""
    rb = task_env.robot
    js = {"L": np.array(rb.get_left_arm_jointState(), float), "R": np.array(rb.get_right_arm_jointState(), float)}
    return {s: js[s][:6] for s in "LR"}, {s: 1.0 if js[s][6] < 0.5 else -1.0 for s in "LR"}


def execute_joint_rows(task_env, rows: np.ndarray, q_now: dict, on_step=None, holds=None) -> None:
    """``holds[k]``: row k is a real-time hold (the robot waiting for its plan); it does not count toward the task's
    step limit."""
    for k in range(len(rows)):
        act = []
        for s, o in (("L", 0), ("R", 7)):
            act += list(q_now[s] + np.deg2rad(rows[k, o : o + 6])) + [0.0 if rows[k, o + 6] > 0 else 1.0]
        if on_step is not None:
            on_step(k, len(rows))
        before = task_env.take_action_cnt
        task_env.take_action(np.array(act))
        if holds is not None and holds[k] and task_env.take_action_cnt > before:
            task_env.take_action_cnt -= 1
        if task_env.eval_success or task_env.take_action_cnt >= task_env.step_lim:
            break


class RoboTwinPolicy:
    """One plan per call of RoboTwin's eval(): 50 steps executed whole (K = 0), or plan-ahead K. ``realtime``: the robot
    does not wait for a simulator-paused generation; each plan is scheduled against its streamed generation times
    (plan.hold_schedule) and the robot holds its last command whenever the step it needs is not generated yet."""

    def __init__(self, socket: str, plan_ahead: int = 0, forced_start: bool = False, log_path: str = "",
                 realtime: bool = False, prefetch: bool = False):  # fmt: skip
        self.emb: Embodiment = ROBOTWIN
        self.gen = PlanClient(socket)
        self.plan_ahead, self.forced_start, self.log_path, self.realtime = plan_ahead, forced_start, log_path, realtime
        self.prefetch = prefetch
        if plan_ahead * 2 >= self.emb.horizon:
            raise ValueError(f"plan_ahead {plan_ahead} too large for {self.emb.horizon} steps")
        self.reset()

    def reset(self) -> None:
        self.past_obs = []
        self.pending = None
        self.ep = {"chunks": 0, "parse_fail": 0, "tokens": [], "seconds": [], "motion": 0, "hold": 0, "startup_hold": 0,
                   "runaway": 0}

    def _images(self, obs) -> list[Image.Image]:
        h = self.emb.history
        past = ([obs] * (h - 1 - len(self.past_obs)) + self.past_obs)[-(h - 1) :] if h > 1 else []
        return [im for o in past + [obs] for im in self._frames(o)]

    def _frames(self, o) -> list[Image.Image]:
        frames = []
        for cam in ROBOTWIN_CAMERAS:
            f = np.asarray(o["observation"][cam]["rgb"])
            if f.shape[:2] != ROBOTWIN_VIDEO_HW:
                f = np.asarray(Image.fromarray(f).resize(ROBOTWIN_VIDEO_HW[::-1], Image.BILINEAR))
            frames.append(f)
        return resize(frames, self.emb.img_size)

    def _request(self, task_env, obs, prefix: str = "", first_step: int = 0) -> tuple[np.ndarray, dict, dict]:
        """-> (rows, measured joints, real-time holds {plan index: steps}); the robot runs ``first_step`` committed steps
        while this plan is generated."""
        q_now, grip_now = robotwin_state(task_env)
        text, ntok, dt = self.gen(self._images(obs), str(task_env.get_instruction()), prefix)
        self.ep["chunks"] += 1
        self.ep["tokens"].append(ntok)
        self.ep["seconds"].append(dt)
        self.ep["runaway"] += self.gen.last_finish == "length"
        rows = robotwin_rows(text, grip_now)
        if rows is None:
            self.ep["parse_fail"] += 1
            rows = np.zeros((self.emb.horizon, 14))
            rows[:, 6], rows[:, 13] = grip_now["L"], grip_now["R"]
        holds = {}
        if self.realtime:
            sched = plan.hold_schedule(text, len(prefix), self.gen.last_marks, first_step, self.emb.horizon,
                                       1.0 / self.emb.fps)  # fmt: skip
            holds = {first_step + i: h for i, h in enumerate(sched) if h}
            if first_step == 0:  # waiting before the first step: hold the current joints and grippers
                holds["row0"] = np.concatenate([np.zeros(6), [grip_now["L"]], np.zeros(6), [grip_now["R"]]])
        return rows, q_now, holds

    def _execute(self, task_env, rows: np.ndarray, q: dict, start: int, n: int, holds: dict, on_step=None) -> None:
        """Plan rows start .. start + n - 1, each preceded by its real-time hold steps (repeating the previous command)."""
        seq, mask = [], []
        for i in range(start, start + n):
            hold_row = rows[i - 1] if i > 0 else holds.get("row0")
            for _ in range(holds.get(i, 0)):
                seq.append(hold_row)
                mask.append(True)
            seq.append(rows[i])
            mask.append(False)
        if seq:
            execute_joint_rows(task_env, np.stack(seq), q, on_step, mask)
        for m in mask:  # holds before the episode's first motion step wait for its first plan: startup
            if not m:
                self.ep["motion"] += 1
            elif self.ep["motion"]:
                self.ep["hold"] += 1
            else:
                self.ep["startup_hold"] += 1

    def _done(self, task_env) -> bool:
        return bool(task_env.eval_success) or task_env.take_action_cnt >= task_env.step_lim

    def _capture(self, task_env):
        def on_step(k: int, n: int) -> None:  # the history frame, history_stride steps before the next request
            if self.emb.history > 1 and k == n - self.emb.history_stride:
                self.past_obs = (self.past_obs + [task_env.get_obs()])[-(self.emb.history - 1) :]
                if self.prefetch:  # encode this history frame while the robot moves on
                    self.gen.prefetch(self._frames(self.past_obs[-1]))

        return on_step

    def step(self, task_env, obs) -> None:
        if self.plan_ahead:
            self._step_ahead(task_env, obs)
        else:
            rows, q_now, holds = self._request(task_env, obs)
            self._execute(task_env, rows, q_now, 0, len(rows), holds, self._capture(task_env))
        if self._done(task_env):
            self.finish_episode(type(task_env).__name__, bool(task_env.eval_success))

    def _step_ahead(self, task_env, obs) -> None:
        K = self.plan_ahead
        if self.pending is None:
            rows, q_anchor, holds = self._request(task_env, obs)
            start = 0
        else:
            (rows, q_anchor, holds), self.pending, start = self.pending, None, K
        n = self.emb.horizon - start
        n_head = n - K
        head, tail = rows[start : start + n_head], rows[start + n_head : self.emb.horizon]
        self._execute(task_env, rows, q_anchor, start, n_head, holds, self._capture(task_env))
        if self._done(task_env):
            return
        q_meas, grip_now = robotwin_state(task_env)
        # the new plan is anchored at the commanded joints (the training labels' anchor)
        q_req = q_meas
        if len(head):
            q_req = {s: q_anchor[s] + np.deg2rad(head[-1, o : o + 6]) for s, o in (("L", 0), ("R", 7))}
        prefix = robotwin_forced_start(tail, q_anchor, q_req, grip_now) if self.forced_start and len(tail) else ""
        new_rows, _, new_holds = self._request(task_env, task_env.get_obs(), prefix, first_step=K)
        self._execute(task_env, rows, q_anchor, start + n_head, len(tail), holds)
        self.pending = (new_rows, q_req, new_holds)

    def finish_episode(self, task: str, success: bool) -> None:
        if not self.log_path or not self.ep["chunks"]:
            return
        rec = {"task": task, "chunks": self.ep["chunks"], "parse_fail": self.ep["parse_fail"],
               "mean_tokens": float(np.mean(self.ep["tokens"])), "mean_seconds": float(np.mean(self.ep["seconds"])),
               "seconds": [round(float(s), 4) for s in self.ep["seconds"]], "motion_steps": self.ep["motion"],
               "hold_steps": self.ep["hold"], "startup_hold_steps": self.ep["startup_hold"],
               "runaway_plans": self.ep["runaway"], "success": success}  # fmt: skip
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------------------------------- GR-1

# StarVLA's GR-1 29-D action / state layout
GR1_PARTS = (("L", 7), ("R", 7), ("LH", 6), ("RH", 6), ("W", 3))
GR1_HANDS = ("LH", "RH")
GR1_CMD_LO = np.array([-1.7102, -0.0004, -1.4035, -2.8014, -2.0339, -1.494, -1.344,
                       -2.1021, -2.2017, -2.3005, -2.8486, -3.0001, -1.4995, -1.4892,
                       -1.5, -1.5, -1.5, -1.5, -3.0, 0.0, -1.5, -1.5, -1.5, -1.5, -3.0, 3.0,
                       -0.5333, -0.4948, -0.4129])  # fmt: skip
GR1_CMD_HI = np.array([1.4058, 1.2889, 1.2945, 0.0, 2.5636, 1.5, 1.4998,
                       1.5642, 0.0002, 1.7985, 0.0001, 3.0001, 1.4954, 1.4976,
                       1.5, 1.5, 1.5, 1.5, 3.0, 3.0, 1.5, 1.5, 1.5, 1.5, 3.0, 3.0,
                       0.975, 0.3477, 0.531])  # fmt: skip
GR1_HAND_OPEN = np.array([-1.5, -1.5, -1.5, -1.5, -3.0, 3.0])
GR1_HAND_CLOSED = np.array([1.5, 1.5, 1.5, 1.5, 3.0, 3.0])
GR1_LEVEL_VECS = np.stack([GR1_HAND_OPEN, GR1_HAND_CLOSED, np.zeros(6)])


def gr1_state(state, idx: int = -1) -> dict[str, np.ndarray]:
    """StarVLA's GR-1 client sends [sin(q), cos(q)] per part; every value lies in (-pi, pi], so atan2 recovers it."""
    s = np.asarray(state, np.float64).reshape(-1, 2 * sum(d for _, d in GR1_PARTS))[idx]
    out, i = {}, 0
    for name, d in GR1_PARTS:
        out[name] = np.arctan2(s[i : i + d], s[i + d : i + 2 * d])
        i += 2 * d
    return out


def split_gr1(row: np.ndarray) -> dict[str, np.ndarray]:
    out, i = {}, 0
    for name, d in GR1_PARTS:
        out[name] = np.asarray(row[i : i + d], np.float64).copy()
        i += d
    return out


def gr1_rows(text: str, q: dict, hold: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Plan -> (16, 29) absolute targets on the longest decodable prefix (joints from the measured q, hand words ->
    level vectors), the last step held; nothing decodable: ``hold``, else q with idle hands. -> (rows, decoded steps)."""
    spec, H = GR1.spec, GR1.horizon
    anchors = {p["name"]: ({"joints": np.asarray(q[p["name"]], np.float64)} if "joints" in p["types"] else {"level": 2})
               for p in spec}  # fmt: skip
    try:
        dec = plan.decode(text, spec, anchors)
        n = min(H, min(len(next(iter(dec[p["name"]].values()))) for p in spec))
    except ValueError:
        n = 0
    if n == 0:
        if hold is None:
            hold = np.concatenate([np.zeros(6) if name in GR1_HANDS else q[name] for name, _ in GR1_PARTS])
        rows = np.repeat(np.asarray(hold, np.float64)[None], H, axis=0)
    else:
        cols = [GR1_LEVEL_VECS[np.asarray(dec[name]["level"][:n], int)] if name in GR1_HANDS
                else np.asarray(dec[name]["joints"][:n]) for name, _ in GR1_PARTS]  # fmt: skip
        rows = np.concatenate(cols, axis=1)
        rows = np.concatenate([rows, np.repeat(rows[-1:], H - n, axis=0)])
    return np.clip(rows, GR1_CMD_LO, GR1_CMD_HI), n


def gr1_level(vec: np.ndarray) -> int:
    return int(np.argmin(np.abs(GR1_LEVEL_VECS - np.asarray(vec)[None]).sum(1)))


def gr1_forced_start(prev: np.ndarray, q0: dict, K: int, n_exec: int) -> str:
    """Frame 0 = the measured joints at the request and the hand level then, frames 1..K = the K commands of the
    current chunk executed since the request."""
    n = min(n_exec, len(prev))
    cmd = prev[n - K : n]
    before = split_gr1(prev[n - K - 1]) if n - K - 1 >= 0 else None
    parts = {}
    for p in GR1.spec:
        name = p["name"]
        rows = [split_gr1(r)[name] for r in cmd]
        if "joints" in p["types"]:
            parts[f"{name}_joints"] = np.stack([q0[name]] + rows)
        else:
            first = gr1_level(before[name]) if before is not None else gr1_level(rows[0])
            parts[f"{name}_level"] = np.asarray([first] + [gr1_level(r) for r in rows], np.float64)
    return plan.encode(parts, GR1.spec, GR1.tau) + "; "


class GR1Policy:
    """StarVLA-protocol GR-1 policy: one (16, 29) chunk per request, of which the client executes ``n_exec``.
    ``realtime``: real-time hold steps (repeating the previous command, plan.hold_schedule) are placed inside the chunk
    where the plan step due has not been generated yet; ``chunk_holds`` is how many of the executed rows are holds."""

    def __init__(self, socket: str, plan_ahead: int = 0, forced_start: bool = False, n_exec: int = 12,
                 plan_log: str = "", realtime: bool = False, prefetch: bool = False):  # fmt: skip
        self.gen = PlanClient(socket)
        self.plan_ahead, self.forced_start, self.n_exec, self.realtime = plan_ahead, forced_start, n_exec, realtime
        self.prefetch = prefetch
        self.chunk_holds = self.lead_holds = 0
        self.started: set[str] = set()
        self.sessions: dict[str, dict] = {}
        self.prev_rows: dict[str, np.ndarray] = {}
        self.plan_log = open(plan_log, "a") if plan_log else None

    def images(self, frames: list[np.ndarray]) -> list[Image.Image]:
        """All frames of the window, oldest first -> the history frames (plan-ahead: K steps before now)."""
        hist, stride, K = GR1.history, GR1.history_stride, self.plan_ahead
        if K:
            last = len(frames) - 1
            frames = [frames[max(0, last - K - j * stride)] for j in range(hist - 1, -1, -1)]
        frames = ([frames[0]] * max(0, hist - len(frames)) + list(frames))[-hist:]
        return resize([np.asarray(f, np.uint8) for f in frames], GR1.img_size)

    def act(self, frames: list[np.ndarray], instruction: str, state, session: str, reset: bool) -> np.ndarray:
        K = self.plan_ahead
        if reset:
            self.sessions.pop(session, None)
            self.prev_rows.pop(session, None)
            self.started.discard(session)
        prefix = ""
        if K and self.forced_start and session in self.prev_rows:
            prefix = gr1_forced_start(self.prev_rows[session], gr1_state(state, 0), K, self.n_exec)
        ims = self.images(frames)
        if self.prefetch:  # the history frame exists K + 4 steps before this request: its encoding is not on the clock
            self.gen.prefetch(ims[:-1])
        text, ntok, dt = self.gen(ims, instruction, prefix)
        last = self.sessions.get(session)
        hold = None if last is None else np.concatenate([last[name] for name, _ in GR1_PARTS])
        rows, n = gr1_rows(text, gr1_state(state, 0 if K else -1), hold)
        before_k = rows[K - 1] if K else (hold if hold is not None else rows[0])
        if K:
            rows = np.concatenate([rows[K:], np.repeat(rows[-1:], K, axis=0)])
            self.prev_rows[session] = rows
        self.sessions[session] = split_gr1(rows[min(self.n_exec, GR1.horizon) - 1])
        self.chunk_holds = 0
        startup = session not in self.started  # first plan of the episode: its wait cannot be hidden
        self.started.add(session)
        if self.realtime:
            rows = self._with_holds(text, len(prefix), rows, before_k)
        if self.plan_log is not None:
            self.plan_log.write(json.dumps({"session": session, "tokens": int(ntok), "gen_s": round(float(dt), 3),
                                            "decoded_steps": n, "hold_steps": self.chunk_holds,
                                            "startup_hold_steps": self.lead_holds if startup else 0,
                                            "runaway": self.gen.last_finish == "length",
                                            "text": text}) + "\n")  # fmt: skip
            self.plan_log.flush()
        return rows

    def _with_holds(self, text: str, prefix_len: int, rows: np.ndarray, before: np.ndarray) -> np.ndarray:
        """rows[j] is plan step K + j. -> the n_exec plan rows with the scheduled holds inserted (each repeats the
        previous command), so the client executes n_exec + chunk_holds rows."""
        K = self.plan_ahead
        sched = plan.hold_schedule(text, prefix_len, self.gen.last_marks, K, K + self.n_exec, 1.0 / GR1.fps)
        out, prev = [], before
        for j, h in enumerate(sched):
            out += [prev] * h + [rows[j]]
            prev = rows[j]
        self.chunk_holds, self.lead_holds = sum(sched), sched[0] if sched else 0
        return np.stack(out)
