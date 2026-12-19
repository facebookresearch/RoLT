# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plan text for LIBERO: adaptive keyframes of the commanded end-effector path, in physical units.

A plan made at frame t covers the next `horizon` control steps, relative to the commanded pose at t:

    open; 3 12 35 -4 8 0 0; 5 2 1 -58 0 0 0 close

* The first word is the gripper command to hold from the start (``open`` / ``close``).
* Each ``;``-separated keyframe is ``dt dx dy dz rx ry rz [open|close]``: ``dt`` control steps after the previous
  keyframe; ``dx dy dz`` the position change from the start pose in millimetres and ``rx ry rz`` the rotation change
  ``R R_start^-1`` as a rotation vector in degrees, both in the robot base frame, rounded to integers; an optional
  trailing word switches the gripper at that keyframe.
* Between keyframes the pose is interpolated linearly (slerp for rotation), one target per control step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

OPEN, CLOSE = "open", "close"
_GRIP_WORD = {-1: OPEN, 1: CLOSE}
_WORD_GRIP = {OPEN: -1.0, CLOSE: 1.0}

# Longest plan decode() builds: a runaway dt is well-formed text and would otherwise allocate a huge plan.
MAX_PLAN_STEPS = 2000

# robosuite OSC_POSE default output scaling: an action of 1.0 moves 0.05 m / rotates 0.5 rad per control step.
OSC_POS_SCALE = 0.05
OSC_ROT_SCALE = 0.5


def system_prompt(fps: float, horizon: int) -> str:
    return (
        f"Analyze the input image and plan the robot's motion for the next {horizon} control steps. "
        "Output the plan as text: first the gripper command to start with ('open' or 'close'), then keyframes "
        "separated by ';'. Each keyframe is 'dt dx dy dz rx ry rz', optionally followed by 'open' or 'close' to "
        "switch the gripper there. dt is the number of control steps after the previous keyframe "
        f"(control runs at {fps:g} Hz). dx dy dz is the end-effector position change from its current position in "
        "millimetres, and rx ry rz its rotation change from the current orientation as a rotation vector in degrees, "
        "both in the robot base frame and rounded to integers. The robot moves in a straight line between "
        "keyframes. Provide only the plan. Nothing else."
    )


def _simplify(ys: np.ndarray, a: int, b: int, keep: set) -> None:
    """Ramer-Douglas-Peucker: add to ``keep`` the indices in (a, b) needed for ys (scaled so tolerance == 1)."""
    stack = [(a, b)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        t = np.arange(a, b + 1)
        lin = ys[a] + (ys[b] - ys[a]) * ((t - a) / (b - a))[:, None]
        err = np.linalg.norm(ys[a : b + 1] - lin, axis=1)
        i = int(np.argmax(err))
        if err[i] > 1.0:
            keep.add(a + i)
            stack += [(a, a + i), (a + i, b)]


def keyframe_indices(y: np.ndarray, tau: float, rot_per_mm: float, forced) -> list[int]:
    """Keyframes of a (T, 6) [mm, deg] path, always including 0, T-1 and ``forced``."""
    scale = np.array([tau] * 3 + [tau * rot_per_mm] * 3)
    ys = y / scale
    cuts = sorted({0, len(y) - 1, *[int(f) for f in forced if 0 < f < len(y) - 1]})
    keep = set(cuts)
    for a, b in zip(cuts[:-1], cuts[1:]):
        _simplify(ys, a, b, keep)
    return sorted(keep)


def relative_path(pos: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """(T, 6): position change in mm and rotation change R R_0^-1 in degrees, base frame."""
    r = Rotation.from_rotvec(rotvec)
    drot = (r * r[0].inv()).as_rotvec() * 180.0 / np.pi
    return np.concatenate([(pos - pos[0]) * 1000.0, drot], axis=1)


def encode(pos, rotvec, grip, t: int, tau: float, rot_per_mm: float, forced=()) -> str:
    """Plan text from frame ``t`` to the end of the given path. ``grip`` is the commanded gripper (-1 open, +1 close).
    ``forced``: extra keyframe indices relative to ``t`` (the end of a forced start)."""
    y = relative_path(pos[t:], rotvec[t:])
    g = np.where(np.asarray(grip[t:]) > 0, 1, -1)
    switches = [i for i in range(1, len(g)) if g[i] != g[i - 1]]
    idx = keyframe_indices(y, tau, rot_per_mm, switches + [int(f) for f in forced])
    q = np.rint(y[idx]).astype(int)
    parts = [_GRIP_WORD[int(g[0])]]
    for k in range(1, len(idx)):
        vals = " ".join(str(v) for v in q[k])
        word = f" {_GRIP_WORD[int(g[idx[k]])]}" if g[idx[k]] != g[idx[k] - 1] else ""
        parts.append(f"{idx[k] - idx[k - 1]} {vals}{word}")
    return "; ".join(parts)


def forced_start_text(pos, rotvec, grip, tau: float, rot_per_mm: float) -> str:
    """The K already-scheduled commands written as the beginning of a new plan. Rows 0..K of ``pos``/``rotvec`` are the
    anchor pose and the targets of the K commands; ``grip[i]`` (i < K) is the gripper of command i. The last command's
    gripper is repeated for row K, so the text ends right after the last keyframe's numbers and the model decides
    whether the gripper switches there."""
    g = np.asarray(grip, dtype=np.float64)
    g = np.concatenate([g[: len(pos) - 1], g[len(pos) - 2 : len(pos) - 1]])
    return encode(pos, rotvec, g, 0, tau, rot_per_mm)


def plan_regex(horizon: int, after_forced_start: bool = False) -> str:
    """Regex of a plan: '<open|close>' then '; '-separated keyframes 'dt v1..v6' (dt 1..horizon), each optionally
    followed by ' open' / ' close'; at least one keyframe. ``after_forced_start``: the continuation of a forced start
    that ends inside a keyframe (an optional gripper word, then at least one more keyframe)."""
    num = "(0|-?[1-9][0-9]{0,3})"
    dt = "(" + "|".join(str(d) for d in range(int(horizon), 0, -1)) + ")"
    kf = f"{dt}( {num}){{6}}( (open|close))?"
    return f"( (open|close))?(; {kf})+" if after_forced_start else f"(open|close)(; {kf})+"


@dataclass
class Plan:
    """Per-step absolute targets for steps 1..N after the plan was made (step 0 is the anchor pose)."""

    pos: np.ndarray  # (N, 3) metres, base frame
    rotvec: np.ndarray  # (N, 3)
    grip: np.ndarray  # (N,) -1 open / +1 close

    def __len__(self) -> int:
        return len(self.pos)


_NUM = re.compile(r"^-?\d+$")


def commanded_path(pos0, rotvec0, actions) -> tuple[np.ndarray, np.ndarray]:
    """Integrate delta OSC commands into the commanded pose path starting at (pos0, rotvec0). Row t+1 is the target
    after command t. The commands lead the achieved poses by the controller's tracking error, and contact tasks need
    that lead, so plans are built from (and executed as) commands rather than achieved states."""
    pos = [np.asarray(pos0, dtype=np.float64)]
    rot = [Rotation.from_rotvec(rotvec0)]
    for a in np.asarray(actions, dtype=np.float64)[:-1]:
        pos.append(pos[-1] + OSC_POS_SCALE * a[:3])
        rot.append(Rotation.from_rotvec(OSC_ROT_SCALE * a[3:6]) * rot[-1])
    return np.array(pos), np.array([r.as_rotvec() for r in rot])


def delta_command(plan: Plan, k: int, prev_pos, prev_rotvec) -> list[float]:
    """Delta OSC action that moves the commanded setpoint from the previous target to plan step k."""
    r_k = Rotation.from_rotvec(plan.rotvec[k])
    dp = (plan.pos[k] - prev_pos) / OSC_POS_SCALE
    dr = (r_k * Rotation.from_rotvec(prev_rotvec).inv()).as_rotvec() / OSC_ROT_SCALE
    return [*np.clip(dp, -1.0, 1.0), *np.clip(dr, -1.0, 1.0), float(plan.grip[k])]


def parse(text: str):
    """(start gripper or None, [(dt, values(6), switch or None)]). Stops at the first malformed keyframe."""
    chunks = [c.strip() for c in text.strip().split(";")]
    if not chunks or not chunks[0]:
        return None, []
    start = _WORD_GRIP.get(chunks[0].lower())
    body = chunks[1:] if start is not None else chunks
    out = []
    for c in body:
        toks = c.split()
        switch = None
        if toks and toks[-1].lower() in _WORD_GRIP:
            switch = _WORD_GRIP[toks.pop().lower()]
        if len(toks) != 7 or not all(_NUM.match(x) for x in toks):
            return start, out
        dt = max(1, int(toks[0]))
        out.append((dt, np.array([int(x) for x in toks[1:]], np.float64), switch))
    return start, out


def decode(text: str, pos_now, rotvec_now, grip_now: float) -> Plan:
    """Text -> per-step absolute targets, anchored at the given pose."""
    start, kfs = parse(text)
    g = float(start if start is not None else grip_now)
    r0 = Rotation.from_rotvec(rotvec_now)
    steps = [0]
    vals = [np.zeros(6)]
    switch_at = []
    for dt, v, sw in kfs:
        if steps[-1] + dt > MAX_PLAN_STEPS:
            break
        steps.append(steps[-1] + dt)
        vals.append(v)
        if sw is not None:
            switch_at.append((steps[-1], sw))
    if len(steps) == 1:
        return Plan(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
    steps_a = np.array(steps, float)
    V = np.stack(vals)
    n = int(steps[-1])
    tq = np.arange(1, n + 1, dtype=float)
    dpos = np.stack([np.interp(tq, steps_a, V[:, d]) for d in range(3)], 1) / 1000.0
    key_r = Rotation.from_rotvec(V[:, 3:] * np.pi / 180.0)
    drot = Slerp(steps_a, key_r)(tq)
    pos = pos_now[None] + dpos
    rot = (drot * r0).as_rotvec()
    grip = np.full(n, g)
    for s, sw in switch_at:
        grip[s - 1 :] = sw
    return Plan(pos, rot, grip)


def hold_schedule(text: str, prefix_len: int, marks: list, first_step: int, n_steps: int, dt: float) -> list[int]:
    """Real-time execution of a plan generated while the robot runs: the request is sent ``first_step`` control steps
    (``dt`` seconds each) before plan step ``first_step`` is due, and step i can only run once the keyframe covering it
    has streamed out. ``text`` is the full plan (forced start + generated), ``prefix_len`` the forced start's length,
    ``marks`` the server's [[seconds, generated characters so far], ...]. -> hold steps to insert before each of the plan
    steps first_step .. n_steps - 1 (one control step each)."""
    ends, steps, pos = [], 0, 0
    chunks = text.split(";")
    for j, c in enumerate(chunks):
        pos += len(c) + (j < len(chunks) - 1)
        if j == 0:
            continue
        toks = c.split()
        if not toks or not _NUM.match(toks[0]):
            break
        steps += max(1, int(toks[0]))
        need = pos - prefix_len  # complete once the next ";" (or the end of the text) has streamed
        ready = 0.0 if need <= 0 else next((t for t, n in marks if n >= need), marks[-1][0] if marks else 0.0)
        ends.append((steps, ready))
    done = marks[-1][0] if marks else 0.0
    holds, now = [], first_step * dt
    for i in range(first_step, n_steps):
        ready = next((r for s, r in ends if s >= i + 1), done)
        h = max(0, int(np.ceil((ready - now) / dt - 1e-9)))
        holds.append(h)
        now += (h + 1) * dt
    return holds
