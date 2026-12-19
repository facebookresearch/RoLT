# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (CC BY-NC 4.0); see NOTICE.
"""LIBERO closed-loop rollouts driven by plans from the vLLM server.

Each plan covers the next 8 control steps and is decoded against the commanded setpoint, then executed as native delta
OSC commands. A new plan is requested every 8 steps. With plan-ahead K > 0 the next plan is requested K steps before the
current one ends, from the observation at that moment, while the robot keeps executing; with a forced start those K
committed commands are written as the beginning of the new plan's text and the model continues it.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from . import plan_codec

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# Step budgets per suite (longest training demo plus headroom).
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
# Resolution the training demos were rendered at; the model sees images at exactly this size.
RESOLUTION = 256
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
FRAME_SKIP = 10  # steps the simulator settles before the first plan
SEED = 7
REPLAN_EVERY = 8
CONTROL_HZ = 20.0


def _ensure_libero_config() -> None:
    """LIBERO reads absolute paths from $LIBERO_CONFIG_PATH/config.yaml; (re)write it from the installed package when
    it is missing or stale. Must run before ``libero`` is imported."""
    import yaml

    config_dir = os.environ.setdefault("LIBERO_CONFIG_PATH", "/tmp/libero_config")
    config_file = os.path.join(config_dir, "config.yaml")
    os.makedirs(config_dir, exist_ok=True)
    if os.path.exists(config_file):
        with open(config_file) as f:
            existing = yaml.safe_load(f) or {}
        if all(os.path.exists(p) for k, p in existing.items() if k != "datasets"):
            return
    from libero.libero import get_default_path_dict

    with open(config_file, "w") as f:
        yaml.dump(get_default_path_dict(), f)


def suite_tasks(suite: str) -> list[str]:
    _ensure_libero_config()
    from libero.libero import benchmark

    return [t.name for t in benchmark.get_benchmark_dict()[suite]().tasks]


def make_env(suite: str, task_name: str):
    """(env, init_states, instruction). The env seed affects object placement even with a fixed initial state."""
    _ensure_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    tasks = benchmark.get_benchmark_dict()[suite]()
    i = [t.name for t in tasks.tasks].index(task_name)
    task = tasks.tasks[i]
    env = OffScreenRenderEnv(
        bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
        camera_heights=RESOLUTION,
        camera_widths=RESOLUTION,
        camera_depths=True,
    )
    env.seed(SEED)
    return env, tasks.get_task_init_states(i), task.language


def controller_eef_pose(env) -> tuple[np.ndarray, np.ndarray]:
    """(position, rotation vector) of the grip site, the frame the OSC controller targets."""
    robot = env.env.robots[0]
    data = env.env.sim.data
    pos = np.array(data.site_xpos[robot.eef_site_id], dtype=float)
    rotvec = Rotation.from_matrix(np.array(data.site_xmat[robot.eef_site_id]).reshape(3, 3)).as_rotvec()
    return pos, rotvec


def obs_images(observations) -> list[Image.Image]:
    """Observations (oldest first) -> one image per observation and camera, upright (LIBERO renders flipped)."""
    out = []
    for obs in observations:
        for cam in CAMERAS:
            img = obs[cam]
            if img.shape != (RESOLUTION, RESOLUTION, 3):
                raise ValueError(f"{cam} is {img.shape}, expected {RESOLUTION}x{RESOLUTION}")
            out.append(Image.fromarray(np.ascontiguousarray(img[::-1, ::-1]).astype(np.uint8)))
    return out


class Episode:
    """One rollout. ``client`` is an ipc.PlanClient; ``stats`` the checkpoint's dataset_stats.json. ``realtime``: the
    robot does not wait for the simulator-paused generation; each plan is scheduled against its streamed generation times
    (plan_codec.hold_schedule) and the robot holds its setpoint whenever the step it needs has not been generated yet.
    Hold steps do not count toward ``max_steps``; ``motion_steps`` / ``hold_steps`` give the control rate. Holds before
    the episode's first motion step (waiting for its first plan, which plan-ahead cannot hide) are ``startup_hold_steps``."""

    def __init__(self, env, client, stats: dict, instruction: str, plan_ahead: int, forced_start: bool,
                 realtime: bool = False) -> None:  # fmt: skip
        self.env = env
        self.client = client
        self.instruction = instruction
        self.history = int(stats["history"])
        self.stride = int(stats["history_stride"])
        self.tau = float(stats["plan"]["tau"])
        self.rot_per_mm = float(stats["plan"]["rot_per_mm"])
        self.plan_ahead = int(plan_ahead)
        self.forced_start = bool(forced_start) and self.plan_ahead > 0
        self.plan = None
        self.k = 0  # next plan index to execute
        self.since = 0  # steps since the current plan took effect
        self.grip = -1.0
        self.set_p = self.set_r = None  # commanded setpoint
        self.past = []  # observations of the last `stride * (history - 1)` steps, oldest first
        self.pending = None  # plan-ahead plan being "computed" while the current one finishes
        self.pending_age = 0
        self.obs = None
        self.realtime = realtime
        self.holds: dict[int, int] = {}  # plan index -> hold steps still to insert before it
        self.pending_holds: dict[int, int] = {}
        self.motion_steps = self.hold_steps = self.startup_hold_steps = 0

    def run(self, init_state, max_steps: int) -> bool:
        self.env.reset()
        self.obs = self.env.set_init_state(init_state)
        t = 0
        while t < max_steps + FRAME_SKIP:
            if t < FRAME_SKIP:
                self._remember()
                self.obs, _, _, _ = self.env.step([0.0] * 6 + [self.grip])
                t += 1
                continue
            if self.pending is not None and self._needs_plan():
                self._switch_to_pending()
            if self._needs_plan():
                self._request()
            if self.plan_ahead and self.pending is None and self.plan is not None and self._remaining() <= self.plan_ahead:
                self._request(ahead=True)
            hold = self._hold_now()
            self._remember()
            self.obs, _, done, _ = self.env.step([0.0] * 6 + [self.grip] if hold else self._next_action())
            if hold:
                if self.motion_steps:
                    self.hold_steps += 1
                else:
                    self.startup_hold_steps += 1
                # waiting does not use up the episode: undo robosuite's own horizon count for this step
                self.env.env.timestep -= 1
                self.env.env.done = False
                if done:
                    return True
                continue
            t += 1
            self.motion_steps += 1
            self.since += 1
            if self.pending is not None:
                self.pending_age += 1
            if done:
                return True
            self._maybe_prefetch()
        return False

    def _hold_now(self) -> bool:
        """Real-time: the plan step due next has not been generated yet, so the robot holds its setpoint this step."""
        if self.plan is None or self.k >= len(self.plan) or self.holds.get(self.k, 0) <= 0:
            return False
        self.holds[self.k] -= 1
        return True

    def _needs_plan(self) -> bool:
        return self.plan is None or self.k >= len(self.plan) or self.since >= REPLAN_EVERY

    def _remaining(self) -> int:
        """Commands the current plan still executes before it is replaced."""
        return min(len(self.plan) - self.k, REPLAN_EVERY - self.since)

    def _remember(self) -> None:
        self.past.append(self.obs)
        del self.past[: -self.stride * max(self.history - 1, 1)]

    def _history_obs(self) -> list:
        """The `history - 1` older frames, k * stride steps back, oldest first; clamped to the oldest observation."""
        out = []
        for k in range(self.history - 1, 0, -1):
            back = k * self.stride
            out.append(self.past[-back] if len(self.past) >= back else (self.past[0] if self.past else self.obs))
        return out

    def _request(self, ahead: bool = False) -> None:
        images = obs_images([*self._history_obs(), self.obs])
        prefix = self._forced_start_text() if ahead and self.forced_start else ""
        committed = min(self.plan_ahead, self._remaining()) if ahead else 0  # steps the robot runs meanwhile
        text = self.client.plan(images, self.instruction, prefix)
        if self.set_p is None:
            self.set_p, self.set_r = controller_eef_pose(self.env)
        # Anchor on the commanded setpoint, not the measured pose: the commands lead the achieved pose.
        plan = plan_codec.decode(text, self.set_p, self.set_r, self.grip)
        holds = {}
        if self.realtime:
            sched = plan_codec.hold_schedule(text, len(prefix), self.client.last_marks, committed, len(plan),
                                             1.0 / CONTROL_HZ)  # fmt: skip
            holds = {committed + i: h for i, h in enumerate(sched) if h}
        if ahead:
            self.pending, self.pending_age, self.pending_holds = plan, 0, holds
        else:
            self.plan, self.k, self.since, self.holds = plan, 0, 0, holds

    def _switch_to_pending(self) -> None:
        """The plan-ahead plan was anchored at the setpoint `pending_age` steps ago: continue it from that index."""
        lead = self.pending_age
        self.plan, self.k, self.since, self.holds = self.pending, lead, lead, self.pending_holds
        self.pending, self.pending_age, self.pending_holds = None, 0, {}

    def _forced_start_text(self) -> str:
        """The current plan's next min(K, remaining) commands, anchored at the current setpoint, as plan text."""
        n = max(0, min(self.plan_ahead, self._remaining()))
        if n == 0:
            return ""
        k = self.k
        pos = np.concatenate([np.asarray(self.set_p)[None], self.plan.pos[k : k + n]])
        rot = np.concatenate([np.asarray(self.set_r)[None], self.plan.rotvec[k : k + n]])
        return plan_codec.forced_start_text(pos, rot, self.plan.grip[k : k + n], self.tau, self.rot_per_mm)

    def _next_action(self) -> list[float]:
        if self.plan is None or self.k >= len(self.plan):
            return [0.0] * 6 + [self.grip]
        k = self.k
        self.grip = float(self.plan.grip[k])
        action = plan_codec.delta_command(self.plan, k, self.set_p, self.set_r)
        self.set_p, self.set_r = self.plan.pos[k], self.plan.rotvec[k]
        self.k += 1
        return action

    def _steps_to_next_request(self):
        if self.plan is None:
            return None
        rem = self._remaining()
        if not self.plan_ahead:
            return rem
        if self.pending is None:
            return max(0, rem - self.plan_ahead)
        return rem + max(0, REPLAN_EVERY - 2 * self.plan_ahead)

    def _maybe_prefetch(self) -> None:
        """Encode the current observation now if it will be the older history frame of the next request."""
        if self.history == 2 and self._steps_to_next_request() == self.stride:
            self.client.prefetch(obs_images([self.obs]))
