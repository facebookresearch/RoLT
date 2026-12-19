# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The two robots: plan layout, data rates, image history and the system prompt the released checkpoints were trained on."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

ROBOTWIN_PROMPT = (
    "You control a dual-arm ALOHA-AgileX robot: two 6-DoF arms, each with a parallel-jaw gripper, at a table (RoboTwin "
    "2.0 simulation).\n\nInputs:\n  Camera 1: a fixed head camera viewing the table from above and behind the arms.\n"
    "  Camera 2: a camera on the left wrist.\n  Camera 3: a camera on the right wrist.\n  The images come as 2 frames 30 "
    "control steps (2 s) apart, oldest first, each frame giving the cameras in the order above (6 images; the last 3 are "
    "now).\n  The user message is the task instruction.\n\nRobot parts in the plan:\n  L: the left arm (joints+grip)\n"
    "  R: the right arm (joints+grip)\n\nOutput: plan the robot's motion for the next 50 control steps (3.33 s; you will "
    "be asked again after that) as compact keyframe text.\nStart with the current gripper state of L, R as one word each "
    '(open or close), then the keyframes. Keyframes are separated by ";". Each keyframe is: dt | L | R  (one block per '
    "part, in this order). Write = for a part that has not changed since the previous keyframe.\nPart layout: L: j1 j2 "
    "j3 j4 j5 j6 [open|close] | R: j1 j2 j3 j4 j5 j6 [open|close]\n- dt: number of control steps since the previous "
    "keyframe (control runs at 15 Hz).\n- open / close: the gripper command switches at that keyframe and holds until "
    "the next switch; it is written only where it changes.\n- L values: joint 1 (base), joint 2 (shoulder), joint 3 "
    "(elbow), joint 4 (wrist 1), joint 5 (wrist 2), joint 6 (wrist 3) joint angles in degrees, relative to their current "
    "values (at the current image).\n- R values: joint 1 (base), joint 2 (shoulder), joint 3 (elbow), joint 4 (wrist 1), "
    "joint 5 (wrist 2), joint 6 (wrist 3) joint angles in degrees, relative to their current values (at the current "
    "image).\n- All numbers are integers. The motion is a straight line between consecutive keyframes (rotations "
    "interpolate smoothly).\n- Keyframes are placed so the interpolated motion stays within 1 degrees of the intended "
    "joint motion; every gripper switch is its own keyframe.\nOutput only the plan text, nothing else."
)

GR1_PROMPT = (
    "Robot: a Fourier GR-1 humanoid upper body: two 7-DoF arms with 6-DoF dexterous five-finger hands and a 3-DoF waist, "
    "at a table (RoboCasa GR-1 simulation); control at 20 Hz.\nInput: 2 images, oldest first: [head (egocentric, looking "
    "down at the hands)] 4 steps (0.2 s) ago, then [head (egocentric, looking down at the hands)] now. The user message "
    'is the task.\nOutput: a plan for the next 16 steps (0.80 s): first the current level words (LH RH: open/close/idle), '
    'then keyframes "dt | L | R | W | LH | RH" separated by ";". "=" = part unchanged since the previous keyframe.\nL, R '
    "= left arm / right arm, each: shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist yaw, wrist roll, wrist pitch "
    "(deg, absolute commanded targets).\nW = waist: waist yaw, waist pitch, waist roll (deg, absolute commanded "
    "targets).\nLH, RH = left hand / right hand, each: command level open/close/idle, written only where it switches.\n"
    "dt = steps since the previous keyframe. Integers only; straight-line motion between keyframes, within 8 deg of the "
    "intended motion; every level switch is its own keyframe. Output only the plan."
)


@dataclass(frozen=True)
class Embodiment:
    name: str
    spec: list[dict]  # plan parts in text order; types: joints (degrees), grip (open / close), level (open / close / idle)
    n_joints: dict[str, int]
    cameras: list[str]  # LeRobot video keys, in image order
    fps: float
    horizon: int  # control steps per plan
    tau: float  # keyframe tolerance; joints use tau * 0.5 degrees
    history: int  # frames per camera in the prompt
    history_stride: int  # control steps between history frames
    joints_relative: bool  # joint targets written as the change from the plan's frame 0
    joints_anchor: str  # frame 0 of the joint targets: "command" or the measured joints ("state")
    max_new_tokens: int
    system_prompt: str
    img_size: int = 256
    state_parts: list[str] = field(default_factory=list)


ROBOTWIN = Embodiment(
    name="robotwin",
    spec=[{"name": "L", "types": ["joints", "grip"]}, {"name": "R", "types": ["joints", "grip"]}],
    n_joints={"L": 6, "R": 6},
    cameras=["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"],
    fps=15.0,
    horizon=50,
    tau=2.0,
    history=2,
    history_stride=30,
    joints_relative=True,
    joints_anchor="command",
    max_new_tokens=1024,
    system_prompt=ROBOTWIN_PROMPT,
)

GR1 = Embodiment(
    name="gr1",
    spec=[
        {"name": "L", "types": ["joints"]},
        {"name": "R", "types": ["joints"]},
        {"name": "W", "types": ["joints"]},
        {"name": "LH", "types": ["level"]},
        {"name": "RH", "types": ["level"]},
    ],
    n_joints={"L": 7, "R": 7, "W": 3},
    cameras=["observation.images.ego_view"],
    fps=20.0,
    horizon=16,
    tau=16.0,
    history=2,
    history_stride=4,
    joints_relative=False,
    joints_anchor="state",
    max_new_tokens=512,
    system_prompt=GR1_PROMPT,
    state_parts=["L", "R", "W", "LH", "RH"],
)

EMBODIMENTS = {e.name: e for e in (ROBOTWIN, GR1)}


def stats(emb: Embodiment) -> dict:
    """dataset_stats.json written next to every checkpoint; the evaluators read it."""
    return {
        "embodiment": emb.name,
        "horizon": emb.horizon,
        "tau": emb.tau,
        "history": emb.history,
        "history_stride": emb.history_stride,
        "max_new_tokens": emb.max_new_tokens,
        "system_prompt": emb.system_prompt,
    }


def from_checkpoint(ckpt: str) -> Embodiment:
    """The embodiment a checkpoint was trained for, checked against its dataset_stats.json."""
    with open(os.path.join(ckpt, "dataset_stats.json")) as f:
        s = json.load(f)
    emb = EMBODIMENTS[s["embodiment"]]
    if s != stats(emb):
        raise ValueError(f"{ckpt}/dataset_stats.json does not match the {emb.name} settings of this code")
    return emb
