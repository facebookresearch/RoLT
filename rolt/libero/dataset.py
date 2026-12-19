# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (CC BY-NC 4.0); see NOTICE.
"""LIBERO (LeRobot format) as chat samples whose answer is a plan for the next `horizon` control steps."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from einops import rearrange
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

from . import plan_codec

logger: logging.Logger = logging.getLogger(__name__)

CAMERAS = ("image", "wrist_image")


def color_jitter(rgb: np.ndarray, brightness: float, contrast: float, saturation: float, hue: float) -> np.ndarray:
    """(history, cams, H, W, 3) float in [0, 255] -> uint8. One ColorJitter for the whole stack: every frame and camera
    of a sample gets the same jitter parameters and op order."""
    tensor = rearrange(torch.from_numpy(np.ascontiguousarray(rgb)), "... h w c -> ... c h w").contiguous()
    tensor = tensor.float() / 255.0
    tensor = ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)(tensor)
    tensor = (tensor * 255.0).to(torch.uint8)
    return rearrange(tensor, "... c h w -> ... h w c").numpy()


class LiberoDataset(Dataset):
    """Each item: ``messages`` (system, user with 2 cameras x ``history`` images, assistant plan), ``images``,
    ``target`` (the plan text) and, for forced-start samples, ``prefix`` (the loss-masked start of the target)."""

    def __init__(
        self,
        root: str,
        *,
        history: int,
        history_stride: int,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float,
        tau: float,
        rot_per_mm: float,
        control_hz: float,
        plan_horizon: int,
        forced_start_max: int = 0,
        forced_start_prob: float = 0.5,
    ) -> None:
        self.history = history
        self.jitter = (brightness, contrast, saturation, hue)
        self.tau = tau
        self.rot_per_mm = rot_per_mm
        self.plan_horizon = plan_horizon
        self.forced_start_max = int(forced_start_max)
        self.forced_start_prob = float(forced_start_prob)
        self.system_prompt = plan_codec.system_prompt(control_hz, plan_horizon)

        fps = LeRobotDatasetMetadata(repo_id="physical-intelligence/libero", root=root).fps
        offsets = [-x * history_stride / fps for x in range(history - 1, -1, -1)]
        self.dataset = LeRobotDataset(
            repo_id="physical-intelligence/libero", root=root, delta_timestamps={cam: list(offsets) for cam in CAMERAS}
        )
        self.commands = self._load_commands(root)
        logger.info("LiberoDataset: root=%s len=%d fps=%s", root, len(self.dataset), fps)

    @staticmethod
    def _load_commands(root: str) -> dict[int, np.ndarray]:
        """Every episode's delta commands, read once: a plan target needs future commands beyond LeRobot's window."""
        out = {}
        for path in sorted(Path(root).glob("data/chunk-*/episode_*.parquet")):
            df = pd.read_parquet(path, columns=["episode_index", "actions"])
            out[int(df["episode_index"].iloc[0])] = np.stack(df["actions"].to_numpy()).astype(np.float64)
        if not out:
            raise FileNotFoundError(f"no episode parquet files under {root}/data")
        return out

    def _plan_text(self, sample: dict, k: int) -> tuple[str | None, str]:
        """(forced start or None, target) for the plan at frame t whose first ``k`` commands are given: a keyframe is
        forced at k so the target begins exactly with the forced-start text the evaluator writes at plan-ahead time."""
        actions = self.commands[int(sample["episode_index"])]
        grip = np.where(actions[:, -1] > 0, 1.0, -1.0)
        t = int(sample["frame_index"])
        # encode() is relative to its start frame, so only the path's shape matters: integrate from zero.
        pos, rotvec = plan_codec.commanded_path(np.zeros(3), np.zeros(3), actions)
        end = t + self.plan_horizon + 1
        pos, rotvec, grip = pos[:end], rotvec[:end], grip[:end]
        if k > 0 and end <= len(actions):
            target = plan_codec.encode(pos, rotvec, grip, t, self.tau, self.rot_per_mm, forced=[k])
            prefix = plan_codec.forced_start_text(pos[t : t + k + 1], rotvec[t : t + k + 1], grip[t : t + k],
                                                  self.tau, self.rot_per_mm)  # fmt: skip
            if target.startswith(prefix):
                return prefix, target
        return None, plan_codec.encode(pos, rotvec, grip, t, self.tau, self.rot_per_mm)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        sample = self.dataset[idx]
        frames = [rearrange(sample[cam] * 255.0, "hi c h w -> hi 1 h w c") for cam in CAMERAS]
        rgb = color_jitter(torch.cat(frames, dim=1).numpy(), *self.jitter)
        # history-major, then camera: the order the "Picture N:" labels refer to
        images = [Image.fromarray(rgb[j][c]) for j in range(rgb.shape[0]) for c in range(rgb.shape[1])]

        k = 0
        if self.forced_start_max and int(sample["frame_index"]) > 0 and random.random() < self.forced_start_prob:
            k = random.randint(1, self.forced_start_max)
        prefix, target = self._plan_text(sample, k)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": sample["task"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ]
        out = {"messages": messages, "images": images, "target": target}
        if prefix:
            out["prefix"] = prefix
        return out
