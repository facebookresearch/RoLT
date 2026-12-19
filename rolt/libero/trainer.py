# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (CC BY-NC 4.0); see NOTICE.
"""Training arguments and the SFT trainer (Muon optimizer, resume from weights-only checkpoints)."""

from __future__ import annotations

import functools
import json
import logging
import os
from dataclasses import dataclass, field

from transformers.trainer_utils import get_last_checkpoint
from trl import SFTTrainer

from .muon import Muon, split_params

logger: logging.Logger = logging.getLogger(__name__)

RESUME_REWARMUP_STEPS = 200


@dataclass
class LiberoArguments:
    model_id: str = field(default="Qwen/Qwen3.5-4B", metadata={"help": "HF id or local dir (K=0 output for K>0)"})
    root: str = field(default="data/libero", metadata={"help": "physical-intelligence/libero LeRobot dataset dir"})
    history: int = 2
    history_stride: int = field(default=4, metadata={"help": "dataset frames between history frames"})
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.05
    tau: float = field(default=25.0, metadata={"help": "keyframe tolerance (mm)"})
    rot_per_mm: float = field(default=0.5, metadata={"help": "degrees of rotation counted as 1 mm"})
    control_hz: float = 20.0
    plan_horizon: int = 8
    max_new_tokens: int = field(default=200, metadata={"help": "generation cap at eval"})
    forced_start_max: int = field(default=0, metadata={"help": "forced start K ~ U[1, max] (0: off)"})
    forced_start_prob: float = field(default=0.5, metadata={"help": "fraction of non-first frames with a forced start"})

    def stats(self) -> dict:
        """Written next to the checkpoint as dataset_stats.json; the evaluator reads it."""
        return {
            "history": self.history,
            "history_stride": self.history_stride,
            "plan": {
                "tau": self.tau,
                "rot_per_mm": self.rot_per_mm,
                "control_hz": self.control_hz,
                "horizon": self.plan_horizon,
                "max_new_tokens": self.max_new_tokens,
            },
        }


def resolve_resume(training_args) -> str | None:
    """``resume_from_checkpoint: true`` resumes from the newest checkpoint if there is one, else starts fresh."""
    requested = training_args.resume_from_checkpoint
    if requested in (None, False) or str(requested).lower() == "false":
        return None
    if isinstance(requested, str) and requested.lower() != "true":
        return requested
    if not os.path.isdir(training_args.output_dir):
        return None
    return get_last_checkpoint(training_args.output_dir)


class RoltTrainer(SFTTrainer):
    def create_optimizer(self, model=None):
        if self.optimizer is None:
            args = self.args
            muon, adamw = split_params(self.model if model is None else model)
            logger.info("Muon on %d matrices, AdamW on %d tensors", len(muon), len(adamw))
            self.optimizer = Muon(
                muon,
                adamw,
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
                momentum=0.95,
                betas=(args.adam_beta1, args.adam_beta2),
                eps=args.adam_epsilon,
            )
        return self.optimizer

    def _load_optimizer_and_scheduler(self, checkpoint):
        """Checkpoints are weights-only (``save_only_model``), so the stock Trainer would restart the LR schedule at
        step 0 on resume. Advance it to the resumed step instead and, since the optimizer moments are gone, ramp the
        LR in linearly over RESUME_REWARMUP_STEPS steps."""
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is None or os.path.isfile(os.path.join(checkpoint, "scheduler.pt")):
            return
        with open(os.path.join(checkpoint, "trainer_state.json")) as f:
            step = int(json.load(f).get("global_step", 0))
        if step <= 0 or self.lr_scheduler is None:
            return
        for _ in range(step):
            self.lr_scheduler.step()
        # accelerate's scheduler wrapper forwards reads but not writes: patch the innermost LambdaLR
        inner = self.lr_scheduler
        while hasattr(inner, "scheduler"):
            inner = inner.scheduler

        def ramp(i: int, f=None) -> float:
            return min(1.0, max(0.0, (i - step + 1) / RESUME_REWARMUP_STEPS)) * f(i)

        inner.lr_lambdas = [functools.partial(ramp, f=f) for f in inner.lr_lambdas]
        for g, f in zip(self.optimizer.param_groups, inner.lr_lambdas):
            g["lr"] = g["initial_lr"] * f(step)
        logger.info("Resumed weights-only checkpoint at step %d; LR re-warmup over %d steps", step, RESUME_REWARMUP_STEPS)
