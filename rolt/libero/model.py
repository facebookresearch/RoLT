# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
# Derived from vla0-trl (https://github.com/MilkClouds/vla0-trl), CC BY-NC 4.0.
"""Backbone, processor and the plan's token vocabulary."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

IMG_SIZE = 256
# Every image yields the same number of vision tokens: min == max pixels.
PIXELS = IMG_SIZE * IMG_SIZE

_PLAN_STRINGS = ("-", ";", "; ", " -", "open", " open", "close", " close", "open;", "close;")


def load_model(model_id: str) -> torch.nn.Module:
    return AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa")


def load_processor(model_id: str) -> Any:
    processor = AutoProcessor.from_pretrained(
        model_id, padding_side="right", size={"shortest_edge": PIXELS, "longest_edge": PIXELS}
    )
    processor.tokenizer.padding_side = "right"
    return processor


def allowed_token_ids(tokenizer: Any) -> list[int]:
    """Every token a plan can contain, plus EOS: digits, space and the separator / gripper strings."""
    allowed = set()
    for s in [*(str(d) for d in range(10)), " "]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids:
            allowed.add(ids[0])
    if tokenizer.eos_token_id is not None:
        allowed.add(tokenizer.eos_token_id)
    for s in _PLAN_STRINGS:
        allowed.update(tokenizer.encode(s, add_special_tokens=False))
    return sorted(allowed)
