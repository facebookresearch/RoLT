# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
# Derived from vla0-trl (https://github.com/MilkClouds/vla0-trl), CC BY-NC 4.0.
"""Chat samples + images -> model inputs whose labels cover only the assistant's plan (minus any forced start)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch

logger: logging.Logger = logging.getLogger(__name__)

_PROBE = "1234567890"


def measure_assistant_suffix(processor: Any) -> int:
    """Token count the chat template appends after the assistant's content (``<|im_end|>\\n`` for Qwen)."""
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": "probe system"}]},
        {"role": "user", "content": [{"type": "text", "text": "probe user"}]},
        {"role": "assistant", "content": [{"type": "text", "text": _PROBE}]},
    ]
    full = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
    prefix = processor.apply_chat_template(conversation[:-1], tokenize=False, add_generation_prompt=True)
    if not full.startswith(prefix + _PROBE):
        return 2
    suffix = full[len(prefix + _PROBE) :]
    return len(processor.tokenizer(suffix, add_special_tokens=False)["input_ids"])


@dataclass
class Collator:
    processor: Any
    _suffix: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # The prompt length is measured from index 0, which only holds with right padding.
        if self.processor.tokenizer.padding_side != "right":
            raise ValueError("tokenizer.padding_side must be 'right'")

    def _n_tokens(self, text: str) -> int:
        return len(self.processor.tokenizer(text, add_special_tokens=False)["input_ids"])

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        if self._suffix is None:
            self._suffix = measure_assistant_suffix(self.processor)
        texts = [
            self.processor.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False, add_vision_id=True
            )
            for ex in examples
        ]
        batch = self.processor(
            text=texts, images=[list(ex["images"]) for ex in examples], return_tensors="pt", padding=True
        )
        labels = batch["input_ids"].clone()
        for i, ex in enumerate(examples):
            n_target = self._n_tokens(ex["target"])
            prompt_len = int(batch["attention_mask"][i].sum().item()) - n_target - self._suffix
            if prompt_len <= 0:
                raise RuntimeError(f"prompt length {prompt_len} for sample {i}")
            labels[i, :prompt_len] = -100
            if ex.get("prefix"):
                # the forced start is given at inference, not a target
                labels[i, prompt_len : prompt_len + min(self._n_tokens(ex["prefix"]), n_target)] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch
