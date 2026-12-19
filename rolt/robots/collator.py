# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (CC BY-NC 4.0); see NOTICE.
"""Batch collation: chat-formatted samples -> one packed row of tokens with only the plan supervised."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

import torch

_PROBE = "1234567890"


def assistant_suffix_len(processor: Any) -> int:
    """Tokens the chat template appends after the assistant's content (``<|im_end|>\\n`` = 2 for Qwen)."""
    conv = [
        {"role": "system", "content": [{"type": "text", "text": "probe system"}]},
        {"role": "user", "content": [{"type": "text", "text": "probe user"}]},
        {"role": "assistant", "content": [{"type": "text", "text": _PROBE}]},
    ]
    full = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
    prefix = processor.apply_chat_template(conv[:-1], tokenize=False, add_generation_prompt=True)
    if not full.startswith(prefix + _PROBE):
        return 2
    return len(processor.tokenizer(full[len(prefix + _PROBE) :], add_special_tokens=False)["input_ids"])


@dataclass
class Collator:
    """Right-padded batch with labels on the plan tokens only (the forced start, if any, is not a target), then packed
    into one row: per-sample positions restart at 0 and each sample's first label is masked."""

    processor: Any
    spatial_merge_size: int = 2
    _suffix: Optional[int] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.processor.tokenizer.padding_side != "right":
            raise ValueError("label masking measures the prompt from index 0: the tokenizer must pad on the right")

    def padded(self, examples: list[dict]) -> dict:
        if self._suffix is None:
            self._suffix = assistant_suffix_len(self.processor)
        tok = self.processor.tokenizer
        texts = [self.processor.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False,
                                                    add_vision_id=True) for ex in examples]  # fmt: skip
        batch = self.processor(text=texts, images=[list(ex["images"]) for ex in examples], return_tensors="pt",
                               padding=True)  # fmt: skip
        labels = batch["input_ids"].clone()
        for i, ex in enumerate(examples):
            action_len = len(tok(ex["action_text"], add_special_tokens=False)["input_ids"])
            prompt_len = int(batch["attention_mask"][i].sum().item()) - action_len - self._suffix
            if prompt_len <= 0:
                raise RuntimeError(f"prompt length {prompt_len} for sample {i}")
            labels[i, :prompt_len] = -100
            if ex.get("action_prefix"):
                n_prefix = len(tok(ex["action_prefix"], add_special_tokens=False)["input_ids"])
                labels[i, prompt_len : prompt_len + min(n_prefix, action_len)] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch

    def __call__(self, examples: list[dict]) -> dict:
        return pack_batch(self.padded(examples), self.spatial_merge_size)


def _rope_index(merge: int, batch: dict) -> torch.Tensor:
    """(3, B, L) mRoPE positions of a right-padded batch, by the model's own Qwen3_5Model.get_rope_index."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    shim = SimpleNamespace(
        config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=merge)),
        get_vision_position_ids=lambda *a, **k: Qwen3_5Model.get_vision_position_ids(None, *a, **k),
    )
    pos, _ = Qwen3_5Model.get_rope_index(shim, batch["input_ids"], mm_token_type_ids=batch["mm_token_type_ids"],
                                         image_grid_thw=batch.get("image_grid_thw"),
                                         attention_mask=batch["attention_mask"])  # fmt: skip
    return pos


def pack_batch(batch: dict, spatial_merge_size: int) -> dict:
    """Padded batch -> one row: ``position_ids`` (4, 1, L) = (text position restarting per sample, mRoPE t, h, w)."""
    mrope = _rope_index(spatial_merge_size, batch)
    keep = batch["attention_mask"].bool()
    lens = keep.sum(1)
    ids, labels, text_pos, rope = [], [], [], []
    for i in range(keep.shape[0]):
        m = keep[i]
        ids.append(batch["input_ids"][i, m])
        lab = batch["labels"][i, m].clone()
        lab[0] = -100
        labels.append(lab)
        text_pos.append(torch.arange(int(lens[i]), dtype=mrope.dtype))
        rope.append(mrope[:, i, m])
    out = {
        "input_ids": torch.cat(ids)[None],
        "labels": torch.cat(labels)[None],
        "position_ids": torch.cat([torch.cat(text_pos)[None], torch.cat(rope, dim=1)], dim=0)[:, None],
    }
    for k, v in batch.items():
        if k not in ("input_ids", "labels", "attention_mask", "mm_token_type_ids"):
            out[k] = v
    return out
