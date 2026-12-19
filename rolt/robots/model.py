# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5-4B loading, padding-free (packed) forward passes and the plan-only loss."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

logger: logging.Logger = logging.getLogger(__name__)


def load_model(model_id: str) -> torch.nn.Module:
    return AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16,
                                                       attn_implementation="flash_attention_2")  # fmt: skip


def load_processor(model_id: str, img_size: int = 256) -> object:
    """Every image is one camera frame at img_size x img_size: pin the pixel budget so each yields the same tokens."""
    px = img_size * img_size
    processor = AutoProcessor.from_pretrained(model_id, padding_side="right", size={"shortest_edge": px, "longest_edge": px})
    processor.tokenizer.padding_side = "right"
    return processor


def _packed_cu_seqlens(position_ids: torch.Tensor | None) -> torch.Tensor | None:
    """int32 cu_seqlens of a packed (4, 1, L) position_ids (sample starts = text position 0), else None."""
    if position_ids is None or position_ids.ndim != 3 or position_ids.shape[0] != 4 or position_ids.shape[1] != 1:
        return None
    text = position_ids[0, 0]
    starts = (text == 0).nonzero().flatten()
    if starts.numel() == 0 or int(starts[0]) != 0:
        return None
    end = torch.tensor([text.numel()], device=text.device, dtype=starts.dtype)
    return torch.cat([starts, end]).to(torch.int32)


def _language_model_pre_hook(module, args, kwargs):
    if "cu_seq_lens_q" in kwargs or kwargs.get("past_key_values") is not None:
        return None
    cu = _packed_cu_seqlens(kwargs.get("position_ids"))
    if cu is None:
        return None
    lens = (cu[1:] - cu[:-1]).tolist()
    kwargs.update(
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max(lens),
        max_length_k=max(lens),
        use_cache=False,
        # skips building a dense (L, L) block-causal mask for the packed row
        attention_mask={"full_attention": None, "linear_attention": None},
    )
    return args, kwargs


def _varlen_conv(inner):
    """The Gated-DeltaNet short causal conv ignores sample boundaries: insert kernel-1 zeros between samples (exactly the
    per-sample left padding of an unpacked batch), run ``inner``, drop the inserted positions."""

    def conv(hidden_states, weight, bias=None, activation=None, **kwargs):
        cu = kwargs.pop("cu_seq_lens_q", None)
        if cu is None or cu.numel() <= 2:
            return inner(hidden_states, weight, bias, activation=activation, **kwargs)
        if hidden_states.shape[0] != 1:
            raise ValueError(f"packed conv expects one row, got batch {hidden_states.shape[0]}")
        gap = weight.shape[-1] - 1
        seq = hidden_states.shape[-1]
        t = torch.arange(seq, device=hidden_states.device)
        idx = t + gap * torch.bucketize(t, cu[1:].to(t.device, t.dtype), right=True)
        # index_copy / index_select: their backward is a plain scatter / gather (advanced indexing sorts)
        y = hidden_states.new_zeros(*hidden_states.shape[:-1], seq + gap * (cu.numel() - 2))
        y = y.index_copy(-1, idx, hidden_states)
        return inner(y, weight, bias, activation=activation, **kwargs).index_select(-1, idx)

    conv._rolt_varlen = True
    return conv


def enable_packing(model) -> torch.utils.hooks.RemovableHandle:
    """Run packed rows (rolt.robots.collator.pack_batch) as the padded batch would: flash-attention varlen through the
    cu_seqlens injected into the language model only (the vision tower has its own), and a boundary-aware conv."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    if not getattr(M.causal_conv1d_fn, "_rolt_varlen", False):
        M.causal_conv1d_fn = _varlen_conv(M.causal_conv1d_fn)
    return model.model.language_model.register_forward_pre_hook(_language_model_pre_hook, with_kwargs=True)


def plan_loss(model, inputs: dict, num_items_in_batch=None) -> torch.Tensor:
    """Causal-LM cross-entropy with the LM head applied only at supervised positions (same value as the full-logits
    loss: sum over plan tokens / num_items_in_batch)."""
    from torch.distributed.tensor import DTensor

    inputs = dict(inputs)
    labels = inputs.pop("labels")
    core = model.module if hasattr(model, "module") else model
    cap = {}
    handle = core.model.language_model.norm.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o))
    try:
        model(**inputs, logits_to_keep=1, use_cache=False)
    finally:
        handle.remove()
    tgt = labels[:, 1:]
    mask = tgt != -100
    # FSDP2 keeps the root unit (tied embedding / LM head) unsharded between its forward and the backward
    if isinstance(core.lm_head.weight, DTensor):
        raise RuntimeError("lm_head is still sharded outside the forward")
    logits = core.lm_head(cap["h"][:, :-1][mask]).float()
    loss = F.cross_entropy(logits, tgt[mask], reduction="sum")
    denom = num_items_in_batch if num_items_in_batch is not None else mask.sum().clamp(min=1)
    if torch.is_tensor(denom):
        denom = denom.to(loss.device)
    return loss / denom
