# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM patch: compute logits only for the plan's allowed tokens.

Every decoding step is restricted to ~20 tokens, yet vLLM multiplies each hidden state by the full 248k x 2560 embedding.
This computes only the allowed rows and scatters them into a -inf full-vocab tensor, so token ids and the sampler are
unchanged; logits over the allowed set equal the full computation up to GEMM accumulation order.
"""

from __future__ import annotations

import sys

import torch


def install(allowed: list[int]) -> None:
    """Patch ``LogitsProcessor._get_logits`` in this process (the engine must run in-process)."""
    from vllm.model_executor.layers import logits_processor as lp

    if getattr(lp.LogitsProcessor, "_rolt_pruned", False):
        return
    original = lp.LogitsProcessor._get_logits
    cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_logits(self, hidden_states, lm_head, embedding_bias):
        weight = getattr(lm_head, "weight", None)
        if weight is None or embedding_bias is not None or weight.dim() != 2 or weight.shape[0] < self.org_vocab_size:
            return original(self, hidden_states, lm_head, embedding_bias)
        key = (weight.data_ptr(), str(weight.device))
        if key not in cache:
            ids = torch.tensor(allowed, dtype=torch.long, device=weight.device)
            cache[key] = (ids, weight.index_select(0, ids).contiguous())
        ids, rows = cache[key]
        small = torch.nn.functional.linear(hidden_states, rows)
        out = small.new_full((hidden_states.shape[0], self.org_vocab_size), float("-inf"))
        out[:, ids] = small
        return out

    lp.LogitsProcessor._get_logits = _get_logits
    lp.LogitsProcessor._rolt_pruned = True
    print(f"[rolt] LM head pruned to {len(allowed)} token ids", file=sys.stderr, flush=True)
