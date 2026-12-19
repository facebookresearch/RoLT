# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Muon for the transformer's 2-D weight matrices, AdamW for everything else.

Moonlight variant (Liu et al. 2025): Nesterov momentum, the update orthogonalised by a quintic Newton-Schulz iteration,
then rescaled by ``0.2 * sqrt(max(rows, cols))`` so its RMS matches a typical AdamW update and the AdamW learning rate
and weight decay carry over. Embeddings, the LM head and non-2-D parameters stay on AdamW.

Under DDP every rank holds the same all-reduced gradient. Each rank orthogonalises only the matrices it owns (balanced
by size, within buckets) and the updates are shared with one ``all_gather`` per bucket; the result equals the
replicated computation. Momentum buffers live only on the owning rank.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn

_ADAMW_NAME_PARTS = ("embed_tokens", "lm_head", "embed", "wte", "wpe")


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately orthogonalise ``g`` (the U V^T of its SVD), computed in bf16."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


def split_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(Muon params, AdamW params), trainable only."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not any(part in name for part in _ADAMW_NAME_PARTS):
            muon.append(p)
        else:
            adamw.append(p)
    return muon, adamw


class Muon(torch.optim.Optimizer):
    """Groups carry ``use_muon``. Both kinds apply decoupled weight decay ``lr * weight_decay``."""

    def __init__(
        self,
        muon_params,
        adamw_params,
        *,
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        bucket_numel: int = 64 * 2**20,
    ) -> None:
        self.bucket_numel = bucket_numel  # per rank; bounds the all_gather buffer
        self._plan = None
        groups = [
            dict(params=list(muon_params), use_muon=True, momentum=momentum, ns_steps=ns_steps),
            dict(params=list(adamw_params), use_muon=False, betas=betas, eps=eps),
        ]
        super().__init__([g for g in groups if g["params"]], dict(lr=lr, weight_decay=weight_decay))

    def _muon_update(self, p: nn.Parameter, group: dict) -> torch.Tensor:
        """Nesterov momentum + Newton-Schulz, scaled to AdamW's update RMS (lr not applied)."""
        g = p.grad
        if g is None:
            return torch.zeros_like(p)
        buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(g))
        buf.mul_(group["momentum"]).add_(g)
        o = newton_schulz(g.add(buf, alpha=group["momentum"]), group["ns_steps"])
        return o.mul_(0.2 * math.sqrt(max(p.size(0), p.size(1))))

    def _make_plan(self, params: list[nn.Parameter], world: int) -> list:
        """Buckets of consecutive params; inside each, params go to the least-loaded rank (largest first). Every rank
        builds the same plan from the same parameter order."""
        buckets, cur, cur_n = [], [], 0
        for i, p in enumerate(params):
            if cur and cur_n + p.numel() > world * self.bucket_numel:
                buckets.append(cur)
                cur, cur_n = [], 0
            cur.append(i)
            cur_n += p.numel()
        if cur:
            buckets.append(cur)
        plan = []
        for idx in buckets:
            load = [0] * world
            owned: list[list[int]] = [[] for _ in range(world)]
            for i in sorted(idx, key=lambda i: -params[i].numel()):
                r = min(range(world), key=lambda r: load[r])
                owned[r].append(i)
                load[r] += params[i].numel()
            plan.append((owned, max(load)))
        return plan

    def _muon_step_distributed(self, group: dict, lr: float) -> None:
        params = group["params"]
        world, rank = dist.get_world_size(), dist.get_rank()
        if self._plan is None:
            self._plan = self._make_plan(params, world)
        dtype, device = params[0].dtype, params[0].device
        for owned, max_len in self._plan:
            flat = torch.zeros(max_len, dtype=dtype, device=device)
            off = 0
            for i in owned[rank]:
                n = params[i].numel()
                flat[off : off + n] = self._muon_update(params[i], group).reshape(-1)
                off += n
            gathered = torch.empty(world * max_len, dtype=dtype, device=device)
            dist.all_gather_into_tensor(gathered, flat)
            for r in range(world):
                off = r * max_len
                for i in owned[r]:
                    p = params[i]
                    n = p.numel()
                    p.add_(gathered[off : off + n].view_as(p), alpha=-lr)
                    off += n

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if wd:
                for p in group["params"]:
                    if p.grad is not None:
                        p.mul_(1 - lr * wd)
            if group["use_muon"]:
                if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                    self._muon_step_distributed(group, lr)
                else:
                    for p in group["params"]:
                        if p.grad is not None:
                            p.add_(self._muon_update(p, group), alpha=-lr)
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(g)
                    state["exp_avg_sq"] = torch.zeros_like(g)
                b1, b2 = group["betas"]
                state["step"] += 1
                state["exp_avg"].mul_(b1).add_(g, alpha=1 - b1)
                state["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1 - b2)
                bc1 = 1 - b1 ** state["step"]
                bc2 = 1 - b2 ** state["step"]
                denom = (state["exp_avg_sq"] / bc2).sqrt_().add_(group["eps"])
                p.addcdiv_(state["exp_avg"], denom, value=-lr / bc1)
        return loss
