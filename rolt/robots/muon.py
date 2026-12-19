# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Muon for the transformer's 2-D weight matrices, AdamW for everything else.

Moonlight variant (Liu et al. 2025): Nesterov momentum, the update orthogonalised by a quintic Newton-Schulz iteration
(Jordan et al. 2024), then scaled by ``0.2 * sqrt(max(rows, cols))`` so its RMS matches a typical AdamW update and the
AdamW learning rate and weight decay carry over. Embeddings, the LM head and every non-2-D parameter stay on AdamW.

Under FSDP2 (rolt.robots.trainer) parameters and gradients are DTensors sharded on dim 0. Momentum is elementwise and
stays sharded; Newton-Schulz needs whole matrices, so each matrix has one owner in the shard group: an ``all_to_all``
sends the row slices to the owner, which orthogonalises and returns each rank its rows. The result equals single-process
Muon on the full parameters.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard

_ADAMW_NAME_PARTS = ("embed_tokens", "lm_head", "embed", "wte", "wpe")


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


def _row_split(rows: int, n: int) -> list[int]:
    """Rows per shard of a dim-0 ``Shard`` over ``n`` ranks (torch.chunk, padded with empty shards, as FSDP2)."""
    sizes = [c.shape[0] for c in torch.empty(rows, 0).chunk(n)]
    return sizes + [0] * (n - len(sizes))


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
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
    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adamw_params: Iterable[nn.Parameter],
        *,
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        bucket_numel: int = 64 * 2**20,
    ) -> None:
        self.bucket_numel = bucket_numel  # per rank; bounds the all_to_all buffers
        self._plan = None
        groups = [
            dict(params=list(muon_params), use_muon=True, momentum=momentum, ns_steps=ns_steps),
            dict(params=list(adamw_params), use_muon=False, betas=betas, eps=eps),
        ]
        super().__init__([g for g in groups if g["params"]], dict(lr=lr, weight_decay=weight_decay))

    def _make_plan(self, params: list[nn.Parameter], world: int) -> list:
        """Buckets of consecutive params; inside each, params go to the least-loaded rank (largest first)."""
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

    @staticmethod
    def _shard_group(params: list[nn.Parameter]):
        """(process group, size, rank) of the mesh dim the DTensor params are row-sharded on."""
        p0 = params[0]
        for p in params:
            if not isinstance(p, DTensor) or p.device_mesh != p0.device_mesh or p.placements != p0.placements:
                raise ValueError("Muon: sharded params must all be DTensors on one mesh with one placement")
        dims = [d for d, pl in enumerate(p0.placements) if pl != Replicate()]
        if len(dims) != 1 or p0.placements[dims[0]] != Shard(0):
            raise ValueError(f"Muon: expected one Shard(0) mesh dim, got {p0.placements}")
        mesh = p0.device_mesh
        return mesh.get_group(dims[0]), mesh.size(dims[0]), mesh.get_local_rank(dims[0])

    def _muon_step_sharded(self, group: dict, lr: float) -> None:
        params = group["params"]
        pg, n, me = self._shard_group(params)
        if self._plan is None:
            self._plan = self._make_plan(params, n)
        mu = group["momentum"]
        splits = [_row_split(p.shape[0], n) for p in params]
        for owned, _ in self._plan:
            mine = [[i for i in owned[r] if params[i].grad is not None] for r in range(n)]
            u = {}
            for r in range(n):
                for i in mine[r]:
                    p = params[i]
                    g = _local(p.grad)
                    if g.shape[0] != splits[i][me]:
                        raise RuntimeError(f"Muon: local rows {g.shape[0]} != expected {splits[i][me]}")
                    buf = _local(self.state[p].setdefault("momentum_buffer", torch.zeros_like(p.grad)))
                    buf.mul_(mu).add_(g)
                    u[i] = g.add(buf, alpha=mu)
            send_sizes = [sum(u[i].numel() for i in mine[r]) for r in range(n)]
            recv_sizes = [sum(splits[i][r] * params[i].shape[1] for i in mine[me]) for r in range(n)]
            ref = _local(params[0])
            send = torch.cat([u[i].reshape(-1) for r in range(n) for i in mine[r]] + [ref.new_empty(0)])
            recv = ref.new_empty(sum(recv_sizes))
            dist.all_to_all_single(recv, send, recv_sizes, send_sizes, group=pg)
            pieces = [[] for _ in range(n)]
            offs = [0] * n
            parts = recv.split(recv_sizes)
            for i in mine[me]:
                p = params[i]
                rows = []
                for r in range(n):
                    k = splits[i][r] * p.shape[1]
                    rows.append(parts[r][offs[r] : offs[r] + k].view(splits[i][r], p.shape[1]))
                    offs[r] += k
                o = newton_schulz(torch.cat(rows), group["ns_steps"])
                o.mul_(0.2 * math.sqrt(max(p.shape[0], p.shape[1])))
                for r, chunk in enumerate(o.split(splits[i])):
                    pieces[r].append(chunk.reshape(-1))
            back = torch.cat([t for r in range(n) for t in pieces[r]] + [ref.new_empty(0)])
            upd = ref.new_empty(sum(send_sizes))
            dist.all_to_all_single(upd, back, send_sizes, recv_sizes, group=pg)
            parts = upd.split(send_sizes)
            for r in range(n):
                off = 0
                for i in mine[r]:
                    loc = _local(params[i])
                    loc.add_(parts[r][off : off + loc.numel()].view_as(loc), alpha=-lr)
                    off += loc.numel()

    def _muon_update(self, p: nn.Parameter, group: dict) -> torch.Tensor:
        buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(p.grad))
        buf.mul_(group["momentum"]).add_(p.grad)
        o = newton_schulz(p.grad.add(buf, alpha=group["momentum"]), group["ns_steps"])
        return o.mul_(0.2 * math.sqrt(max(p.size(0), p.size(1))))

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
                        _local(p).mul_(1 - lr * wd)
            if group["use_muon"]:
                if isinstance(group["params"][0], DTensor):
                    self._muon_step_sharded(group, lr)
                else:  # unsharded (single process): the same update
                    for p in group["params"]:
                        if p.grad is not None:
                            p.add_(self._muon_update(p, group), alpha=-lr)
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = _local(p.grad)
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.grad)
                    state["exp_avg_sq"] = torch.zeros_like(p.grad)
                b1, b2 = group["betas"]
                state["step"] += 1
                exp_avg, exp_avg_sq = _local(state["exp_avg"]), _local(state["exp_avg_sq"])
                exp_avg.mul_(b1).add_(g, alpha=1 - b1)
                exp_avg_sq.mul_(b2).addcmul_(g, g, value=1 - b2)
                bc1 = 1 - b1 ** state["step"]
                bc2 = 1 - b2 ** state["step"]
                denom = (exp_avg_sq / bc2).sqrt_().add_(group["eps"])
                _local(p).addcdiv_(exp_avg, denom, value=-lr / bc1)
        return loss
