# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding, rotate_half
from trl import SFTConfig, TrlParser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rolt.libero import collator as libero_collator, model as libero_model  # noqa: E402
from rolt.libero.dataset import LiberoDataset  # noqa: E402
from rolt.libero.trainer import LiberoArguments  # noqa: E402
from rolt.robots import collator as robots_collator, model as robots_model  # noqa: E402
from rolt.robots.dataset import RoltDataset  # noqa: E402
from rolt.robots.embodiments import EMBODIMENTS  # noqa: E402
from rolt.robots.trainer import RobotsArguments  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger: logging.Logger = logging.getLogger("train_dflash")


def build_target_layer_ids(num_target_layers: int, num_features: int) -> list[int]:
    """dflash.model.build_target_layer_ids: spread over layers 1 .. L-3."""
    if num_features == 1:
        return [num_target_layers // 2]
    start, end = 1, num_target_layers - 3
    return [round(start + i * (end - start) / (num_features - 1)) for i in range(num_features)]


def draft_config(tcfg, layers: int, block: int, target_layer_ids: list[int], mask_token_id: int,
                 heads: int = 32, kv_heads: int = 8, head_dim: int = 128) -> Qwen3Config:
    """Qwen3 config of the draft: target widths for hidden / MLP (shared embeddings and LM head), attention geometry of
    the released Qwen3.5-4B DFlash draft (32 x 128 heads, 8 KV heads), full attention (plans are short)."""
    return Qwen3Config(
        hidden_size=tcfg.hidden_size, intermediate_size=tcfg.intermediate_size, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv_heads,
        head_dim=head_dim, hidden_act="silu",
        rms_norm_eps=tcfg.rms_norm_eps, vocab_size=tcfg.vocab_size, max_position_embeddings=32768,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000}, attention_bias=False,
        tie_word_embeddings=True, layer_types=["full_attention"] * layers, use_sliding_window=False,
        architectures=["DFlashDraftModel"], num_target_layers=tcfg.num_hidden_layers,
        dflash_config={"block_size": block, "mask_token_id": mask_token_id, "target_layer_ids": target_layer_ids},
    )  # fmt: skip


def _rope(q, k, cos, sin):
    q_len = q.size(-2)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos[..., -q_len:, :] + rotate_half(q) * sin[..., -q_len:, :], k * cos + rotate_half(k) * sin


class Attn(nn.Module):
    """dflash.model.Qwen3DFlashAttention (same parameter names): queries from the block, keys/values from
    [context hidden states ; block]."""

    def __init__(self, c: Qwen3Config):
        super().__init__()
        self.hd, self.nh, self.nkv = c.head_dim, c.num_attention_heads, c.num_key_value_heads
        self.q_proj = nn.Linear(c.hidden_size, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, c.hidden_size, bias=False)
        self.q_norm = Qwen3RMSNorm(self.hd, eps=c.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.hd, eps=c.rms_norm_eps)

    def forward(self, x, ctx, cos, sin, mask):
        b, ql = x.shape[:2]
        q = self.q_norm(self.q_proj(x).view(b, ql, self.nh, self.hd)).transpose(1, 2)
        kv_in = torch.cat([ctx, x], dim=1)
        k = self.k_norm(self.k_proj(kv_in).view(b, kv_in.shape[1], self.nkv, self.hd)).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, kv_in.shape[1], self.nkv, self.hd).transpose(1, 2)
        q, k = _rope(q, k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self.o_proj(o.transpose(1, 2).reshape(b, ql, -1))


class Layer(nn.Module):
    def __init__(self, c: Qwen3Config):
        super().__init__()
        self.self_attn = Attn(c)
        self.mlp = Qwen3MLP(c)
        self.input_layernorm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, x, ctx, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), ctx, cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class DFlashDraft(nn.Module):
    """Parameter names = dflash.model.DFlashDraftModel's (and vLLM's qwen3_dflash loader)."""

    def __init__(self, c: Qwen3Config):
        super().__init__()
        self.layers = nn.ModuleList([Layer(c) for _ in range(c.num_hidden_layers)])
        n_feat = len(c.dflash_config["target_layer_ids"])
        self.fc = nn.Linear(n_feat * c.hidden_size, c.hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.norm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(c)

    def forward(self, block_emb, ctx_feat, positions, mask):
        """block_emb (N, B, D) block inputs; ctx_feat (N, C, F*D) target features of the context positions; positions
        (N, C+B) rope positions of [context ; block]; mask (N, 1, B, C+B) bool, True = attend."""
        ctx = self.hidden_norm(self.fc(ctx_feat))
        cos, sin = self.rotary_emb(block_emb, positions)
        x = block_emb
        for layer in self.layers:
            x = layer(x, ctx, cos, sin, mask)
        return self.norm(x)


def load_init(draft: DFlashDraft, init_dir: str) -> None:
    """Initialise from a released DFlash draft (e.g. z-lab/Qwen3.5-4B-DFlash); shape-mismatched tensors (fc when the
    number of target layers differs, extra layers) keep their random init."""
    state = load_file(str(Path(init_dir) / "model.safetensors"))
    own = draft.state_dict()
    use = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    draft.load_state_dict(use, strict=False)
    logger.info("init draft from %s: %d/%d tensors (skipped %s)", init_dir, len(use), len(own),
                sorted(set(own) - set(use))[:8])  # fmt: skip


class Target:
    """Frozen VLM: per forward, the hidden states of the chosen text decoder layers (outputs), the final logits, and the
    rope position ids the text model used (Qwen3.5-VL: 3-D M-RoPE; vLLM gives the DFlash draft component 0)."""

    def __init__(self, model, layer_ids: list[int]):
        self.model = model
        lm = model.model.language_model
        self.embed = lm.embed_tokens
        self.lm_head = model.lm_head
        self.layer_ids = layer_ids
        self.cap: dict = {}
        for i in layer_ids:
            lm.layers[i].register_forward_hook(lambda m, a, o, i=i: self.cap.__setitem__(i, o[0] if isinstance(o, tuple) else o))
        lm.rotary_emb.register_forward_hook(lambda m, a, kw, o: self.cap.__setitem__("pos", a[1] if len(a) > 1 else kw["position_ids"]),
                                            with_kwargs=True)  # fmt: skip

    @torch.no_grad()
    def __call__(self, batch):
        inputs = {k: v for k, v in batch.items() if k != "labels"}
        out = self.model(**inputs)
        feat = torch.cat([self.cap[i] for i in self.layer_ids], dim=-1)
        pos = self.cap["pos"]
        pos = pos[0] if pos.dim() == 3 else pos  # (3, b, T) M-RoPE -> temporal component (b, T), as vLLM
        return feat, out.logits, pos


def dflash_loss(target: Target, draft, batch, block: int, anchors: int, gamma: float, kl_w: float, mask_id: int):
    """One step: per sample, `anchors` random response anchors a with a + block - 1 within the response; draft
    predictions at block positions 1..B-1 vs the target's greedy tokens tok_{a+1..a+B-1} (teacher-forced: the
    target's predictions given the ground-truth prefix, = its own greedy continuation wherever it agrees with
    the data, which is what verification accepts). Returns loss and per-position / chain acceptance."""
    feat, logits, tpos_ids = target(batch)  # (b, T, F*D), (b, T, V), (b, T) target rope positions (M-RoPE dim 0)
    ids, labels = batch["input_ids"], batch["labels"]
    dev = ids.device
    greedy = logits.argmax(-1)  # target's prediction for position t+1 at t
    resp = labels != -100
    sel_b, sel_a = [], []
    for b in range(ids.shape[0]):
        pos = resp[b].nonzero(as_tuple=True)[0]
        if len(pos) < 2:
            continue
        first, last = int(pos[0]) - 1, int(pos[-1])  # anchor = last prompt token .. last response token - 1
        hi = last - 1
        if hi < first:
            continue
        a = torch.randint(first, hi + 1, (anchors,), device=dev)
        sel_b += [b] * anchors
        sel_a += a.tolist()
    if not sel_b:
        return None, None
    # vLLM DFlash: the block starts with the newly verified token tok_a, whose own hidden state is NOT yet in the
    # context (context = positions < a); block positions continue from the target's position of tok_a
    n, T = len(sel_b), ids.shape[1]
    bi = torch.tensor(sel_b, device=dev)
    ai = torch.tensor(sel_a, device=dev)
    ctx = feat[bi]  # (n, T, F*D); mask hides positions >= a
    offs = torch.arange(block, device=dev)
    tok_a = ids[bi, ai]
    block_ids = torch.full((n, block), mask_id, device=dev, dtype=ids.dtype)
    block_ids[:, 0] = tok_a
    block_emb = target.embed(block_ids)
    ctx_pos = tpos_ids[bi]  # (n, T)
    pos_a = ctx_pos.gather(1, ai[:, None])  # (n, 1)
    positions = torch.cat([ctx_pos, pos_a + offs[None]], dim=1)
    kpos = torch.arange(T, device=dev)
    mask = torch.cat([(kpos[None] < ai[:, None]), torch.ones(n, block, dtype=torch.bool, device=dev)], dim=1)
    mask = mask[:, None, None, :].expand(n, 1, block, T + block)
    out = draft(block_emb, ctx, positions, mask)[:, 1:]  # (n, B-1, D): predictions for tok_{a+1..a+B-1}
    # targets: the target's prediction for position a+i, made at a+i-1 (teacher-forced on the data prefix)
    tpos = (ai[:, None] + offs[None, :-1]).clamp(max=T - 1)  # a .. a+B-2
    valid = (ai[:, None] + offs[None, 1:]) <= torch.tensor([int(resp[b].nonzero()[-1]) for b in sel_b], device=dev)[:, None]
    t_logits = logits[bi[:, None], tpos]  # (n, B-1, V)
    s_logits = target.lm_head(out)
    w = torch.exp(-torch.arange(block - 1, device=dev, dtype=torch.float32) / gamma)[None].expand(n, -1)
    w = w * valid
    t_greedy = t_logits.argmax(-1)
    ce = F.cross_entropy(s_logits.float().reshape(-1, s_logits.shape[-1]), t_greedy.reshape(-1), reduction="none").view(n, -1)
    loss = (ce * w).sum() / w.sum()
    if kl_w > 0:
        kl = F.kl_div(F.log_softmax(s_logits.float(), -1), F.log_softmax(t_logits.float(), -1), log_target=True,
                      reduction="none").sum(-1)  # fmt: skip
        loss = loss + kl_w * (kl * w).sum() / w.sum()
    with torch.no_grad():
        eq = (s_logits.argmax(-1) == t_greedy) & valid
        run = torch.cumprod(eq.int(), dim=1)
        full = valid.all(1)
        accept = float(run[full].sum(1).float().mean()) if full.any() else 0.0
        per_pos = [float(eq[:, i][valid[:, i]].float().mean()) for i in range(min(8, block - 1)) if valid[:, i].any()]
    return loss, {"accept_len": accept, "per_pos": per_pos, "blocks": n}


def save(draft: DFlashDraft, cfg: Qwen3Config, out: str) -> None:
    state = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in draft.state_dict().items()
             if not k.startswith("rotary_emb")}  # fmt: skip
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = f"/tmp/dflash_{os.getpid()}.safetensors"
    save_file(state, tmp, metadata={"format": "pt"})
    shutil.copyfile(tmp, f"{out}/model.safetensors")
    os.remove(tmp)
    d = cfg.to_dict()
    d["dtype"] = "bfloat16"
    (Path(out) / "config.json").write_text(json.dumps(d, indent=1))
    logger.info("saved %d draft tensors to %s", len(state), out)


def build_data(config: str, ckpt: str, overrides: list[str]):
    """-> (processor, dataset, collate_fn) of the checkpoint's training recipe, with right-padded (unpacked) batches."""
    if "embodiment" in yaml.safe_load(open(config)):
        args, _ = TrlParser(dataclass_types=[RobotsArguments, SFTConfig]).parse_args_and_config(
            ["--config", config, "--output_dir", "/tmp/dflash_unused", *overrides])
        emb = EMBODIMENTS[args.embodiment]
        processor = robots_model.load_processor(ckpt, emb.img_size)
        dataset = RoltDataset(emb, args.pack_dir, args.video_root, sampling=args.sampling, sampler=args.sampler,
                              forced_start_max=args.forced_start_max, forced_start_prob=args.forced_start_prob)  # fmt: skip
        return processor, dataset, robots_collator.Collator(processor).padded
    args, _ = TrlParser(dataclass_types=[LiberoArguments, SFTConfig]).parse_args_and_config(
        ["--config", config, "--output_dir", "/tmp/dflash_unused", *overrides])
    processor = libero_model.load_processor(ckpt)
    dataset = LiberoDataset(args.root, history=args.history, history_stride=args.history_stride,
                            brightness=args.brightness, contrast=args.contrast, saturation=args.saturation, hue=args.hue,
                            tau=args.tau, rot_per_mm=args.rot_per_mm, control_hz=args.control_hz,
                            plan_horizon=args.plan_horizon, forced_start_max=args.forced_start_max,
                            forced_start_prob=args.forced_start_prob)  # fmt: skip
    return processor, dataset, libero_collator.Collator(processor)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="training config of the checkpoint")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init_draft", default="", help="released DFlash draft to start from (z-lab/Qwen3.5-4B-DFlash)")
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--n_target_feats", type=int, default=8, help="number of target layers read")
    p.add_argument("--anchors", type=int, default=8, help="blocks per sample per step")
    p.add_argument("--gamma", type=float, default=7.0, help="loss weight decay over block positions")
    p.add_argument("--kl", type=float, default=1.0, help="KL-to-target weight added to the CE")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=8, help="samples per GPU")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    args, rest = p.parse_known_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    model = AutoModelForImageTextToText.from_pretrained(args.ckpt, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(dev).eval()
    model.requires_grad_(False)
    processor, dataset, collator = build_data(args.config, args.ckpt, rest)
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=0)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, sampler=sampler, collate_fn=collator,
                                         num_workers=args.workers, drop_last=True,
                                         persistent_workers=args.workers > 0, pin_memory=True)  # fmt: skip

    tcfg = model.config.text_config
    tok = processor.tokenizer
    # mask token: the first id past the tokenizer (an unused embedding row), as in the released Qwen3.5 DFlash drafts
    mask_id = len(tok)
    layer_ids = build_target_layer_ids(tcfg.num_hidden_layers, args.n_target_feats)
    cfg = draft_config(tcfg, args.layers, args.block, layer_ids, int(mask_id))
    draft = DFlashDraft(cfg)
    if args.init_draft:
        load_init(draft, args.init_draft)
    draft = draft.to(dev)
    target = Target(model, layer_ids)
    trainable = nn.parallel.DistributedDataParallel(draft, device_ids=[local]) if ddp else draft
    params = [p_ for n_, p_ in draft.named_parameters() if not n_.startswith("rotary_emb")]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95), foreach=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    )
    if rank == 0:
        logger.info("draft: %d layers, block %d, target layers %s, mask id %d, %.1fM params", args.layers, args.block,
                    layer_ids, mask_id, sum(p_.numel() for p_ in params) / 1e6)  # fmt: skip
    step, epoch, t0, ema = 0, 0, time.time(), None
    while step < args.steps:
        sampler.set_epoch(epoch)
        for batch in loader:
            batch = {k: v.to(dev) if hasattr(v, "to") else v for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, m = dflash_loss(target, trainable, batch, args.block, args.anchors, args.gamma, args.kl, int(mask_id))
            if loss is None:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            ema = m["accept_len"] if ema is None else 0.98 * ema + 0.02 * m["accept_len"]
            if rank == 0 and (step % 20 == 0 or step == 1):
                logger.info("step %d/%d loss %.4f accept_len %.2f (ema %.2f) per_pos %s blocks %d lr %.2e %.2fs/step",
                            step, args.steps, float(loss), m["accept_len"], ema, [round(x, 3) for x in m["per_pos"]],
                            m["blocks"], sched.get_last_lr()[0], (time.time() - t0) / step)  # fmt: skip
            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                save(draft, cfg, args.out)
            if step >= args.steps:
                break
        epoch += 1
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
