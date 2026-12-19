# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training arguments, FSDP2 hybrid sharding and the SFT trainer for the robot benchmarks."""

from __future__ import annotations

import gc
import logging
import os
import shutil
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn
from transformers import TrainerCallback
from transformers.trainer import SCHEDULER_NAME
from trl import SFTTrainer

from .model import plan_loss

logger: logging.Logger = logging.getLogger(__name__)

OPTIMIZER_DIR = "optimizer_dcp"


@dataclass
class RobotsArguments:
    embodiment: str = field(default="robotwin", metadata={"help": "robotwin or gr1"})
    model_id: str = field(default="Qwen/Qwen3.5-4B", metadata={"help": "HF id or local dir (the K=0 output for K>0)"})
    pack_dir: str = field(default="data/robotwin_pack", metadata={"help": "output of scripts/prepare_<bench>.py"})
    video_root: str = field(default="data/robotwin", metadata={"help": "the raw LeRobot dataset root (videos)"})
    sampling: str = field(default="frames", metadata={"help": "frames or per_dataset"})
    sampler: str = field(default="legacy", metadata={"help": "legacy or stratified"})
    forced_start_max: int = field(default=0, metadata={"help": "forced start K ~ U[1, max] (0: off)"})
    forced_start_prob: float = field(default=0.5, metadata={"help": "fraction of non-first frames with a forced start"})
    fsdp_shard_size: int = field(default=0, metadata={"help": "GPUs per FSDP2 shard group (0: GPUs per node)"})


# ---------------------------------------------------------------------- FSDP2 (shard within a node, replicate across)


def is_fsdp2(model: nn.Module) -> bool:
    from torch.distributed.fsdp import FSDPModule

    return isinstance(model, FSDPModule)


def apply_hsdp(model: nn.Module, device: torch.device, shard_size: int = 0) -> None:
    """Shard ``model`` in place on a (replicate, shard) mesh: every vision block and decoder layer is a unit, the root
    keeps the tied embedding / LM head together. bf16 parameters, all-gathers and reduce-scatters."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("FSDP2 needs torch.distributed initialised (launch with torchrun)")
    world = dist.get_world_size()
    shard = shard_size or int(os.environ.get("LOCAL_WORLD_SIZE", world))
    if world % shard:
        raise ValueError(f"fsdp_shard_size={shard} must divide world_size={world}")
    mesh = init_device_mesh(device.type, (world // shard, shard), mesh_dim_names=("replicate", "shard"))
    dtype = next(model.parameters()).dtype
    model.to(device)
    kw = {"mesh": mesh, "mp_policy": MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)}
    for unit in list(model.model.visual.blocks) + list(model.model.language_model.layers):
        fully_shard(unit, **kw)
    fully_shard(model, **kw)
    if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
        raise RuntimeError("fully_shard broke the embed_tokens / lm_head tie")


def _tied_names(model: nn.Module) -> list[tuple[str, str]]:
    first, pairs = {}, []
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) in first:
            pairs.append((name, first[id(p)]))
        else:
            first[id(p)] = name
    return pairs


def full_state_dict(model: nn.Module) -> dict:
    """Full CPU state dict on rank 0 (collective), tied duplicates dropped as save_pretrained does."""
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions

    state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    for name, _ in _tied_names(model):
        state.pop(name, None)
    return state


def load_full_state_dict(model: nn.Module, ckpt_dir: str) -> None:
    """HF safetensors read on rank 0 and broadcast into the shards (collective)."""
    from safetensors import safe_open
    from torch.distributed.checkpoint.state_dict import set_model_state_dict, StateDictOptions

    keys = set(model.state_dict().keys())
    state = {}
    if dist.get_rank() == 0:
        for fn in sorted(f for f in os.listdir(ckpt_dir) if f.endswith(".safetensors")):
            with safe_open(os.path.join(ckpt_dir, fn), framework="pt") as f:
                state.update({k: f.get_tensor(k) for k in f.keys() if k in keys})
        for name, other in _tied_names(model):
            if name not in state and other in state:
                state[name] = state[other]
        missing = sorted(keys - state.keys())
        if missing:
            raise RuntimeError(f"{ckpt_dir}: no weights for {missing[:8]}")
    set_model_state_dict(model, state, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=True))


# ---------------------------------------------------------------------- trainer


class RoltTrainer(SFTTrainer):
    """SFTTrainer with the plan-only loss and an FSDP2 model built before the trainer (accelerate 1.5 has no FSDP2):
    no DDP wrap or device move, full-weight HF checkpoints gathered to rank 0, sharded optimizer state via DCP."""

    def compute_loss(self, model, inputs, *args, **kwargs):
        if not model.training:
            return super().compute_loss(model, inputs, *args, **kwargs)
        num_items = kwargs.get("num_items_in_batch", args[1] if len(args) > 1 else None)
        loss = plan_loss(model, inputs, num_items)
        if self.args.average_tokens_across_devices and num_items is not None:
            loss = loss * self.accelerator.num_processes
        return loss

    def create_model_card(self, *args, **kwargs) -> None:
        return None

    def create_accelerator_and_postprocess(self) -> None:
        super().create_accelerator_and_postprocess()
        prepare_model = self.accelerator.prepare_model

        def prepare(model, device_placement=None, evaluation_mode=False):
            if is_fsdp2(model):  # keep only the autocast wrapper
                return prepare_model(model, device_placement=False, evaluation_mode=True)
            return prepare_model(model, device_placement=device_placement, evaluation_mode=evaluation_mode)

        self.accelerator.prepare_model = prepare

    def _move_model_to_device(self, model, device) -> None:
        if not is_fsdp2(model):
            super()._move_model_to_device(model, device)

    def save_model(self, output_dir=None, _internal_call=False):
        if not is_fsdp2(self.model):
            return super().save_model(output_dir, _internal_call)
        state = full_state_dict(self.model)
        if self.args.should_save:
            self._save(output_dir or self.args.output_dir, state_dict=state)

    def _save_optimizer_and_scheduler(self, output_dir):
        if not is_fsdp2(self.model):
            return super()._save_optimizer_and_scheduler(output_dir)
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

        opt = getattr(self.optimizer, "optimizer", self.optimizer)
        dcp.save({"optim": get_optimizer_state_dict(self.model, opt)}, checkpoint_id=os.path.join(output_dir, OPTIMIZER_DIR))
        if self.args.should_save:
            torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))

    def _load_optimizer_and_scheduler(self, checkpoint):
        if checkpoint is None or not is_fsdp2(self.model):
            return super()._load_optimizer_and_scheduler(checkpoint)
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict

        opt_dir = os.path.join(checkpoint, OPTIMIZER_DIR)
        if os.path.isdir(opt_dir):
            opt = getattr(self.optimizer, "optimizer", self.optimizer)
            state = {"optim": get_optimizer_state_dict(self.model, opt)}
            dcp.load(state, checkpoint_id=opt_dir)
            set_optimizer_state_dict(self.model, opt, state["optim"])
        else:
            logger.warning("%s has no %s; restoring the LR schedule only", checkpoint, OPTIMIZER_DIR)
        self.lr_scheduler.load_state_dict(torch.load(os.path.join(checkpoint, SCHEDULER_NAME), weights_only=True))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if not is_fsdp2(self.model):
            return super()._load_from_checkpoint(resume_from_checkpoint, model)
        load_full_state_dict(self.model, resume_from_checkpoint)

    def _save_checkpoint(self, model, trial, **kwargs):
        # NCCL buffers live outside the caching allocator; at full-GPU batch sizes the DCP save needs the cache released
        gc.collect()
        torch.cuda.empty_cache()
        return super()._save_checkpoint(model, trial, **kwargs)


class PruneOptimizerStateCallback(TrainerCallback):
    """Optimizer / scheduler state (~10 GB per checkpoint) only in the newest ``keep`` checkpoints; older ones keep their
    weights."""

    def __init__(self, keep: int = 2) -> None:
        self.keep = keep

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control
        ckpts = sorted((d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1]))
        for d in ckpts[: -self.keep]:
            for f in (OPTIMIZER_DIR, "optimizer.pt", "scheduler.pt"):
                path = os.path.join(args.output_dir, d, f)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                elif os.path.isfile(path):
                    os.remove(path)
        return control


def resolve_resume(output_dir: str, requested) -> str | None:
    """``resume_from_checkpoint: true`` resumes from the newest complete checkpoint if there is one, else starts fresh."""
    if requested in (None, False) or str(requested).lower() == "false":
        return None
    if isinstance(requested, str) and requested.lower() != "true":
        return requested
    if not os.path.isdir(output_dir):
        return None
    done = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-") and d.split("-")[-1].isdigit()
            and os.path.isfile(os.path.join(output_dir, d, "trainer_state.json"))]  # fmt: skip
    return os.path.join(output_dir, max(done, key=lambda d: int(d.split("-")[-1]))) if done else None
