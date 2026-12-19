#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (CC BY-NC 4.0); see NOTICE.
"""Train RoLT on RoboTwin 2.0 or RoboCasa GR-1.

    torchrun --nnodes 2 --nproc-per-node 4 scripts/train_robots.py --config configs/robotwin/k0.yaml
    torchrun --nproc-per-node 4 scripts/train_robots.py --config configs/gr1/k0.yaml

Keep the global batch (per_device_train_batch_size x GPUs x gradient_accumulation_steps = 64 for RoboTwin, 256 for
GR-1) when changing the GPU count. Any config key can be overridden on the command line, e.g.
``--pack_dir data/robotwin_pack --video_root data/robotwin --output_dir outputs/robotwin_k0``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rolt.robots.collator import Collator  # noqa: E402
from rolt.robots.dataset import PassCallback, RoltDataset  # noqa: E402
from rolt.robots.embodiments import EMBODIMENTS, stats  # noqa: E402
from rolt.robots.model import enable_packing, load_model, load_processor  # noqa: E402
from rolt.robots.muon import Muon, split_params  # noqa: E402
from rolt.robots.trainer import apply_hsdp, PruneOptimizerStateCallback, resolve_resume, RobotsArguments, RoltTrainer  # noqa: E402
from trl import SFTConfig, TrlParser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger: logging.Logger = logging.getLogger("train_robots")


def write_stats(output_dir: str, emb) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats(emb), f, indent=2)


def main() -> None:
    args, training_args = TrlParser(dataclass_types=[RobotsArguments, SFTConfig]).parse_args_and_config()
    training_args.dataloader_drop_last = True
    training_args.dataloader_persistent_workers = training_args.dataloader_num_workers > 0
    training_args.dataloader_pin_memory = training_args.dataloader_num_workers == 0
    # Truncation would cut vision tokens; the collator builds the batch itself.
    training_args.max_length = None
    training_args.remove_unused_columns = False
    training_args.dataset_kwargs = {"skip_prepare_dataset": True}

    emb = EMBODIMENTS[args.embodiment]
    model = load_model(args.model_id)
    processor = load_processor(args.model_id, emb.img_size)
    dataset = RoltDataset(
        emb,
        args.pack_dir,
        args.video_root,
        sampling=args.sampling,
        sampler=args.sampler,
        forced_start_max=args.forced_start_max,
        forced_start_prob=args.forced_start_prob,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        write_stats(training_args.output_dir, emb)

    collator = Collator(processor, int(model.config.vision_config.spatial_merge_size))
    enable_packing(model)
    callbacks = [PassCallback()]
    if not training_args.save_only_model:
        callbacks.append(PruneOptimizerStateCallback(keep=2))

    apply_hsdp(model, training_args.device, shard_size=args.fsdp_shard_size)
    muon_params, adamw_params = split_params(model)
    logger.info("Muon on %d matrices (%.2fB params), AdamW on %d tensors (%.2fB params)", len(muon_params),
                sum(p.numel() for p in muon_params) / 1e9, len(adamw_params),
                sum(p.numel() for p in adamw_params) / 1e9)  # fmt: skip
    optimizer = Muon(
        muon_params,
        adamw_params,
        lr=training_args.learning_rate,
        weight_decay=training_args.weight_decay,
        betas=(training_args.adam_beta1, training_args.adam_beta2),
        eps=training_args.adam_epsilon,
    )

    trainer = RoltTrainer(
        model=model,
        args=training_args,
        optimizers=(optimizer, None),
        train_dataset=dataset,
        data_collator=collator,
        processing_class=processor,
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=resolve_resume(training_args.output_dir, training_args.resume_from_checkpoint))

    final_dir = os.path.join(training_args.output_dir, "final")
    trainer.save_model(final_dir)
    if trainer.is_world_process_zero():
        processor.save_pretrained(final_dir)
        write_stats(final_dir, emb)


if __name__ == "__main__":
    main()
