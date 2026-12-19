#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (CC BY-NC 4.0); see NOTICE.
"""Train RoLT on LIBERO.

    torchrun --nproc-per-node 8 scripts/train_libero.py --config configs/libero/k0.yaml

Keep the global batch (per_device_train_batch_size x GPUs x gradient_accumulation_steps = 384) when changing the GPU
count. Any config key can be overridden on the command line, e.g. ``--root /data/libero --output_dir outputs/k0``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rolt.libero.collator import Collator  # noqa: E402
from rolt.libero.dataset import LiberoDataset  # noqa: E402
from rolt.libero.model import load_model, load_processor  # noqa: E402
from rolt.libero.trainer import LiberoArguments, resolve_resume, RoltTrainer  # noqa: E402
from trl import SFTConfig, TrlParser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def write_stats(output_dir: str, stats: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


def main() -> None:
    args, training_args = TrlParser(dataclass_types=[LiberoArguments, SFTConfig]).parse_args_and_config()
    training_args.dataloader_drop_last = True
    training_args.dataloader_persistent_workers = training_args.dataloader_num_workers > 0
    training_args.dataloader_pin_memory = training_args.dataloader_num_workers == 0
    # Truncation would cut vision tokens; the collator builds the batch itself.
    training_args.max_length = None
    training_args.remove_unused_columns = False
    training_args.dataset_kwargs = {"skip_prepare_dataset": True}

    model = load_model(args.model_id)
    processor = load_processor(args.model_id)
    dataset = LiberoDataset(
        args.root,
        history=args.history,
        history_stride=args.history_stride,
        brightness=args.brightness,
        contrast=args.contrast,
        saturation=args.saturation,
        hue=args.hue,
        tau=args.tau,
        rot_per_mm=args.rot_per_mm,
        control_hz=args.control_hz,
        plan_horizon=args.plan_horizon,
        forced_start_max=args.forced_start_max,
        forced_start_prob=args.forced_start_prob,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        write_stats(training_args.output_dir, args.stats())

    trainer = RoltTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=Collator(processor),
        processing_class=processor,
    )
    trainer.train(resume_from_checkpoint=resolve_resume(training_args))

    final_dir = os.path.join(training_args.output_dir, "final")
    trainer.save_model(final_dir)
    if trainer.is_world_process_zero():
        processor.save_pretrained(final_dir)
        write_stats(final_dir, args.stats())


if __name__ == "__main__":
    main()
