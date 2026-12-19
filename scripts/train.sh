#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Downloads and packs the data, trains one benchmark's model (forced start from step 0), then its DFlash draft, on all
# visible GPUs. The global batches of the paper's runs are kept whatever the GPU count.
#   bash scripts/train.sh <libero|robotwin|gr1> [model config overrides, e.g. --max_steps 10]
# Multi-node: set NNODES, NODE_RANK, MASTER_ADDR (and MASTER_PORT) on every node.
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: $0 <libero|robotwin|gr1> [overrides]}
shift
ENVS=${ENVS:-envs}
PY=$ENVS/train/bin/python
HF=$ENVS/train/bin/hf
NNODES=${NNODES:-1}
NGPU=$($PY -c "import torch; print(torch.cuda.device_count())")
GPU_GB=$($PY -c "import torch; print(torch.cuda.get_device_properties(0).total_memory >> 30)")

case $B in
  libero) SCRIPT=train_libero.py BATCH=384 CAP=12 DRAFT_STEPS=6000 DRAFT_BATCH=64 ;;
  robotwin) SCRIPT=train_robots.py BATCH=64 CAP=8 DRAFT_STEPS=4000 DRAFT_BATCH=32 ;;
  gr1) SCRIPT=train_robots.py BATCH=256 CAP=16 DRAFT_STEPS=4000 DRAFT_BATCH=32 ;;
  *) echo "unknown benchmark: $B" >&2; exit 1 ;;
esac

download() {  # <model|dataset> <repo> <dir> [hf download args...]
  [ -f "$3/.complete" ] && return
  $HF download "$2" --repo-type "$1" --local-dir "$3" "${@:4}"
  touch "$3/.complete"
}
case $B in
  libero) download dataset physical-intelligence/libero data/libero ;;
  robotwin)
    download dataset StarVLA/RoboTwin-Randomized data/robotwin --include "Clean/*" "Randomized/*"
    [ -f data/robotwin_pack/meta.json ] ||
      $PY scripts/prepare_robotwin.py --src data/robotwin --out data/robotwin_pack ;;
  gr1)
    download dataset nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim data/gr1 --include "gr1_unified.*"
    [ -f data/gr1_pack/meta.json ] || $PY scripts/prepare_gr1.py --src data/gr1 --out data/gr1_pack ;;
esac

CFG=configs/$B.yaml OUT=outputs/$B WORLD=$((NGPU * NNODES))
for b in "$BATCH" "$DRAFT_BATCH"; do
  if [ $((b % WORLD)) -ne 0 ]; then echo "global batch $b is not divisible by $WORLD GPUs" >&2; exit 1; fi
done
run() {
  $PY -m torch.distributed.run --nnodes "$NNODES" --nproc-per-node "$NGPU" --node-rank "${NODE_RANK:-0}" \
    --master-addr "${MASTER_ADDR:-127.0.0.1}" --master-port "${MASTER_PORT:-29500}" "$@"
}

if [ -f "$OUT/final/dataset_stats.json" ]; then
  echo "$OUT/final exists"
else
  PER=$(awk '/^per_device_train_batch_size:/ {print $2}' "$CFG")
  if [ "$GPU_GB" -lt 100 ] && [ "$PER" -gt "$CAP" ]; then PER=$CAP; fi
  while [ $((BATCH % (PER * WORLD))) -ne 0 ]; do PER=$((PER - 1)); done
  run "scripts/$SCRIPT" --config "$CFG" --output_dir "$OUT" \
    --per_device_train_batch_size "$PER" --gradient_accumulation_steps $((BATCH / (PER * WORLD))) "$@"
fi

if [ -f "${OUT}_dflash/.complete" ]; then echo "${OUT}_dflash exists"; exit; fi
download model z-lab/Qwen3.5-4B-DFlash checkpoints/Qwen3.5-4B-DFlash
run scripts/train_dflash.py --config "$CFG" --ckpt "$OUT/final" --out "${OUT}_dflash" \
  --init_draft checkpoints/Qwen3.5-4B-DFlash --steps "$DRAFT_STEPS" --batch $((DRAFT_BATCH / WORLD)) --lr 3e-4
touch "${OUT}_dflash/.complete"
