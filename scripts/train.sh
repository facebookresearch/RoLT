#!/usr/bin/env bash
# Downloads and packs the data, trains the K=0 model, then its forced-start fine-tune, on all visible GPUs.
# The global batch of the paper's runs is kept by setting the gradient accumulation from the GPU count.
#   bash scripts/train.sh <libero|robotwin|gr1> [overrides for both stages, e.g. --max_steps 10]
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
  libero) SCRIPT=train_libero.py FT=k2_forced_start BATCH=384 CAP=12 ;;
  robotwin) SCRIPT=train_robots.py FT=k3_forced_start BATCH=64 CAP=8 ;;
  gr1) SCRIPT=train_robots.py FT=k5_forced_start BATCH=256 CAP=16 ;;
  *) echo "unknown benchmark: $B" >&2; exit 1 ;;
esac

download() {  # <repo> <dir> [hf download args...]
  [ -f "$2/.complete" ] && return
  $HF download "$1" --repo-type dataset --local-dir "$2" "${@:3}"
  touch "$2/.complete"
}
case $B in
  libero) download physical-intelligence/libero data/libero ;;
  robotwin)
    download StarVLA/RoboTwin-Randomized data/robotwin --include "Clean/*" "Randomized/*"
    [ -f data/robotwin_pack/meta.json ] ||
      $PY scripts/prepare_robotwin.py --src data/robotwin --out data/robotwin_pack ;;
  gr1)
    download nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim data/gr1 --include "gr1_unified.*"
    [ -f data/gr1_pack/meta.json ] || $PY scripts/prepare_gr1.py --src data/gr1 --out data/gr1_pack ;;
esac

train() {  # <config> <output dir> [args...]
  local cfg=configs/$B/$1.yaml out=$2 world=$((NGPU * NNODES)) per
  shift 2
  if [ -f "$out/final/dataset_stats.json" ]; then echo "$out/final exists"; return; fi
  if [ $((BATCH % world)) -ne 0 ]; then echo "global batch $BATCH is not divisible by $world GPUs" >&2; exit 1; fi
  per=$(awk '/^per_device_train_batch_size:/ {print $2}' "$cfg")
  if [ "$GPU_GB" -lt 100 ] && [ "$per" -gt "$CAP" ]; then per=$CAP; fi
  while [ $((BATCH % (per * world))) -ne 0 ]; do per=$((per - 1)); done
  $PY -m torch.distributed.run --nnodes "$NNODES" --nproc-per-node "$NGPU" --node-rank "${NODE_RANK:-0}" \
    --master-addr "${MASTER_ADDR:-127.0.0.1}" --master-port "${MASTER_PORT:-29500}" \
    "scripts/$SCRIPT" --config "$cfg" --output_dir "$out" \
    --per_device_train_batch_size "$per" --gradient_accumulation_steps $((BATCH / (per * world))) "$@"
}
train k0 "outputs/${B}_k0" "$@"
train "$FT" "outputs/${B}_$FT" --model_id "outputs/${B}_k0/final" "$@"
