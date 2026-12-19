#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Evaluates a checkpoint on the full protocol of one benchmark in real time (the simulator never pauses for the model):
# plan-ahead with forced start, DFlash speculative decoding when a draft is given, one plan server and one simulator
# per GPU.
#   bash scripts/eval.sh <libero|robotwin|gr1> [checkpoint] [dflash draft] [evaluator args...]
# Defaults: outputs/<benchmark>/final and, if present, its draft outputs/<benchmark>_dflash (both from train.sh).
# TASKS (colon-separated) restricts RoboTwin / GR-1 to a subset.
# If the vLLM server fails with `cuda_runtime.h: No such file or directory`, set VLLM_USE_FLASHINFER_SAMPLER=0 (greedy
# decoding is unaffected); with `undefined symbol: cublasGemmEx`, preload the pip cuBLAS libraries:
#   LD_PRELOAD=envs/serve/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13:<same dir>/libcublasLt.so.13
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: $0 <libero|robotwin|gr1> [checkpoint] [dflash draft] [evaluator args...]}
ENVS=$(realpath -m "${ENVS:-envs}")
TP=$(realpath -m "${THIRD_PARTY:-third_party}")
SERVE=$ENVS/serve/bin/python
SIM=$ENVS/$B/bin/python
case $B in
  libero) K=3 ;;
  robotwin) K=3 ;;
  gr1) K=7 ;;
  *) echo "unknown benchmark: $B" >&2; exit 1 ;;
esac
CKPT=$(realpath "${2:-outputs/$B/final}")
shift $(($# < 2 ? $# : 2))
DRAFT=()
if [ $# -gt 0 ] && [[ $1 != --* ]]; then
  DRAFT=(--draft "$(realpath "$1")")
  shift
elif [ -f "outputs/${B}_dflash/model.safetensors" ]; then
  DRAFT=(--draft "$(realpath "outputs/${B}_dflash")")
else
  echo "no DFlash draft given: real time without speculative decoding" >&2
fi
OUT=${OUT:-outputs/eval/$B}
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
mkdir -p "$OUT"

if [ "$B" = libero ]; then
  EVALS=()
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}") RANK=$i LOCAL_RANK=$i WORLD_SIZE=${#GPUS[@]} \
      $SIM scripts/eval_libero.py --model "$CKPT" --server_python "$SERVE" --plan_ahead $K --plan_ahead_prefix \
      --realtime "${DRAFT[@]}" --log_dir "$OUT" "$@" > "$OUT/eval_rank$i.log" 2>&1 &
    EVALS+=($!)
  done
  wait "${EVALS[@]}"
  $SIM -c "import json, sys; sys.path[:0] = ['scripts']; from eval_libero import summarize; \
s = summarize('$OUT', ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']); \
json.dump(s, open('$OUT/summary.json', 'w'), indent=2); \
print('LIBERO success rate:', s['overall']['success_rate'], 'control rate (Hz):', s['control_rate']['hz_mean_over_episodes'])"
  exit
fi

PIDS=()
SERVE_ARGS=(--realtime --encoder_graphs "${DRAFT[@]}")
if [ "$B" = robotwin ]; then SERVE_ARGS+=(--max_batch 1); else SERVE_ARGS+=(--prune_lm_head); fi
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
for g in "${GPUS[@]}"; do
  rm -f "/tmp/rolt_${B}_$$_$g.sock"*
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" "$SERVE" scripts/serve_robots.py --ckpt "$CKPT" \
    --socket "/tmp/rolt_${B}_$$_$g.sock" "${SERVE_ARGS[@]}" > "$OUT/server_$g.log" 2>&1 &
  PIDS+=($!)
done
for i in "${!GPUS[@]}"; do
  until [ -f "/tmp/rolt_${B}_$$_${GPUS[i]}.sock.ready" ]; do
    kill -0 "${PIDS[i]}" 2>/dev/null || { tail "$OUT/server_${GPUS[i]}.log"; exit 1; }
    sleep 5
  done
done

ALL=${TASKS:-$($SIM -c "import sys; sys.path[:0] = ['scripts']; from eval_$B import TASKS; print(':'.join(TASKS))")}
IFS=: read -ra ALL_TASKS <<< "$ALL"
shard() {  # <gpu index> -> the tasks of that GPU
  local i sel=()
  for ((i = $1; i < ${#ALL_TASKS[@]}; i += ${#GPUS[@]})); do sel+=("${ALL_TASKS[i]}"); done
  (IFS=:; echo "${sel[*]}")
}
run() {  # <out dir> [evaluator args...]: one evaluator per GPU, then a pass over all tasks that writes the summary
  local out=$1 i evals=()
  shift
  for i in "${!GPUS[@]}"; do
    [ -n "$(shard "$i")" ] || continue
    CUDA_VISIBLE_DEVICES=${GPUS[i]} $SIM "scripts/eval_$B.py" --socket "/tmp/rolt_${B}_$$_${GPUS[i]}.sock" \
      --out_dir "$out" --tasks "$(shard "$i")" "$@" > "$out.gpu${GPUS[i]}.log" 2>&1 &
    evals+=($!)
  done
  wait "${evals[@]}" || true
  $SIM "scripts/eval_$B.py" --socket "/tmp/rolt_${B}_$$_${GPUS[0]}.sock" --out_dir "$out" --tasks "$ALL" "$@"
}

EVAL_ARGS=(--plan_ahead "$K" --forced_start --realtime --prefetch_history)
if [ "$B" = robotwin ]; then
  export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$TP/RoboTwin}
  if [ -z "${VK_ICD_FILENAMES:-}" ]; then
    VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/nvidia_icd*.json 2>/dev/null | head -1) && export VK_ICD_FILENAMES
  fi
  run "$OUT" "${EVAL_ARGS[@]}" --concurrency 1 "$@"
else
  export STARVLA_ROOT=${STARVLA_ROOT:-$TP/starVLA}
  run "$OUT" "${EVAL_ARGS[@]}" --n_exec $((16 - K)) --num_workers 1 "$@"
  $SIM -c "import json; s = json.load(open('$OUT/summary.json')); \
print('GR-1 success rate:', s['success_rate'], 'control rate (Hz):', s['control_rate']['hz'])"
fi
