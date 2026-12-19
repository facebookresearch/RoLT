#!/usr/bin/env bash
# Evaluates a forced-start checkpoint with plan-ahead on the full protocol of one benchmark, one plan server per GPU.
#   bash scripts/eval.sh <libero|robotwin|gr1> [checkpoint] [evaluator args...]
# TASKS (colon-separated) restricts RoboTwin / GR-1 to a subset; SCENE_SEEDS sets the GR-1 scene sets (default 0 1 2).
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: $0 <libero|robotwin|gr1> [checkpoint] [evaluator args...]}
ENVS=$(realpath -m "${ENVS:-envs}")
TP=$(realpath -m "${THIRD_PARTY:-third_party}")
SERVE=$ENVS/serve/bin/python
SIM=$ENVS/$B/bin/python
case $B in
  libero) K=2 ;;
  robotwin) K=3 ;;
  gr1) K=5 ;;
  *) echo "unknown benchmark: $B" >&2; exit 1 ;;
esac
CKPT=$(realpath "${2:-outputs/${B}_k${K}_forced_start/final}")
shift $(($# < 2 ? $# : 2))
OUT=${OUT:-outputs/eval/${B}_k$K}
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
mkdir -p "$OUT"

if [ "$B" = libero ]; then
  EVALS=()
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}") RANK=$i LOCAL_RANK=$i WORLD_SIZE=${#GPUS[@]} \
      $SIM scripts/eval_libero.py --model "$CKPT" --server_python "$SERVE" --plan_ahead $K --plan_ahead_prefix \
      --log_dir "$OUT" "$@" > "$OUT/eval_rank$i.log" 2>&1 &
    EVALS+=($!)
  done
  wait "${EVALS[@]}"
  $SIM -c "import json, sys; sys.path[:0] = ['scripts']; from eval_libero import summarize; \
s = summarize('$OUT', ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']); \
json.dump(s, open('$OUT/summary.json', 'w'), indent=2); print('LIBERO success rate:', s['overall']['success_rate'])"
  exit
fi

PIDS=()
SERVE_ARGS=()
if [ "$B" = gr1 ]; then SERVE_ARGS=(--max_batch 32); fi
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
      --out_dir "$out" --tasks "$(shard "$i")" --plan_ahead $K --forced_start "$@" > "$out.gpu${GPUS[i]}.log" 2>&1 &
    evals+=($!)
  done
  wait "${evals[@]}" || true
  $SIM "scripts/eval_$B.py" --socket "/tmp/rolt_${B}_$$_${GPUS[0]}.sock" --out_dir "$out" --tasks "$ALL" \
    --plan_ahead $K --forced_start "$@"
}

if [ "$B" = robotwin ]; then
  export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$TP/RoboTwin}
  if [ -z "${VK_ICD_FILENAMES:-}" ]; then
    VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/nvidia_icd*.json 2>/dev/null | head -1) && export VK_ICD_FILENAMES
  fi
  run "$OUT" --concurrency 3 "$@"
else
  export STARVLA_ROOT=${STARVLA_ROOT:-$TP/starVLA}
  WORKERS=$(( $(nproc) / ${#GPUS[@]} < 15 ? $(nproc) / ${#GPUS[@]} : 15 ))
  for s in ${SCENE_SEEDS:-0 1 2}; do
    run "$OUT/scene$s" --scene_seed "$s" --num_workers "$WORKERS" "$@"
  done
  $SIM -c "import json, sys; r = [json.load(open(f'$OUT/scene{s}/summary.json'))['success_rate'] \
for s in sys.argv[1:]]; print('GR-1 success rate per scene set:', r, 'mean:', sum(r) / len(r))" ${SCENE_SEEDS:-0 1 2}
fi
