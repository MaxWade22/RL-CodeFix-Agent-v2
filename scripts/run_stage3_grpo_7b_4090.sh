#!/usr/bin/env bash
# End-to-end 7B Stage 3 Multi-turn Observation-Masked GRPO (QLoRA -> Lossless CPU BF16 Merge) on a single 24GB RTX 4090 (24GB):
#   0. Politely wait until GPU has >= 20.5 GB free VRAM (never interfere with other lab jobs)
#   1. Run 6-iteration phased multi-turn GRPO on 9-repo full-suite-clean pool (432 on-policy rollouts)
#   2. Evaluate final merged policy on VAL (cachetools, 40), UNSEEN TEST (colorama, 40), and Alignment Tax (20)

set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${RL_WORKSPACE:-${REPO_DIR}/workspace}"
GRPO_DIR="${WS}/runs/grpo_qwen25_coder_7b_qlora"
GRPO_MERGED="${GRPO_DIR}/final_merged"
EVAL_PY="${EVAL_PY:-python3}"
TRAIN_PY="${TRAIN_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
EVAL_PORT="${GRPO7B_EVAL_PORT:-18972}"
EXIT_FILE="${WS}/runs/grpo_7b_pipeline.exit"

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[CLEANUP] Stopping eval vLLM pid=${VLLM_PID}"
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${VLLM_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
  fi
}
trap cleanup EXIT

wait_for_free_vram() {
  local need_mb="${1:-20500}"
  while true; do
    local free_mb
    free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    if [ -n "${free_mb}" ] && [ "${free_mb}" -ge "${need_mb}" ]; then
      echo "[VRAM READY] Free VRAM=${free_mb} MiB >= ${need_mb} MiB"
      return 0
    fi
    echo "[VRAM WAIT] $(date '+%H:%M:%S') Free VRAM=${free_mb:-?} MiB < ${need_mb} MiB; sleeping 30s..."
    sleep 30
  done
}

compute_safe_vllm_util_7b() {
  python3 - <<'PY'
import subprocess, sys
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
free_mb, total_mb = [float(x.strip()) for x in out.split(",")]
if free_mb < 19000:
    print(f"INSUFFICIENT:{int(free_mb)}", flush=True)
    sys.exit(2)
target = min(0.88, max(0.75, (free_mb - 1800.0) / total_mb))
print(f"{target:.2f}")
PY
}

start_vllm_7b() {
  local model_dir="$1"
  local served_name="$2"
  local log_file="$3"
  local util
  util="$(compute_safe_vllm_util_7b)" || {
    echo "[ABORT] Free VRAM too low for 7B BF16 vLLM (${util})"
    return 2
  }
  echo "[vLLM 7B Eval] Starting ${served_name} (${model_dir}) port=${EVAL_PORT} gpu_mem_util=${util}..."
  "${VLLM_BIN}" serve "${model_dir}" \
    --served-model-name "${served_name}" \
    --host 127.0.0.1 \
    --port "${EVAL_PORT}" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --max-num-seqs 4 \
    --gpu-memory-utilization "${util}" \
    --enable-prefix-caching \
    --enforce-eager \
    > "${log_file}" 2>&1 &
  VLLM_PID=$!

  for i in $(seq 1 120); do
    if curl -sS "http://127.0.0.1:${EVAL_PORT}/v1/models" 2>/dev/null | grep -q "${served_name}"; then
      echo "[vLLM 7B Eval] Ready after $((i*2))s"
      return 0
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[ERROR] vLLM 7B Eval exited unexpectedly!"
      tail -n 35 "${log_file}"
      return 1
    fi
    sleep 2
  done
  return 1
}

eval_7b() {
  local model_dir="$1"
  local tag="$2"
  local val_dir="${WS}/runs/eval_7b_${tag}_val"
  local test_dir="${WS}/runs/eval_7b_${tag}_test"
  local tax_dir="${WS}/runs/align_tax_7b_${tag}"
  mkdir -p "${val_dir}" "${test_dir}" "${tax_dir}"

  start_vllm_7b "${model_dir}" "qwen25-coder-7b-${tag}" "${WS}/runs/grpo_7b_${tag}_vllm.log" || return $?
  "${EVAL_PY}" -m eval.evaluate_bench \
    --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${EVAL_PORT}/v1" \
    --model "qwen25-coder-7b-${tag}" \
    --temperature 0.0 \
    --max-turns 10 \
    --reward-mode shaped \
    --workers 3 \
    --output-dir "${val_dir}"
  local rc1=$?
  "${EVAL_PY}" -m eval.evaluate_bench \
    --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${EVAL_PORT}/v1" \
    --model "qwen25-coder-7b-${tag}" \
    --temperature 0.0 \
    --max-turns 10 \
    --reward-mode shaped \
    --workers 3 \
    --output-dir "${test_dir}"
  local rc2=$?
  "${EVAL_PY}" -m eval.eval_alignment_tax \
    --base-url "http://127.0.0.1:${EVAL_PORT}/v1" \
    --model "qwen25-coder-7b-${tag}" \
    --workers 3 \
    --output-dir "${tax_dir}" || true
  cleanup
  sleep 3
  return $((rc1 | rc2))
}

cd "${REPO_DIR}"
export HF_HOME="${WS}/cache/hf"
export PIP_CACHE_DIR="${WS}/cache/pip"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

echo "========== [7B Stage 3 GRPO Step 0/2] Checking GPU Free VRAM =========="
wait_for_free_vram 20500

if [ ! -f "${GRPO_MERGED}/config.json" ]; then
  echo "========== [7B Stage 3 GRPO Step 1/2] 6-Iter Phased QLoRA Multi-turn GRPO =========="
  mkdir -p "${GRPO_DIR}"
  "${TRAIN_PY}" -m training.grpo.train_grpo \
    --config configs/grpo_7b_qlora.yaml
  RC_GRPO=$?
  if [ "${RC_GRPO}" -ne 0 ]; then
    echo "${RC_GRPO}" > "${EXIT_FILE}"
    exit "${RC_GRPO}"
  fi
else
  echo "========== [7B Stage 3 GRPO Step 1/2] Final merged policy already exists, skipping training =========="
fi

echo "========== [7B Stage 3 GRPO Step 2/2] Eval on VAL (cachetools 40), UNSEEN TEST (colorama 40), Alignment Tax (20) =========="
wait_for_free_vram 19500
eval_7b "${GRPO_MERGED}" "grpo"
RC_EVAL=$?
echo "${RC_EVAL}" > "${EXIT_FILE}"
echo "========== [7B Stage 3 GRPO Pipeline Complete | rc=${RC_EVAL}] =========="
exit "${RC_EVAL}"
