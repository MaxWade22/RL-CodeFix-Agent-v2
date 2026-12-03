#!/usr/bin/env bash
# End-to-end 7B Stage 1 QLoRA SFT v2.1 (14 repos + Turn-level Teacher-Artifact Hygiene Masking) on a single 24GB RTX 4090 (24GB):
#   1. Train Qwen2.5-Coder-7B-Instruct with 4-bit QLoRA + masked lm_head + untied sparse <tool_call> patch
#      + turn-level hygiene masking (max_search_code_pipes=0, mask_unverified_finish=true) -> lossless CPU BF16 merge
#   2. Evaluate on identical held-out VAL (cachetools, 40), UNSEEN TEST (colorama, 40), and Alignment Tax (20)

set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${RL_WORKSPACE:-${REPO_DIR}/workspace}"
SFT_DIR="${WS}/runs/sft_qwen25_coder_7b_qlora_v2_1_hygiene"
SFT_MERGED="${SFT_DIR}/final_merged"
SFT_DATA="${WS}/datasets/sft_v2/sft_train.jsonl"
EVAL_PY="${EVAL_PY:-python3}"
TRAIN_PY="${TRAIN_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT="${SFT7B_V21_VLLM_PORT:-18969}"
EXIT_FILE="${WS}/runs/sft_7b_v2_1_pipeline.exit"

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[CLEANUP] Stopping vLLM pid=${VLLM_PID}"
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
  echo "[vLLM 7B] Starting ${served_name} (${model_dir}) port=${PORT} gpu_mem_util=${util}..."
  "${VLLM_BIN}" serve "${model_dir}" \
    --served-model-name "${served_name}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --max-num-seqs 4 \
    --gpu-memory-utilization "${util}" \
    --enable-prefix-caching \
    --enforce-eager \
    > "${log_file}" 2>&1 &
  VLLM_PID=$!

  for i in $(seq 1 120); do
    if curl -sS "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "${served_name}"; then
      echo "[vLLM 7B] Ready after $((i*2))s"
      return 0
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[ERROR] vLLM 7B exited unexpectedly!"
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

  start_vllm_7b "${model_dir}" "qwen25-coder-7b-${tag}" "${WS}/runs/sft_7b_${tag}_vllm.log" || return $?
  "${EVAL_PY}" -m eval.evaluate_bench \
    --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${PORT}/v1" \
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
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "qwen25-coder-7b-${tag}" \
    --temperature 0.0 \
    --max-turns 10 \
    --reward-mode shaped \
    --workers 3 \
    --output-dir "${test_dir}"
  local rc2=$?
  "${EVAL_PY}" -m eval.eval_alignment_tax \
    --base-url "http://127.0.0.1:${PORT}/v1" \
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

if [ ! -f "${SFT_MERGED}/config.json" ]; then
  echo "========== [7B SFT v2.1 Step 1/2] 4-bit QLoRA SFT (14 repos + Hygiene Mask) + Lossless CPU BF16 Merge =========="
  rm -rf "${SFT_DIR}"
  mkdir -p "${SFT_DIR}"
  "${TRAIN_PY}" -m training.sft.train_sft \
    --config configs/sft_7b_qlora_v2_1_hygiene.yaml \
    --train-file "${SFT_DATA}" \
    --output-dir "${SFT_DIR}"
  RC_SFT=$?
  if [ "${RC_SFT}" -ne 0 ]; then
    echo "${RC_SFT}" > "${EXIT_FILE}"
    exit "${RC_SFT}"
  fi
else
  echo "========== [7B SFT v2.1 Step 1/2] Merged checkpoint already exists, skipping training =========="
fi

echo "========== [7B SFT v2.1 Step 2/2] Eval on VAL (cachetools 40), UNSEEN TEST (colorama 40), Alignment Tax (20) =========="
eval_7b "${SFT_MERGED}" "sft_v2_1_hygiene"
RC_EVAL=$?
echo "${RC_EVAL}" > "${EXIT_FILE}"
echo "========== [7B SFT v2.1 Hygiene Pipeline Complete | rc=${RC_EVAL}] =========="
exit "${RC_EVAL}"
