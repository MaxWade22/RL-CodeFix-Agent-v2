#!/usr/bin/env bash
# End-to-end Stage 2 pipeline on a single 24GB RTX 4090:
#   1. vLLM serve Stage 1 SFT -> Alignment Tax (Stage 1) + Pass@8 rollout (160 train tasks, resumable)
#   2. Build 4-category Badcase DPO pairs (on-policy SFT Chosen + Teacher fallback)
#   3. Train Stage 2 Multi-turn Observation-Masked DPO (+ RPO-alpha) -> export final_merged
#   4. vLLM serve Stage 2 DPO -> Eval val (cachetools 40) + unseen test (colorama 40) + Alignment Tax (Stage 2)
# Automatically computes a polite vLLM gpu-memory-utilization from current free VRAM and always
# cleans up vLLM via trap EXIT so zero GPU memory leaks.

set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${RL_WORKSPACE:-${REPO_DIR}/workspace}"
SFT_MERGED="${WS}/runs/sft_qwen25_coder_3b_lora/final_merged"
STAGE2_DATA_DIR="${WS}/datasets/stage2_rollout"
DPO_DATA_DIR="${WS}/datasets/dpo_v1"
DPO_RUN_DIR="${WS}/runs/dpo_qwen25_coder_3b_lora"
DPO_MERGED="${DPO_RUN_DIR}/final_merged"
EVAL_PY="${EVAL_PY:-python3}"
TRAIN_PY="${TRAIN_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT="${STAGE2_VLLM_PORT:-18962}"
EXIT_FILE="${WS}/runs/stage2_pipeline.exit"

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

compute_safe_vllm_util() {
  python3 - <<'PY'
import subprocess, sys
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
free_mb, total_mb = [float(x.strip()) for x in out.split(",")]
if free_mb < 14000:
    print(f"INSUFFICIENT:{int(free_mb)}", flush=True)
    sys.exit(2)
# Leave >= 2.8 GB safety cushion for OS / any tiny co-resident process
target = min(0.82, max(0.45, (free_mb - 2800.0) / total_mb))
print(f"{target:.2f}")
PY
}

start_vllm() {
  local model_dir="$1"
  local served_name="$2"
  local log_file="$3"
  local util
  util="$(compute_safe_vllm_util)" || {
    echo "[ABORT] Free VRAM too low (${util}); refusing to collide with other GPU jobs."
    return 2
  }
  echo "[vLLM] Starting ${served_name} (${model_dir}) port=${PORT} gpu_mem_util=${util}..."
  "${VLLM_BIN}" serve "${model_dir}" \
    --served-model-name "${served_name}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization "${util}" \
    --enable-prefix-caching \
    --enforce-eager \
    > "${log_file}" 2>&1 &
  VLLM_PID=$!

  for i in $(seq 1 90); do
    if curl -sS "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "${served_name}"; then
      echo "[vLLM] Ready after $((i*2))s"
      return 0
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[ERROR] vLLM exited unexpectedly! Tail:"
      tail -n 30 "${log_file}"
      return 1
    fi
    sleep 2
  done
  echo "[ERROR] vLLM readiness timeout!"
  tail -n 30 "${log_file}"
  return 1
}

cd "${REPO_DIR}"
export HF_HOME="${WS}/cache/hf"
export PIP_CACHE_DIR="${WS}/cache/pip"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

mkdir -p "${STAGE2_DATA_DIR}" "${DPO_DATA_DIR}" "${DPO_RUN_DIR}" \
  "${WS}/runs/align_tax_sft_3b" "${WS}/runs/dpo_eval_3b_val" \
  "${WS}/runs/dpo_eval_3b_test" "${WS}/runs/align_tax_dpo_3b"

echo "========== [Step 2.1] Stage 1 SFT Alignment Tax + Pass@8 Rollout (160 train tasks) =========="
start_vllm "${SFT_MERGED}" "qwen25-coder-3b-sft-v2" "${WS}/runs/stage2_sft_vllm.log" || {
  rc=$?
  echo "${rc}" > "${EXIT_FILE}"
  exit "${rc}"
}

"${EVAL_PY}" -m eval.eval_alignment_tax \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-sft-v2" \
  --workers 4 \
  --output-dir "${WS}/runs/align_tax_sft_3b" || true

"${EVAL_PY}" -m data_pipeline.difficulty_filter \
  --mode rollout \
  --tasks "${WS}/datasets/mini_repo_v2/train_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-sft-v2" \
  --k-samples 8 \
  --temperature 0.8 \
  --max-turns 10 \
  --workers 6 \
  --output-dir "${STAGE2_DATA_DIR}"
RC_ROLLOUT=$?
cleanup
sleep 3
if [ "${RC_ROLLOUT}" -ne 0 ]; then
  echo "[ERROR] Pass@8 rollout failed with rc=${RC_ROLLOUT}"
  echo "${RC_ROLLOUT}" > "${EXIT_FILE}"
  exit "${RC_ROLLOUT}"
fi

echo "========== [Step 2.2] Build Stage 2 Badcase DPO Pairs =========="
"${EVAL_PY}" -m data_pipeline.build_dpo_data \
  --sft-rollouts "${STAGE2_DATA_DIR}/sft_rollout_k8.jsonl" \
  --fallback-chosen "${WS}/datasets/sft_v1/sft_train.jsonl" \
  --min-reward-margin 0.2 \
  --max-pairs-per-task 3 \
  --output-dir "${DPO_DATA_DIR}"
RC_DPO_DATA=$?
if [ "${RC_DPO_DATA}" -ne 0 ]; then
  echo "${RC_DPO_DATA}" > "${EXIT_FILE}"
  exit "${RC_DPO_DATA}"
fi

echo "========== [Step 2.3] Train Stage 2 Multi-turn Observation-Masked DPO (+ RPO-alpha) =========="
# Verify >= 15GB free before training
compute_safe_vllm_util >/dev/null || {
  rc=$?
  echo "[ABORT] Insufficient free VRAM before DPO training; rollout & dpo_train.jsonl are safely saved!"
  echo "${rc}" > "${EXIT_FILE}"
  exit "${rc}"
}
"${TRAIN_PY}" -m training.dpo.train_dpo \
  --config configs/dpo_3b_lora.yaml \
  --model-path "${SFT_MERGED}" \
  --train-file "${DPO_DATA_DIR}/dpo_train.jsonl" \
  --output-dir "${DPO_RUN_DIR}"
RC_DPO_TRAIN=$?
if [ "${RC_DPO_TRAIN}" -ne 0 ]; then
  echo "${RC_DPO_TRAIN}" > "${EXIT_FILE}"
  exit "${RC_DPO_TRAIN}"
fi

echo "========== [Step 2.4] Evaluate Stage 2 DPO on VAL, UNSEEN TEST, and Alignment Tax =========="
start_vllm "${DPO_MERGED}" "qwen25-coder-3b-dpo-v1" "${WS}/runs/stage2_dpo_vllm.log" || {
  rc=$?
  echo "${rc}" > "${EXIT_FILE}"
  exit "${rc}"
}

"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-dpo-v1" \
  --temperature 0.0 \
  --max-turns 10 \
  --reward-mode shaped \
  --workers 4 \
  --output-dir "${WS}/runs/dpo_eval_3b_val"
RC_V=$?

"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-dpo-v1" \
  --temperature 0.0 \
  --max-turns 10 \
  --reward-mode shaped \
  --workers 4 \
  --output-dir "${WS}/runs/dpo_eval_3b_test"
RC_T=$?

"${EVAL_PY}" -m eval.eval_alignment_tax \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-dpo-v1" \
  --workers 4 \
  --output-dir "${WS}/runs/align_tax_dpo_3b" || true

cleanup
RC=$((RC_V | RC_T))
echo "${RC}" > "${EXIT_FILE}"
echo "========== [Stage 2 Pipeline Complete | rc=${RC}] =========="
exit "${RC}"
