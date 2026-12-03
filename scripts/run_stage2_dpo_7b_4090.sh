#!/usr/bin/env bash
# End-to-end 7B Stage 2 Badcase DPO pipeline on a single 24GB RTX 4090 (24GB):
#   1. vLLM serve 7B Stage 1 SFT (BF16) -> Pass@4 rollout on 160 train tasks (resumable, 640 rollouts)
#   2. Build 7B Badcase DPO pairs (on-policy 7B Chosen + Teacher fallback)
#   3. Train 7B Multi-turn Observation-Masked QLoRA DPO (two-phase exact backward + PagedAdamW8bit)
#      -> Lossless CPU BF16 merge into final_merged
#   4. vLLM serve 7B Stage 2 DPO (BF16) -> Eval VAL (cachetools 40), UNSEEN TEST (colorama 40), Alignment Tax (20)

set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${RL_WORKSPACE:-${REPO_DIR}/workspace}"
SFT_7B_MERGED="${WS}/runs/sft_qwen25_coder_7b_qlora/final_merged"
ROLLOUT_DIR="${WS}/datasets/stage2_7b_rollout"
DPO_DATA_DIR="${WS}/datasets/dpo_7b_v1"
DPO_RUN_DIR="${WS}/runs/dpo_qwen25_coder_7b_qlora"
DPO_MERGED="${DPO_RUN_DIR}/final_merged"
EVAL_PY="${EVAL_PY:-python3}"
TRAIN_PY="${TRAIN_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT="${STAGE2_7B_PORT:-18965}"
EXIT_FILE="${WS}/runs/stage2_7b_pipeline.exit"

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
target = min(0.86, max(0.75, (free_mb - 2000.0) / total_mb))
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
    --max-model-len 12288 \
    --max-num-seqs 8 \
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

cd "${REPO_DIR}"
export HF_HOME="${WS}/cache/hf"
export PIP_CACHE_DIR="${WS}/cache/pip"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

mkdir -p "${ROLLOUT_DIR}" "${DPO_DATA_DIR}" "${DPO_RUN_DIR}" \
  "${WS}/runs/eval_7b_dpo_val" "${WS}/runs/eval_7b_dpo_test" "${WS}/runs/align_tax_7b_dpo"

echo "========== [7B Stage 2.1] Pass@4 Rollout on 160 Train Tasks (resumable, workers=4) =========="
start_vllm_7b "${SFT_7B_MERGED}" "qwen25-coder-7b-sft" "${WS}/runs/stage2_7b_sft_vllm.log" || {
  rc=$?
  echo "${rc}" > "${EXIT_FILE}"
  exit "${rc}"
}
"${EVAL_PY}" -m data_pipeline.difficulty_filter \
  --mode rollout \
  --tasks "${WS}/datasets/mini_repo_v2/train_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-7b-sft" \
  --k-samples 4 \
  --temperature 0.8 \
  --max-turns 10 \
  --workers 4 \
  --output-dir "${ROLLOUT_DIR}"
RC_ROLL=$?
cleanup
sleep 3
if [ "${RC_ROLL}" -ne 0 ]; then
  echo "${RC_ROLL}" > "${EXIT_FILE}"
  exit "${RC_ROLL}"
fi

echo "========== [7B Stage 2.2] Build 7B Badcase DPO Preference Pairs =========="
"${EVAL_PY}" -m data_pipeline.build_dpo_data \
  --sft-rollouts "${ROLLOUT_DIR}/sft_rollout_k4.jsonl" \
  --fallback-chosen "${WS}/datasets/sft_v1/sft_train.jsonl" \
  --min-reward-margin 0.2 \
  --max-pairs-per-task 3 \
  --output-dir "${DPO_DATA_DIR}"
RC_DATA=$?
if [ "${RC_DATA}" -ne 0 ]; then
  echo "${RC_DATA}" > "${EXIT_FILE}"
  exit "${RC_DATA}"
fi

echo "========== [7B Stage 2.3] Train 7B Multi-turn QLoRA DPO (two-phase) + Lossless CPU BF16 Merge =========="
"${TRAIN_PY}" -m training.dpo.train_dpo \
  --config configs/dpo_7b_qlora.yaml \
  --model-path "${SFT_7B_MERGED}" \
  --train-file "${DPO_DATA_DIR}/dpo_train.jsonl" \
  --output-dir "${DPO_RUN_DIR}"
RC_TRAIN=$?
if [ "${RC_TRAIN}" -ne 0 ]; then
  echo "${RC_TRAIN}" > "${EXIT_FILE}"
  exit "${RC_TRAIN}"
fi

echo "========== [7B Stage 2.4] Evaluate 7B Stage 2 DPO on VAL, UNSEEN TEST, Alignment Tax =========="
start_vllm_7b "${DPO_MERGED}" "qwen25-coder-7b-dpo" "${WS}/runs/stage2_7b_dpo_vllm.log" || {
  rc=$?
  echo "${rc}" > "${EXIT_FILE}"
  exit "${rc}"
}
"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-7b-dpo" \
  --temperature 0.0 \
  --max-turns 10 \
  --reward-mode shaped \
  --workers 3 \
  --output-dir "${WS}/runs/eval_7b_dpo_val"
RC_V=$?

"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-7b-dpo" \
  --temperature 0.0 \
  --max-turns 10 \
  --reward-mode shaped \
  --workers 3 \
  --output-dir "${WS}/runs/eval_7b_dpo_test"
RC_T=$?

"${EVAL_PY}" -m eval.eval_alignment_tax \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-7b-dpo" \
  --workers 3 \
  --output-dir "${WS}/runs/align_tax_7b_dpo" || true

cleanup
RC=$((RC_V | RC_T))
echo "${RC}" > "${EXIT_FILE}"
echo "========== [7B Stage 2 DPO Pipeline Complete | rc=${RC}] =========="
exit "${RC}"
