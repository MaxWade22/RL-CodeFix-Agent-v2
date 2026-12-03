#!/usr/bin/env bash
# End-to-end Stage 3 pipeline on a single 24GB RTX 4090:
#   0. Stage 0 Base Alignment Tax (20 single-turn Python tasks, ~20s) to complete 4-stage table
#   1. Stage 3 Multi-turn Observation-Masked GRPO (+ DAPO Clip-Higher + Schulman k3 KL)
#      initialized from Stage 2 DPO final_merged on 97 Pass@8 Goldilocks tasks
#   2. vLLM serve Stage 3 GRPO final_merged -> Eval val (cachetools 40), unseen test (colorama 40),
#      and Alignment Tax (20 tasks), then cleanly release GPU via trap EXIT.

set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${RL_WORKSPACE:-${REPO_DIR}/workspace}"
BASE_MODEL="${WS}/models/Qwen2.5-Coder-3B-Instruct"
DPO_MERGED="${WS}/runs/dpo_qwen25_coder_3b_lora/final_merged"
GRPO_RUN_DIR="${WS}/runs/grpo_qwen25_coder_3b_lora"
GRPO_MERGED="${GRPO_RUN_DIR}/final_merged"
EVAL_PY="${EVAL_PY:-python3}"
TRAIN_PY="${TRAIN_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT="${STAGE3_VLLM_PORT:-18963}"
EXIT_FILE="${WS}/runs/stage3_pipeline.exit"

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
target = min(0.75, max(0.45, (free_mb - 2800.0) / total_mb))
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
      echo "[ERROR] vLLM exited unexpectedly!"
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

mkdir -p "${GRPO_RUN_DIR}" "${WS}/runs/align_tax_base_3b" \
  "${WS}/runs/grpo_eval_3b_val" "${WS}/runs/grpo_eval_3b_test" "${WS}/runs/align_tax_grpo_3b"

if [ ! -f "${WS}/runs/align_tax_base_3b/alignment_tax_metrics.json" ]; then
  echo "========== [Step 3.0] Stage 0 Base Alignment Tax Baseline (20 tasks) =========="
  start_vllm "${BASE_MODEL}" "qwen25-coder-3b-base" "${WS}/runs/stage3_base_vllm.log" && {
    "${EVAL_PY}" -m eval.eval_alignment_tax \
      --base-url "http://127.0.0.1:${PORT}/v1" \
      --model "qwen25-coder-3b-base" \
      --workers 4 \
      --output-dir "${WS}/runs/align_tax_base_3b" || true
    cleanup
    sleep 3
  }
fi

echo "========== [Step 3.1] Stage 3 Multi-turn Observation-Masked GRPO (+ DAPO Clip-Higher) =========="
"${TRAIN_PY}" -m training.grpo.train_grpo \
  --config configs/grpo_3b_lora.yaml \
  --model-path "${DPO_MERGED}" \
  --train-tasks "${WS}/datasets/stage2_rollout/grpo_train_goldilocks.jsonl" \
  --output-dir "${GRPO_RUN_DIR}"
RC_GRPO=$?
if [ "${RC_GRPO}" -ne 0 ]; then
  echo "[ERROR] Stage 3 GRPO failed with rc=${RC_GRPO}"
  echo "${RC_GRPO}" > "${EXIT_FILE}"
  exit "${RC_GRPO}"
fi

echo "========== [Step 3.2] Evaluate Stage 3 GRPO on VAL, UNSEEN TEST, and Alignment Tax =========="
start_vllm "${GRPO_MERGED}" "qwen25-coder-3b-grpo-v1" "${WS}/runs/stage3_grpo_vllm.log" || {
  rc=$?
  echo "${rc}" > "${EXIT_FILE}"
  exit "${rc}"
}

"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-grpo-v1" \
  --temperature 0.0 \
  --max-turns 10 \
  --reward-mode shaped \
  --workers 4 \
  --output-dir "${WS}/runs/grpo_eval_3b_val"
RC_V=$?

"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-grpo-v1" \
  --temperature 0.0 \
  --max-turns 10 \
  --reward-mode shaped \
  --workers 4 \
  --output-dir "${WS}/runs/grpo_eval_3b_test"
RC_T=$?

"${EVAL_PY}" -m eval.eval_alignment_tax \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "qwen25-coder-3b-grpo-v1" \
  --workers 4 \
  --output-dir "${WS}/runs/align_tax_grpo_3b" || true

cleanup
RC=$((RC_V | RC_T))
echo "${RC}" > "${EXIT_FILE}"
echo "========== [Stage 3 Pipeline Complete | rc=${RC}] =========="
exit "${RC}"
