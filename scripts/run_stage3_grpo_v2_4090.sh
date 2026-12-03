#!/usr/bin/env bash
# Stage 3 GRPO v2 end-to-end runner on a single 24GB RTX 4090:
#   1. Run 8 iterations of persistent-LoRA + 10K-context GRPO (+ DAPO Clip-Higher)
#   2. Validate mid-point (iter_04) and final (iter_08) strictly on VAL (cachetools, 40)
#   3. Evaluate final (and best-val if different) on UNSEEN TEST (colorama, 40) + Alignment Tax (20)

set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${RL_WORKSPACE:-${REPO_DIR}/workspace}"
DPO_MERGED="${WS}/runs/dpo_qwen25_coder_3b_lora/final_merged"
GRPO_RUN_DIR="${WS}/runs/grpo_v2_qwen25_coder_3b_lora"
EVAL_PY="${EVAL_PY:-python3}"
TRAIN_PY="${TRAIN_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT="${STAGE3_VLLM_PORT:-18963}"
EXIT_FILE="${WS}/runs/stage3_v2_pipeline.exit"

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
    echo "[ABORT] Free VRAM too low (${util})"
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
  return 1
}

eval_checkpoint() {
  local ckpt_dir="$1"
  local tag="$2"
  local run_test="$3"
  local val_dir="${WS}/runs/grpo_v2_eval_${tag}_val"
  local test_dir="${WS}/runs/grpo_v2_eval_${tag}_test"
  local tax_dir="${WS}/runs/align_tax_grpo_v2_${tag}"
  mkdir -p "${val_dir}" "${test_dir}" "${tax_dir}"

  start_vllm "${ckpt_dir}" "qwen25-coder-3b-grpo-v2-${tag}" "${WS}/runs/stage3_v2_${tag}_vllm.log" || return $?
  "${EVAL_PY}" -m eval.evaluate_bench \
    --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "qwen25-coder-3b-grpo-v2-${tag}" \
    --temperature 0.0 \
    --max-turns 10 \
    --reward-mode shaped \
    --workers 4 \
    --output-dir "${val_dir}"
  local rc1=$?
  local rc2=0
  if [ "${run_test}" = "yes" ]; then
    "${EVAL_PY}" -m eval.evaluate_bench \
      --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
      --repos-root "${WS}/repos" \
      --base-url "http://127.0.0.1:${PORT}/v1" \
      --model "qwen25-coder-3b-grpo-v2-${tag}" \
      --temperature 0.0 \
      --max-turns 10 \
      --reward-mode shaped \
      --workers 4 \
      --output-dir "${test_dir}"
    rc2=$?
    "${EVAL_PY}" -m eval.eval_alignment_tax \
      --base-url "http://127.0.0.1:${PORT}/v1" \
      --model "qwen25-coder-3b-grpo-v2-${tag}" \
      --workers 4 \
      --output-dir "${tax_dir}" || true
  fi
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

rm -rf "${GRPO_RUN_DIR}"
mkdir -p "${GRPO_RUN_DIR}"

echo "========== [Step 3v2.1] Persistent-LoRA 10K-Context GRPO (+ DAPO Clip-Higher, 8 iters) =========="
"${TRAIN_PY}" -m training.grpo.train_grpo \
  --config configs/grpo_v2_3b_lora.yaml \
  --model-path "${DPO_MERGED}" \
  --train-tasks "${WS}/datasets/stage2_rollout/grpo_train_goldilocks.jsonl" \
  --output-dir "${GRPO_RUN_DIR}"
RC_TRAIN=$?
if [ "${RC_TRAIN}" -ne 0 ]; then
  echo "[ERROR] GRPO v2 failed with rc=${RC_TRAIN}"
  echo "${RC_TRAIN}" > "${EXIT_FILE}"
  exit "${RC_TRAIN}"
fi

echo "========== [Step 3v2.2] Evaluate Mid-point (iter_04) on VAL only =========="
if [ -d "${GRPO_RUN_DIR}/iter_04/merged" ]; then
  eval_checkpoint "${GRPO_RUN_DIR}/iter_04/merged" "iter04" "no" || true
fi

echo "========== [Step 3v2.3] Evaluate Final (iter_08) on VAL + UNSEEN TEST + Alignment Tax =========="
eval_checkpoint "${GRPO_RUN_DIR}/final_merged" "iter08" "yes"
RC_FINAL=$?

# If iter_04 beat iter_08 strictly on VAL (cachetools), also evaluate iter_04 on UNSEEN TEST + Alignment Tax
BEST_TAG="$(python3 - <<'PY'
import json
from pathlib import Path
def score(p):
    if not p.exists(): return (-1.0, -999.0)
    d = json.loads(p.read_text())
    return (float(d.get("fix_rate_pass1", 0.0)), float(d.get("avg_reward", -999.0)))
s4 = score(Path("${RL_WORKSPACE:-./workspace}/runs/grpo_v2_eval_iter04_val/metrics.json"))
s8 = score(Path("${RL_WORKSPACE:-./workspace}/runs/grpo_v2_eval_iter08_val/metrics.json"))
print("iter04" if s4 > s8 else "iter08")
PY
)"
echo "[VAL SELECTION] Best validation checkpoint = ${BEST_TAG}"
if [ "${BEST_TAG}" = "iter04" ]; then
  echo "========== [Step 3v2.4] Evaluating Best-Val (iter_04) on UNSEEN TEST + Alignment Tax =========="
  eval_checkpoint "${GRPO_RUN_DIR}/iter_04/merged" "iter04_bestval" "yes" || true
fi

echo "${RC_FINAL}" > "${EXIT_FILE}"
echo "========== [Stage 3 GRPO v2 Pipeline Complete | rc=${RC_FINAL}] =========="
exit "${RC_FINAL}"
