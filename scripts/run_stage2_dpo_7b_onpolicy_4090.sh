#!/usr/bin/env bash
# Controlled ablation: 100% On-Policy 7B Badcase DPO v2 (reuses existing 640 7B Pass@4 rollouts, 0% Teacher fallback)
set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${RL_WORKSPACE:-${REPO_DIR}/workspace}"
SFT_7B_MERGED="${WS}/runs/sft_qwen25_coder_7b_qlora/final_merged"
ROLLOUT_JSONL="${WS}/datasets/stage2_7b_rollout/sft_rollout_k4.jsonl"
DPO_DATA_DIR="${WS}/datasets/dpo_7b_onpolicy_v2"
DPO_RUN_DIR="${WS}/runs/dpo_qwen25_coder_7b_onpolicy_v2"
DPO_MERGED="${DPO_RUN_DIR}/final_merged"
EVAL_PY="${EVAL_PY:-python3}"
TRAIN_PY="${TRAIN_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PORT=18965
EXIT_FILE="${WS}/runs/stage2_7b_v2_pipeline.exit"

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "${VLLM_PID}" 2>/dev/null || break; sleep 1; done
    kill -KILL "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
  fi
}
trap cleanup EXIT

cd "${REPO_DIR}"
export HF_HOME="${WS}/cache/hf"
export PIP_CACHE_DIR="${WS}/cache/pip"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

rm -rf "${DPO_DATA_DIR}" "${DPO_RUN_DIR}"
mkdir -p "${DPO_DATA_DIR}" "${DPO_RUN_DIR}" \
  "${WS}/runs/eval_7b_dpo_v2_val" "${WS}/runs/eval_7b_dpo_v2_test" "${WS}/runs/align_tax_7b_dpo_v2"

echo "========== [7B DPO v2.1] Build 100% On-Policy 7B DPO Pairs (NO Teacher fallback!) =========="
"${EVAL_PY}" -m data_pipeline.build_dpo_data \
  --sft-rollouts "${ROLLOUT_JSONL}" \
  --min-reward-margin 0.2 \
  --max-pairs-per-task 3 \
  --output-dir "${DPO_DATA_DIR}"
RC1=$?
if [ "${RC1}" -ne 0 ]; then echo "${RC1}" > "${EXIT_FILE}"; exit "${RC1}"; fi

echo "========== [7B DPO v2.2] Train 100% On-Policy Length-Normalized QLoRA DPO (1 epoch) + CPU BF16 Merge =========="
"${TRAIN_PY}" -m training.dpo.train_dpo \
  --config configs/dpo_7b_onpolicy_qlora.yaml \
  --model-path "${SFT_7B_MERGED}" \
  --train-file "${DPO_DATA_DIR}/dpo_train.jsonl" \
  --output-dir "${DPO_RUN_DIR}"
RC2=$?
if [ "${RC2}" -ne 0 ]; then echo "${RC2}" > "${EXIT_FILE}"; exit "${RC2}"; fi

echo "========== [7B DPO v2.3] Evaluate 7B On-Policy DPO v2 (16K ctx) on VAL, UNSEEN TEST, Alignment Tax =========="
"${VLLM_BIN}" serve "${DPO_MERGED}" \
  --served-model-name "qwen25-coder-7b-dpo-v2" \
  --host 127.0.0.1 --port "${PORT}" \
  --dtype bfloat16 --max-model-len 16384 --max-num-seqs 4 \
  --gpu-memory-utilization 0.88 --enable-prefix-caching --enforce-eager \
  > "${WS}/runs/stage2_7b_dpo_v2_vllm.log" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 120); do
  curl -sS "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "qwen25-coder-7b-dpo-v2" && break
  sleep 2
done

"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" --model "qwen25-coder-7b-dpo-v2" \
  --temperature 0.0 --max-turns 10 --reward-mode shaped --workers 3 \
  --output-dir "${WS}/runs/eval_7b_dpo_v2_val"
RC_V=$?

"${EVAL_PY}" -m eval.evaluate_bench \
  --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" --repos-root "${WS}/repos" \
  --base-url "http://127.0.0.1:${PORT}/v1" --model "qwen25-coder-7b-dpo-v2" \
  --temperature 0.0 --max-turns 10 --reward-mode shaped --workers 3 \
  --output-dir "${WS}/runs/eval_7b_dpo_v2_test"
RC_T=$?

"${EVAL_PY}" -m eval.eval_alignment_tax \
  --base-url "http://127.0.0.1:${PORT}/v1" --model "qwen25-coder-7b-dpo-v2" \
  --workers 3 --output-dir "${WS}/runs/align_tax_7b_dpo_v2" || true

cleanup
RC=$((RC_V | RC_T))
echo "${RC}" > "${EXIT_FILE}"
echo "=== 7B_DPO_V2_VAL ==="; cat "${WS}/runs/eval_7b_dpo_v2_val/metrics.json"
echo "=== 7B_DPO_V2_TEST ==="; cat "${WS}/runs/eval_7b_dpo_v2_test/metrics.json"
echo "=== 7B_DPO_V2_TAX ==="; cat "${WS}/runs/align_tax_7b_dpo_v2/alignment_tax_metrics.json"
exit "${RC}"
