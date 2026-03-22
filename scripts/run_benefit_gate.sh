#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel)"
CURRENT_BRANCH="$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)"
TARGET_BRANCH="codex/genesis-v2"

if [[ "$CURRENT_BRANCH" != "$TARGET_BRANCH" ]]; then
  echo "Expected branch $TARGET_BRANCH, got $CURRENT_BRANCH" >&2
  exit 1
fi

cd "$ROOT"
if [[ -f .venv/bin/activate && "${SKIP_VENV:-0}" != "1" ]]; then
  # shellcheck disable=SC1091
  . .venv/bin/activate
fi

mkdir -p logs

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMMARY_SCRIPT="${SCRIPT_DIR}/summarize_run.py"

export PYTHONUNBUFFERED=1
export RUN_ID="${RUN_ID:-cloud_benefit_gate}"
export DATA_PATH="${DATA_PATH:-./data/datasets/fineweb10B_sp1024}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-./data/tokenizers/fineweb_1024_bpe.model}"
export VOCAB_SIZE="${VOCAB_SIZE:-1024}"
export MAX_STEPS="${MAX_STEPS:-20000}"
export ITERATIONS="${ITERATIONS:-$MAX_STEPS}"
export EVAL_STRIDE="${EVAL_STRIDE:-64}"
export EVAL_BATCH_SEQS="${EVAL_BATCH_SEQS:-64}"
export INT8_KEEP_TOK_EMB_FP16="${INT8_KEEP_TOK_EMB_FP16:-1}"
export TTT_SELECTIVE_ENABLE="${TTT_SELECTIVE_ENABLE:-0}"
export TTT_BENEFIT_GATE_ENABLE="${TTT_BENEFIT_GATE_ENABLE:-1}"
export TTT_BENEFIT_PROBE_CHUNKS="${TTT_BENEFIT_PROBE_CHUNKS:-1}"
export TTT_BENEFIT_MIN_GAIN="${TTT_BENEFIT_MIN_GAIN:-0.0020}"
export TTT_BENEFIT_MIN_REMAINING_CHUNKS="${TTT_BENEFIT_MIN_REMAINING_CHUNKS:-3}"
export TTT_BENEFIT_MAX_PROBE_DOCS="${TTT_BENEFIT_MAX_PROBE_DOCS:-0}"
export TTT_BENEFIT_MAX_PROBE_FRACTION="${TTT_BENEFIT_MAX_PROBE_FRACTION:-0.0}"
export CONTROL_DEBUG_STAGES="${CONTROL_DEBUG_STAGES:-0}"
export HARNESS_LEVEL="${HARNESS_LEVEL:-custom}"

LOG_PATH="logs/${RUN_ID}.txt"
SUMMARY_PATH="logs/${RUN_ID}.summary.json"
SECONDS=0

stage_msg() {
  if [[ "${CONTROL_DEBUG_STAGES}" == "1" ]]; then
    echo "$*"
  fi
}

if [[ "${CONTROL_DEBUG_STAGES}" == "1" ]]; then
  trap 'rc=$?; echo "[stage] launcher:err line=${BASH_LINENO[0]} rc=${rc}" >&2' ERR
fi

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

if [[ "$NPROC_PER_NODE" == "1" ]]; then
  stage_msg "[stage] launcher:python:start workdir=${ROOT} run_id=${RUN_ID}"
  set +e
  python train_gpt.py 2>&1 | tee "${LOG_PATH}"
  rc=${PIPESTATUS[0]}
  set -e
else
  stage_msg "[stage] launcher:torchrun:start workdir=${ROOT} run_id=${RUN_ID} nproc=${NPROC_PER_NODE}"
  set +e
  torchrun \
    --nproc_per_node="$NPROC_PER_NODE" \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    train_gpt.py 2>&1 | tee "${LOG_PATH}"
  rc=${PIPESTATUS[0]}
  set -e
fi

elapsed=$SECONDS
echo "wall_clock_s:${elapsed}" | tee -a "${LOG_PATH}"
python "${SUMMARY_SCRIPT}" \
  --log "${LOG_PATH}" \
  --summary "${SUMMARY_PATH}" \
  --candidate "C" \
  --harness "${HARNESS_LEVEL}" \
  --run-id "${RUN_ID}" \
  --wall-clock-s "${elapsed}" \
  --workdir "${ROOT}" >/dev/null
stage_msg "[stage] launcher:python:done rc=${rc}"
exit "${rc}"
