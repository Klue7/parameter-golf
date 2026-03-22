#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel)"
CURRENT_BRANCH="$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)"
TARGET_BRANCH="codex/a-export-compact-v1"
WORKDIR="$ROOT"

if [[ "$CURRENT_BRANCH" != "$TARGET_BRANCH" ]]; then
  WORKTREE_BASE="${WORKTREE_BASE:-$ROOT/.worktrees}"
  WORKDIR="${WORKTREE_DIR:-$WORKTREE_BASE/a-export-compact-v1}"
  mkdir -p "$WORKTREE_BASE"
  if [[ ! -e "$WORKDIR/.git" ]]; then
    git -C "$ROOT" worktree add "$WORKDIR" "$TARGET_BRANCH"
  fi
fi

cd "$WORKDIR"
if [[ -f .venv/bin/activate && "${SKIP_VENV:-0}" != "1" ]]; then
  # shellcheck disable=SC1091
  . .venv/bin/activate
fi

mkdir -p logs

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMMARY_SCRIPT="${SCRIPT_DIR}/summarize_run.py"

export PYTHONUNBUFFERED=1
export RUN_ID="${RUN_ID:-cloud_a_export_compact_v1}"
export DATA_PATH="${DATA_PATH:-./data/datasets/fineweb10B_sp1024}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-./data/tokenizers/fineweb_1024_bpe.model}"
export VOCAB_SIZE="${VOCAB_SIZE:-1024}"
export MAX_STEPS="${MAX_STEPS:-20000}"
export ITERATIONS="${ITERATIONS:-$MAX_STEPS}"
export EVAL_STRIDE="${EVAL_STRIDE:-64}"
export EVAL_BATCH_SEQS="${EVAL_BATCH_SEQS:-64}"
export INT8_KEEP_TOK_EMB_FP16="${INT8_KEEP_TOK_EMB_FP16:-1}"
export INT8_SERIALIZER_FORMAT="${INT8_SERIALIZER_FORMAT:-compact_v1}"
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
  stage_msg "[stage] launcher:python:start workdir=${WORKDIR} run_id=${RUN_ID}"
  set +e
  python train_gpt.py 2>&1 | tee "${LOG_PATH}"
  rc=${PIPESTATUS[0]}
  set -e
else
  stage_msg "[stage] launcher:torchrun:start workdir=${WORKDIR} run_id=${RUN_ID} nproc=${NPROC_PER_NODE}"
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
  --candidate "A_export_compact_v1" \
  --harness "${HARNESS_LEVEL}" \
  --run-id "${RUN_ID}" \
  --wall-clock-s "${elapsed}" \
  --workdir "${WORKDIR}" >/dev/null
stage_msg "[stage] launcher:python:done rc=${rc}"
exit "${rc}"
