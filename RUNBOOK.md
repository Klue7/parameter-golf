# RUNBOOK.md

## Goal
Package the current cloud-ready experiment stack without changing model logic.

## Usage
- Run these scripts from a checkout of `codex/genesis-v2`.
- Candidate A auto-creates a `codex/toprecord-port` worktree if needed.
- Candidates B and C run from `codex/genesis-v2`.
- Override any env var inline when launching if the cloud host needs different paths or distributed settings.

## Common Prereqs
- Validation and training data already downloaded under `./data/datasets/fineweb10B_sp1024`
- Tokenizer present at `./data/tokenizers/fineweb_1024_bpe.model`
- Python env with `torch`, `sentencepiece`, `datasets`, and repo deps installed
- Distributed launch vars available when using multiple GPUs:
  - `NPROC_PER_NODE`
  - `NNODES`
  - `NODE_RANK`
  - `MASTER_ADDR`
  - `MASTER_PORT`

## Candidate A
- Branch: `codex/toprecord-port`
- Script: `scripts/run_control_toprecord_port.sh`
- Purpose:
  - public-parent control
  - sliding-window eval plus FP16 `tok_emb` export protection
  - no selective gating
- Required env flags:
  - `EVAL_STRIDE=64`
  - `EVAL_BATCH_SEQS=64`
  - `INT8_KEEP_TOK_EMB_FP16=1`
- Advance metric:
  - establishes the control `final_int8_zlib_roundtrip_exact` and `final_int8_ttt_lora`
  - must be stable before candidate gating comparisons are trusted

## Candidate B
- Branch: `codex/genesis-v2`
- Script: `scripts/run_raw_loss_selective.sh`
- Purpose:
  - practical control
  - current best local gate
  - raw-loss selective adaptation on top of the public parent
- Required env flags:
  - `EVAL_STRIDE=64`
  - `EVAL_BATCH_SEQS=64`
  - `INT8_KEEP_TOK_EMB_FP16=1`
  - `TTT_SELECTIVE_ENABLE=1`
  - `TTT_SURPRISE_THRESHOLD=6.93`
  - `TTT_SURPRISE_WARMUP_CHUNKS=1`
- Advance metric:
  - beats Candidate A on `final_int8_ttt_lora` without opening an unacceptable roundtrip gap

## Candidate C
- Branch: `codex/genesis-v2`
- Script: `scripts/run_benefit_gate.sh`
- Purpose:
  - novelty candidate
  - length-aware benefit gating on top of the public parent
- Required env flags:
  - `EVAL_STRIDE=64`
  - `EVAL_BATCH_SEQS=64`
  - `INT8_KEEP_TOK_EMB_FP16=1`
  - `TTT_BENEFIT_GATE_ENABLE=1`
  - `TTT_BENEFIT_PROBE_CHUNKS=1`
  - `TTT_BENEFIT_MIN_GAIN=0.0020`
  - `TTT_BENEFIT_MIN_REMAINING_CHUNKS=3`
  - `TTT_BENEFIT_MAX_PROBE_DOCS=0`
  - `TTT_BENEFIT_MAX_PROBE_FRACTION=0.0`
- Advance metric:
  - matches or beats Candidate B on `final_int8_ttt_lora`, or stays close while reducing probe/adaptation spend enough to justify the added gate

## First Cloud Order
1. Candidate A
2. Candidate B
3. Candidate C

Start with one seed each, identical data path, identical eval path, and compare:
- `final_int8_zlib_roundtrip_exact`
- `final_int8_ttt_lora`
- roundtrip gap
- wallclock

## What Not To Change Next
- No more local gate tuning.
- No tokenizer branch yet.
- No more public ports until real compute results arrive.

## Remaining Blockers
- No cloud credits or cluster reservation are available yet.
- Only one local validation shard is present, so local gate analysis is still fixture-limited.
- Candidate C has not yet beaten the raw-loss control on full validation; it is packaged as the novelty lane, not the default winner.
