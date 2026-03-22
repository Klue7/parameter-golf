# RUNBOOK.md

## Goal
Package the current experiment stack without changing model logic, and make the next cloud cycle resumable from a stable A-first baseline.

## Usage
- Run these scripts from a checkout of `codex/genesis-v2`.
- Candidate A auto-creates a `codex/toprecord-port` worktree if needed.
- Candidates B and C run from `codex/genesis-v2`.
- Override any env var inline when launching if the cloud host needs different paths or distributed settings.
- Every wrapper now writes:
  - `logs/<RUN_ID>.txt`
  - `logs/<RUN_ID>.summary.json`

## Current Status
- Promoted mainline: Candidate A
- Candidate B: out
- Candidate C: secondary/reference
- Cloud credits are exhausted for now, so the immediate local priority is analysis, artifact-preservation microstudies, and run-summary hardening.

## Branch Map
- A control:
  - branch `codex/toprecord-port`
  - commit `b490f31398129e3dbc2fddcf46759f108325857b`
- A export challenger:
  - branch `codex/a-export-compact-v2`
  - commit `9d74761adbd7d89e9ba2dedd3a91b8256e87b378`
- Orchestration/docs:
  - branch `codex/genesis-v2`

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

## Harness Presets
- `debug`
  - `MAX_STEPS=8`
  - `VAL_LOSS_EVERY=0`
  - small token caps on final validation, roundtrip, and final TTT
- `screening_65536`
  - `MAX_STEPS=1024`
  - `VAL_LOSS_EVERY=0`
  - `DEBUG_FINAL_VAL_MAX_TOKENS=65536`
  - `DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=65536`
  - `DEBUG_FINAL_TTT_VAL_MAX_TOKENS=65536`
- `highfid_262144`
  - `MAX_STEPS=1024`
  - `VAL_LOSS_EVERY=0`
  - `DEBUG_FINAL_VAL_MAX_TOKENS=262144`
  - `DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=262144`
  - `DEBUG_FINAL_TTT_VAL_MAX_TOKENS=262144`
- `uncapped_restored`
  - `MAX_STEPS=1024`
  - `VAL_LOSS_EVERY=0`
  - `DEBUG_FINAL_VAL_MAX_TOKENS=262144`
  - `DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=0`
  - `DEBUG_FINAL_TTT_VAL_MAX_TOKENS=0`

## Latest Cloud Ranking
1. Candidate A
2. Candidate C
3. Candidate B

Use the machine-readable run summaries plus the ledger in `notes/results_ledger.*` as the source of truth before spending more credits.

## Next Cloud Order
- The next cloud cycle should compare only:
  1. A control uncapped-restored rerun
  2. A_export_compact_v2 under the same uncapped-restored harness
- Exact commands live in `NEXT_CLOUD_RUN_ORDER.md`.

## What Not To Change Next
- No more local gate tuning.
- No tokenizer branch yet.
- No more public ports until credits return.
- No more B/C cloud reruns until A-only artifact work produces a credible improvement lane.

## Remaining Blockers
- Cloud credits are depleted, so restored-metric confirmation work is paused.
- Only one local validation shard is present, so local gate analysis remains fixture-limited.
- Restored metrics still drift with cap level, so the next cloud cycle should prioritize A-first artifact/compression checks instead of more gating theory.
