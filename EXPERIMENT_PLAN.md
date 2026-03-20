# EXPERIMENT_PLAN.md

## Goal
Create a disciplined experiment ladder for local smoke testing first, then controlled ports of proven record ideas, then new Genesis-style variants.

## Branching
- Use `codex/` branch names.
- Keep one hypothesis family per branch.
- Do not mix documentation/setup work with behavior-changing experiments.

Suggested branch names:
- `codex/baseline-local`
- `codex/top-record-port`
- `codex/genesis-v1`

## Lane 1: Baseline Reproduction
Purpose:
- Get a clean local smoke run with the current root repo code before modifying behavior.

Scope:
- Use root `train_gpt.py` exactly as cloned.
- Use `--train-shards 1`.
- Prefer 1 GPU and small smoke settings locally.

Success criteria:
- Dataset downloads successfully.
- `python -m py_compile` passes.
- A short 1-GPU smoke run completes and prints:
  - `final_int8_zlib_roundtrip_exact`
  - `final_int8_ttt_lora`
- Notes capture runtime, memory, artifact size, and any local failures.

Important warning:
- Root `train_gpt.py` is not the same thing as the naive baseline record. It already includes LoRA TTT evaluation and export logic beyond the original baseline snapshot.

## Lane 2: Top-Record Port
Purpose:
- Port one proven idea family at a time from the current record folders into a controlled branch.

Priority sources:
- `records/track_10min_16mb/2026-03-19_SlidingWindow_FP16Emb_10L_MuonWD_OvertoneInit/`
- `records/track_10min_16mb/2026-03-19_SlidingWindowEval/`
- `records/track_10min_16mb/2026-03-17_LoRA_TTT/`
- `records/track_10min_16mb/2026-03-19_10L_MixedPrecision/`

Port order:
1. Eval-only ideas
2. Export/compression ideas
3. Training hyperparameter ideas
4. Architecture changes

Success criteria:
- Each port is isolated behind env flags where practical.
- Each port has a before/after note on:
  - local runtime
  - output artifact size
  - `final_int8_zlib_roundtrip_exact`
  - `final_int8_ttt_lora`
- No change family lands without a narrow smoke test.

## Lane 3: Genesis-v1
Purpose:
- Add new hypotheses only after baseline and top-record ports are mapped cleanly.

Rules:
- One experimental theme per branch.
- Default behavior must remain baseline-compatible.
- Prefer additive flags over rewiring defaults.
- Every experiment must log runtime, size, and score together.

Candidate themes:
- TTT schedule changes
- document-isolated eval variants
- quantization passthrough tuning
- layerwise precision policies
- longer-context local probes
- compression-aware initialization ideas

## Short Ablation Order
1. Baseline syntax check.
2. Baseline 1-shard local smoke.
3. Eval-only ablations.
4. Quantization/export ablations.
5. Learning-rate and warmdown ablations.
6. Depth and architecture ablations.
7. New Genesis-v1 ideas.

## Minimal Scorecard
Record these together for every non-doc change:
- branch name
- commit hash
- command run
- dataset shard count
- wallclock
- peak memory
- `final_int8_zlib_roundtrip_exact`
- `final_int8_ttt_lora`
- compressed model bytes
- code bytes
- total counted bytes

## Stop Conditions
- Stop if a change breaks dataset loading, export, or final eval.
- Stop if a change only helps pre-quant metrics but harms the counted post-quant path.
- Stop if a change cannot be toggled off cleanly and is not clearly superior.
