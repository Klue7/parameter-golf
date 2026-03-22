# NEXT_CLOUD_RUN_ORDER.md

## Branch Map
- A control code branch:
  - `codex/toprecord-port`
  - `b490f31398129e3dbc2fddcf46759f108325857b`
- A export challenger:
  - `codex/a-export-compact-v1`
  - `b20eb1e2a2607504739bd3f42955e371dd69be72`
- Orchestration/docs branch:
  - `codex/genesis-v2`

## Cloud Order
1. A control uncapped-restored rerun
2. A_export_compact_v1 uncapped-restored challenger

## A Control Command
```bash
cd /workspace/parameter-golf-klue
env \
  DATA_PATH=/workspace/parameter-golf-klue/data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=/workspace/parameter-golf-klue/data/tokenizers/fineweb_1024_bpe.model \
  NPROC_PER_NODE=1 \
  CONTROL_DEBUG_STAGES=1 \
  HARNESS_LEVEL=uncapped_restored \
  MAX_STEPS=1024 \
  VAL_LOSS_EVERY=0 \
  DEBUG_FINAL_VAL_MAX_TOKENS=262144 \
  DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=0 \
  DEBUG_FINAL_TTT_VAL_MAX_TOKENS=0 \
  RUN_ID=cloud_control_toprecord_uncappedrestored_rerun \
  bash scripts/run_control_toprecord_port.sh
```

## A_export_compact_v1 Command
```bash
cd /workspace/parameter-golf-klue
env \
  DATA_PATH=/workspace/parameter-golf-klue/data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=/workspace/parameter-golf-klue/data/tokenizers/fineweb_1024_bpe.model \
  NPROC_PER_NODE=1 \
  CONTROL_DEBUG_STAGES=1 \
  HARNESS_LEVEL=uncapped_restored \
  MAX_STEPS=1024 \
  VAL_LOSS_EVERY=0 \
  DEBUG_FINAL_VAL_MAX_TOKENS=262144 \
  DEBUG_ROUNDTRIP_VAL_MAX_TOKENS=0 \
  DEBUG_FINAL_TTT_VAL_MAX_TOKENS=0 \
  RUN_ID=cloud_a_export_compact_v1_uncappedrestored \
  bash scripts/run_a_export_compact_v1.sh
```

## Compare These Fields
- `Serialized model int8+zlib`
- `final_int8_zlib_roundtrip_exact`
- `final_int8_ttt_lora`
- `wall_clock_s`
- summary JSON `status`
- summary JSON `stalled_reason`
- summary JSON `roundtrip_eval_time_ms`
- summary JSON `final_ttt_eval_time_ms`

## Promotion Rule
- Promote `A_export_compact_v1` only if:
  - restored metrics are equal or negligibly changed
  - artifact bytes improve
  - no runtime or stability regression appears
- Otherwise keep the current A control exporter.
