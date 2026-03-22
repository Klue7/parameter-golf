# Findings

## 2026-03-20 Initial scan
- Repo cloned from `https://github.com/openai/parameter-golf.git` at commit `b774930`.
- Root `train_gpt.py` is 1372 lines, still under the repo's 1500-line cap.
- Root `train_gpt.py` defaults:
  - `VOCAB_SIZE=1024`
  - `NUM_LAYERS=9`
  - `MODEL_DIM=512`
  - `NUM_HEADS=8`
  - `NUM_KV_HEADS=4`
  - `MLP_MULT=2`
  - `TRAIN_SEQ_LEN=1024`
  - `TRAIN_BATCH_TOKENS=524288`
  - `ITERATIONS=20000`
  - `MAX_WALLCLOCK_SECONDS=600`
- Root evaluation paths:
  - `eval_val(...)` for flat-stream loss and BPB
  - int8 + zlib export roundtrip validation
  - `eval_val_ttt_lora(...)` as the final printed challenge score path
- Existing document-aware logic:
  - BOS-based document segmentation via `_find_docs`
  - chunked per-document windows via `_compute_chunk_window`
  - per-document LoRA reset between documents
- Existing LoRA / TTT logic:
  - rank-8 LoRA defaults
  - adapters on `lm_head`, `c_q`, and `c_v`
  - one Adam step per chunk during eval
- Existing quantization/export path:
  - per-row int8 for 2D tensors
  - per-tensor int8 for vectors and scalars
  - fp16 passthrough for small float tensors
  - zlib-compressed `final_model.int8.ptz`
- Baseline warning: the repo root is not the same as the naive baseline record. The naive baseline snapshot is `records/track_10min_16mb/2026-03-17_NaiveBaseline/`.
- Current top record shown in the repo README: `1.1748` from `2026-03-19_SlidingWindow_FP16Emb_10L_MuonWD_OvertoneInit`.
- Local environment observed during scan:
  - Ubuntu 24.04.3 LTS on WSL2 kernel `6.6.87.2-microsoft-standard-WSL2`
  - Python `3.12.3`
  - GPU visible: `NVIDIA GeForce RTX 5050 Laptop GPU`
  - Missing before setup: `pip`, `torch`, `numpy`, `sentencepiece`, `datasets`, `huggingface_hub`, `tqdm`

## Portable Delta Matrix
| feature | already present in root? | exact files/functions to touch | local smoke feasibility | expected value | risk |
|---|---|---|---|---|---|
| Sliding-window / strided evaluation | no | `train_gpt.py`: `Hyperparameters`, `GPT.forward_logits`, new `eval_val_sliding(...)`, validation call sites in `main()` | high | high | low |
| FP16 tied embedding export | no | `train_gpt.py`: `keep_float_tensor(...)`, quantization/export path | medium | medium-high | medium |
| Longer warmdown / LR tuning | partial | env-only in `train_gpt.py`; no code port needed | high | medium | medium |
| 10 layers base config | partial | env-only in `train_gpt.py`; no code port needed | high | medium | medium-high |
| Muon decoupled weight decay | no | optimizer step section in `main()` | medium | medium-high | medium |
| Overtone spectral embed init | no | `GPT._init_weights()` and init helpers | low-medium | medium | medium-high |
| LoRA TTT doc-local adaptation | yes | already in root `eval_val_ttt_lora(...)` | high | already landed | low |

## Toprecord Port Note
- First high-confidence public port chosen: sliding-window evaluation.
- Reason:
  - absent from the root script
  - public record shows strong value from evaluation structure alone
  - smoke-testable locally behind env flags without touching training, tokenizer, or quantization behavior by default

## Sliding eval local ablation
- Setup:
  - direct local harness importing `eval_val(...)` and `eval_val_sliding(...)` from `train_gpt.py`
  - same seed, same freshly initialized tiny model, same `LOCAL_VAL_MAX_SEQS=64` subset
  - `TRAIN_SEQ_LEN=256`, `VAL_BATCH_SIZE=2048`, `NUM_LAYERS=4`, `MODEL_DIM=256`, `NUM_HEADS=4`, `NUM_KV_HEADS=2`, `MLP_MULT=2`
  - sliding config: `EVAL_STRIDE=64`, `EVAL_BATCH_SEQS=8`
- Results:
  - standard eval: `val_loss=6.9349`, `val_bpb=4.0571`, `runtime_s=0.648`
  - sliding eval: `val_loss=6.9352`, `val_bpb=4.0537`, `runtime_s=0.230`
  - delta: `val_loss +0.0003`, `val_bpb -0.0034`, `runtime ratio 0.354x`
- Takeaway:
  - sliding-window eval looks worth keeping
  - on this local slice it is effectively loss-neutral, slightly better on BPB, and materially faster
  - next highest-confidence missing public improvement is still FP16 tied-embedding export protection, because it targets the quantize/dequantize roundtrip gap without changing default training behavior

## FP16 export protection local ablation
- Setup:
  - direct local roundtrip harness importing `quantize_state_dict_int8(...)`, `dequantize_state_dict_int8(...)`, and the eval path from `train_gpt.py`
  - same seed, same freshly initialized tiny model, same `LOCAL_VAL_MAX_SEQS=64` subset
  - same eval path for pre-quant and post-dequant comparison: `EVAL_STRIDE=64`, `EVAL_BATCH_SEQS=8`
  - compared baseline export vs `INT8_KEEP_TOK_EMB_FP16=1`
- Results:
  - baseline export:
    - `tok_emb_passthrough=False`
    - `payload_bytes=2910272`
    - pre-quant: `val_loss=6.9352`, `val_bpb=4.0537`
    - post-dequant: `val_loss=6.9356`, `val_bpb=4.0539`
    - delta: `val_loss +0.0004`, `val_bpb +0.0003`
  - FP16 tied-embedding protection:
    - `tok_emb_passthrough=True`
    - `payload_bytes=3170368`
    - pre-quant: `val_loss=6.9352`, `val_bpb=4.0537`
    - post-dequant: `val_loss=6.9352`, `val_bpb=4.0537`
    - delta: effectively zero on this slice
- Takeaway:
  - the patch behaves exactly as intended
  - keeping `tok_emb.weight` in fp16 removes the measurable local roundtrip regression
  - the tradeoff is an extra `260096` payload bytes before compression, so this should stay env-gated while we measure final artifact pressure on stronger runs

## Quantization importance map
- Setup:
  - local sensitivity sweep via `scripts/local_quant_sensitivity.py`
  - same seed, same freshly initialized tiny model, same `LOCAL_VAL_MAX_SEQS=64` subset
  - same eval path for all cases: `EVAL_STRIDE=64`, `EVAL_BATCH_SEQS=8`
  - baseline already includes the default control-tensor fp32 passthroughs from the root export path
- Ranked results:
  - `tok_emb_fp16`
    - payload `3170368` bytes, extra `260096`
    - pre `6.9352 / 4.0537`, post `6.9352 / 4.0537`
    - roundtrip delta effectively zero
    - BPB preserved vs baseline: `+0.0003`
    - preserved BPB per extra byte: `9.82e-10`
  - `tok_emb_plus_norm_bias_fp16`
    - identical to `tok_emb_fp16` on this slice
    - adding `norm,bias` passthrough on top of `tok_emb` changed neither payload nor quality
  - `baseline_current_export`
    - payload `2910272` bytes
    - pre `6.9352 / 4.0537`, post `6.9356 / 4.0539`
    - roundtrip delta: `+0.0004 loss`, `+0.0003 bpb`
  - `norm_bias_fp16`
    - identical to baseline on this slice
    - no extra bytes, no quality change
- Takeaway:
  - `tok_emb.weight` is the only clearly high-value protected tensor group in this first sweep
  - broad `norm,bias` passthrough does not buy anything measurable here
  - the default control-tensor protections appear sufficient for this tiny setup, so the next useful map expansion should target other large, semantically important tensors rather than more low-dimensional groups

## Execution Path Map
- Entry point: `main()` orchestrates setup, training, validation, export, roundtrip eval, and final LoRA TTT eval.
- Training loop:
  - `DistributedTokenLoader.next_batch(...)` slices next-token training batches from the shard stream.
  - `GPT.forward(...)` computes the model loss, optionally with LoRA deltas applied.
  - `main()` runs grad accumulation, optimizer stepping, periodic train logging, and wallclock-based early stop.
- Standard validation path:
  - `load_validation_tokens(...)` loads `fineweb_val_*` into a flat token tensor and preserves the `+1` target-shift token.
  - `build_sentencepiece_luts(...)` prepares token-byte lookup tables for tokenizer-agnostic BPB.
  - `eval_val(...)` evaluates non-overlapping sequence chunks over the loaded validation tensor and returns `(val_loss, val_bpb)`.
- Sliding-window / strided evaluation:
  - Not present in the current root `train_gpt.py`.
  - Sliding-window logic exists only in record snapshots under `records/...`, not in the root script.
- Document boundary handling:
  - `BOS_ID = 1` marks document starts.
  - `_find_docs(...)` segments the validation stream into document spans using BOS positions.
  - `_compute_chunk_window(...)` turns each document into chunk-local context windows for TTT eval.
- LoRA / TTT document-local adaptation:
  - `BatchedLinearLoRA` and `BatchedTTTLoRA` define per-batch LoRA weights for `lm_head`, `c_q`, and `c_v`.
  - `_build_ttt_optimizer(...)` and `_reset_ttt_optimizer(...)` manage the per-document TTT optimizer state.
  - `eval_val_ttt_lora(...)` is the full document-local adaptation path:
    - load validation tokens
    - segment docs with `_find_docs(...)`
    - batch and sort docs by length
    - score each chunk first
    - then adapt LoRA weights on non-final chunks only
    - reset adapters between document batches
- Export / quantization / roundtrip evaluation:
  - `quantize_state_dict_int8(...)` creates the int8-per-row / int8-per-tensor export object.
  - `dequantize_state_dict_int8(...)` restores tensors from the compressed export object.
  - `main()` writes `final_model.pt`, writes `final_model.int8.ptz`, reloads it, then re-runs `eval_val(...)` as the roundtrip check.
  - `main()` then runs `eval_val_ttt_lora(...)` as the final printed competition score path.
- Local-only helpers:
  - `LOCAL_SMOKE_MODE` skips forced final validation at the last step and exits before serialization, roundtrip eval, and TTT eval.
  - `LOCAL_VAL_MAX_SEQS` only matters when `LOCAL_SMOKE_MODE=1`; it caps validation to the first `LOCAL_VAL_MAX_SEQS` sequences inside `load_validation_tokens(...)`.
- Narrowest Genesis-Golf v1 insertion point:
  - `eval_val_ttt_lora(...)` inside the per-chunk loop, after `ptl = base_model(...)` is computed and before the current unconditional adaptation step on non-final chunks.
  - That location already has:
    - per-doc chunk losses
    - a chunk-local context window
    - the existing `mask` for trainable chunks
    - a clean reset boundary between documents
  - This is the narrowest place to add:
    - cheap first-pass surprise score
    - threshold decision
    - adapt only on hard docs or windows
    - reset afterward
- What should stay untouched for now:
  - `DistributedTokenLoader` and training data flow
  - `eval_val(...)` flat-stream baseline path
  - `quantize_state_dict_int8(...)` and `dequantize_state_dict_int8(...)`
  - `GPT.forward(...)` core model behavior
  - local-only flags beyond the local-lab branch

## 2026-03-22 A Export Compact v1
- Goal:
  - keep Candidate A math unchanged
  - keep `tok_emb` FP16 preservation unchanged
  - change only the serialized container for the already-quantized payload
- Current exporter:
  - `quantize_state_dict_int8(...)` builds `quant_obj`
  - `torch.save(quant_obj)` creates the raw container
  - `zlib.compress(..., level=9)` produces `final_model.int8.ptz`
- Prototype exporter:
  - `INT8_SERIALIZER_FORMAT=compact_v1`
  - deterministic header-plus-raw-bytes container
  - same `quant_obj`, same restored tensors, same zlib outer compression
- Audit target:
  - compare container bytes, save/load time, and local roundtrip BPB without changing quantization or restored math
- Local comparison result on the existing tiny roundtrip fixture:
  - baseline `torchsave_zlib`
    - artifact `1504219`
    - payload `3170368`
    - raw container `3185933`
    - roundtrip BPB `4.053682`
    - save/load `0.121783s / 0.011405s`
  - `compact_v1`
    - artifact `1498715`
    - payload `3170368`
    - raw container `3177127`
    - header `6747`
    - roundtrip BPB `4.053682`
    - save/load `0.109095s / 0.009106s`
- Byte interpretation:
  - quantized tensor bytes: `1048576`
  - scale bytes: `6144`
  - passthrough bytes: `2115648`
  - current exporter overhead above raw tensor bytes: `15565`
  - compact exporter overhead above raw tensor bytes: `6759`
  - compact exporter saves `8806` raw container bytes before zlib
  - compact exporter saves `5504` compressed bytes on this fixture with no measurable restored-quality change
- Lane verdict:
  - keep the lane for the next cloud cycle
  - it is a small but clean win, and it changes only container overhead rather than model math
- Operational validation:
  - repeated compare (`3` repeats) produced identical artifact bytes for both serializers on every run
  - repeated roundtrip BPB was identical for both serializers on every run
  - truncated-artifact loading failed every time for both serializers, so the corruption check behaved as expected
  - mean save/load timings stayed slightly better for `compact_v1`
    - baseline `torchsave_zlib`: save `0.114518s`, load `0.011376s`
    - `compact_v1`: save `0.114517s`, load `0.009981s`

## 2026-03-22 Next Compression Hypothesis
- One next hypothesis only:
  - compact the `compact_v1` header further by replacing repeated tensor names, dtype strings, and group labels with indexed tables / short integer tags
- Why this is the next best target:
  - the current compact lane already removed most of the container overhead without touching model math
  - the remaining explicit header is still `6747` bytes on the local fixture, which is now the clearest concentrated non-tensor overhead
  - this stays fully within serialization/container economics and does not reopen quantization or architecture design
- What not to do next:
  - no new preservation tensors
  - no gating work
  - no quantization redesign

## 2026-03-22 Compact V2 Plan
- `compact_v2` keeps:
  - the same quantized tensor bytes
  - the same scale tensors
  - the same passthrough tensors
  - the same `tok_emb` FP16 preservation rule
  - the same restore math
- `compact_v2` changes only:
  - header packing
  - repeated string elimination
  - redundant metadata removal
- local exporter shootout now targets:
  - `torchsave_zlib`
  - `compact_v1`
  - `compact_v2`
- fixture tiers:
  - `tiny`
  - `standard`
  - `stress`

## 2026-03-22 Compact V2 Result
- Standard-tier exporter comparison (`3` repeats):
  - `torchsave_zlib`
    - artifact `1504219`
    - raw container `3185933`
    - header `0`
    - roundtrip BPB `4.053682`
    - determinism `True`
    - corruption check `True`
  - `compact_v1`
    - artifact `1498715`
    - raw container `3177127`
    - header `6747`
    - roundtrip BPB `4.053682`
    - determinism `True`
    - corruption check `True`
  - `compact_v2`
    - artifact `1498619`
    - raw container `3172417`
    - header `2041`
    - roundtrip BPB `4.053682`
    - determinism `True`
    - corruption check `True`
- Tier sanity checks:
  - `tiny`
    - `compact_v2` beat `compact_v1` by `115` compressed bytes and kept identical BPB / equivalence checks
  - `stress`
    - `compact_v2` beat `compact_v1` by `62` compressed bytes and kept identical BPB / equivalence checks
- Equivalence checks added and passing:
  - tensor name match
  - tensor count match
  - tensor shape match
  - stored tensor exact match
  - passthrough tensor exact match
  - deterministic parse / reserialize
  - truncated artifact failure behavior
- Byte-budget interpretation on the standard fixture:
  - payload bytes stay fixed at `3170368`
  - quantized tensor bytes stay fixed at `1048576`
  - scale bytes stay fixed at `6144`
  - passthrough bytes stay fixed at `2115648`
  - `compact_v1` serializer overhead: `6759`
  - `compact_v2` serializer overhead: `2049`
  - `compact_v2` reduces explicit header bytes from `6747` to `2041`
  - compressed artifact win vs `compact_v1`: `96` bytes
- Lane verdict:
  - promote `compact_v2`
  - the win is small, but it is deterministic, preserves restored behavior exactly on the local fixtures, and stays fully inside container/header economics
- Best local exporter lane:
  - branch `codex/a-export-compact-v2`
  - worktree `/home/klue/dev/projects/.worktrees/a-export-compact-v2`
- Next compression hypothesis after `compact_v2`:
  - compact header metadata further by replacing the remaining name/dtype lookup tables with shorter indexed encodings or packed numeric tags before considering any deeper payload changes
