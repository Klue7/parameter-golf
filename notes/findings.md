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

## Genesis-v2 integration status
- Branch base:
  - `codex/genesis-v2` now starts from `codex/toprecord-port` and includes the selective-TTT patch from `codex/genesis-v1`
- Integration result:
  - selective-TTT cherry-pick applied cleanly on top of sliding eval and FP16 `tok_emb` export protection
  - default behavior remains unchanged when selective mode is off
- Tiny integrated smoke:
  - sliding eval: `val_loss=6.9358`, `val_bpb=4.0354`
  - roundtrip with `INT8_KEEP_TOK_EMB_FP16=1`: zero measurable delta on this slice, `tok_emb_passthrough=True`
  - selective TTT executed with `ttt_selective_docs total:9 adapted:5 skipped:4`
  - selective TTT result: `val_loss=6.9210`, `val_bpb=4.0246`
- Status:
  - the integrated branch is locally stable for smoke-level work
  - the next best novelty change is to replace raw-loss gating with pilot-benefit gating so continuation depends on measured improvement, not just difficulty

## Pilot-benefit gating
- Implementation:
  - added `TTT_BENEFIT_GATE_ENABLE`, `TTT_BENEFIT_PROBE_CHUNKS`, and `TTT_BENEFIT_MIN_GAIN`
  - kept the raw-loss selective path intact as the fallback when benefit gating is off
  - added `_eval_val_ttt_lora_benefit_gate(...)` for the probe-and-decide path and `_eval_val_ttt_lora_standard(...)` as the extracted standard/selective path
- Benefit-gate behavior:
  - score probe-next chunk without adaptation
  - adapt on the probe warmup chunk(s)
  - score the probe-next chunk again with the adapted LoRA
  - continue adapting only if measured gain clears the threshold
  - otherwise reset and skip the doc
- Tiny local smoke:
  - used an in-memory synthetic validation stream of 4 short BOS-delimited docs to avoid paying the full file-loading path for a gate-mechanics check
  - always-on TTT: `val_loss=6.9365`, `val_bpb=10.0726`
  - raw-loss selective TTT: `val_loss=6.9365`, `val_bpb=10.0726`
  - pilot-benefit gated TTT: `val_loss=6.9365`, `val_bpb=10.0726`
  - pilot counters: `total=4`, `adapted=0`, `skipped=4`, `probe_positive=0`, `mean_probe_gain=0.0000`
- Takeaway:
  - the pilot-benefit gate is mechanically working and is making a distinct skip decision based on measured gain
  - this particular synthetic smoke is too simple to show a benefit signal, so the next step is not code plumbing; it is choosing a better local probe fixture or threshold regime for evaluation

## Pilot-benefit gating on real-doc fixture
- Fixture:
  - one real validation shard loaded once into memory: `fineweb_val_000000.bin`
  - selected 6 actual BOS-delimited docs with lengths:
    - `(0, 523)`, `(1, 1259)`, `(5, 515)`, `(7, 408)`, `(11, 1183)`, `(13, 867)`
  - total fixture tokens: `4755`
  - local model for sweep: `2` layers, `64` model dim, `2` heads, `1` KV head, `LoRA rank 4`
- Results:
  - always-on TTT:
    - `val_loss=6.9295`, `val_bpb=3.9346`
    - `adapted=6`, `skipped=0`
  - raw-loss selective TTT (`TTT_SURPRISE_THRESHOLD=6.93`):
    - `val_loss=6.9295`, `val_bpb=3.9346`
    - `adapted=0`, `skipped=6`
  - pilot-benefit gating:
    - `gain=0.0`: `val_loss=6.9298`, `val_bpb=3.9348`, `adapted=6`, `skipped=0`, `probe_positive=6`, `mean_probe_gain=0.0025`
    - `gain=1e-4`: same as `0.0`
    - `gain=5e-4`: same as `0.0`
    - `gain=1e-3`: same as `0.0`
- Takeaway:
  - pilot-benefit gating does show a real positive probe signal on actual docs
  - within the tested threshold range, the gain is strong enough that every doc clears the gate, so the path is not selective yet
  - the current best threshold is a four-way tie across `0.0`, `1e-4`, `5e-4`, and `1e-3`
  - this path is worth carrying forward, but the next experiment should widen the gain threshold range or use a more diverse real-doc fixture to induce an actual adapt/skip split

## Pilot-benefit gain distribution
- Fixture:
  - broadened to `12` real docs sampled across short, medium, and long buckets
  - local constraint: only one validation shard is present in this workspace, so all samples still come from `fineweb_val_000000.bin`
  - selected docs:
    - short: `(2, 331)`, `(7, 408)`, `(10, 301)`, `(17, 306)`
    - medium: `(0, 523)`, `(5, 515)`, `(13, 867)`, `(15, 532)`
    - long: `(1, 1259)`, `(3, 1759)`, `(8, 1570)`, `(11, 1183)`
  - total fixture tokens: `9554`
- Probe-gain distribution:
  - per-doc gains:
    - `0.007345`, `0.005808`, `0.000555`, `0.000903`, `0.003368`, `0.001942`, `0.004407`, `0.001240`, `0.000649`, `0.000751`, `0.000234`, `0.000395`
  - summary stats:
    - `min=0.000234`
    - `p25=0.000626`
    - `median=0.001071`
    - `p75=0.003628`
    - `max=0.007345`
    - `mean=0.002300`
- Quantile threshold sweep:
  - always-on TTT:
    - `val_loss=6.9276`, `val_bpb=4.0044`
    - `adapted=12`, `skipped=0`
  - raw-loss selective TTT:
    - `val_loss=6.9268`, `val_bpb=4.0039`
    - `adapted=0`, `skipped=12`
  - pilot-benefit `p25` (`0.000626`):
    - `val_loss=6.9278`, `val_bpb=4.0045`
    - `adapted=12`, `skipped=0`
    - `probe_positive=12`, `mean_probe_gain=0.003453`
  - pilot-benefit `median` (`0.001071`):
    - `val_loss=6.9286`, `val_bpb=4.0050`
    - `adapted=8`, `skipped=4`
    - `probe_positive=12`, `mean_probe_gain=0.002757`
  - pilot-benefit `p75` (`0.003628`):
    - `val_loss=6.9312`, `val_bpb=4.0065`
    - `adapted=2`, `skipped=10`
    - `probe_positive=12`, `mean_probe_gain=0.003008`
- Takeaway:
  - the benefit gate can now split docs meaningfully once thresholds come from the observed gain distribution
  - the useful threshold range is around the median to upper-quartile band, roughly `0.001` to `0.0036`
  - pilot-benefit gating is a better research path than raw-loss gating because it exposes a real gain distribution and a controllable adapt/skip tradeoff, but on this slice it is not yet outperforming either always-on TTT or the current raw-loss gate on BPB

## Warmup-loss vs probe-gain analysis
- Fixture update:
  - reran the broadened 12-doc real-doc fixture with one shared base model snapshot for all cases, so always-on, raw-loss, and pilot-benefit results are directly comparable
  - local limitation still applies: only `fineweb_val_000000.bin` is present, so this is length-diverse but not shard-diverse
- Summary stats:
  - warmup loss:
    - `min=6.920223`
    - `max=6.939462`
    - `mean=6.931870`
    - `median=6.932656`
  - probe gain:
    - `min=0.000767`
    - `p25=0.001706`
    - `median=0.002220`
    - `p75=0.003872`
    - `max=0.009502`
    - `mean=0.003297`
  - warmup-loss / probe-gain correlation:
    - `pearson=-0.055`
- Interpretation:
  - warmup loss does not predict benefit well enough to use alone as the main gating signal on this slice
  - the near-zero correlation means "harder by warmup loss" and "benefits more from probe adaptation" are effectively different signals here
- Disagreement cases:
  - raw-loss skipped docs that showed meaningful probe gain:
    - `fineweb_val_000000.bin#3` (`len=1759`, `warmup_loss=6.920223`, `probe_gain=0.005778`)
    - `fineweb_val_000000.bin#8` (`len=1570`, `warmup_loss=6.927423`, `probe_gain=0.002009`)
  - raw-loss adapted docs with comparatively low probe gain:
    - `fineweb_val_000000.bin#11` (`len=1183`, `warmup_loss=6.939462`, `probe_gain=0.001667`)
    - `fineweb_val_000000.bin#13` (`len=867`, `warmup_loss=6.933427`, `probe_gain=0.001515`)
    - `fineweb_val_000000.bin#15` (`len=532`, `warmup_loss=6.933305`, `probe_gain=0.001719`)
- Quantile-gated pilot results on the paired-weight run:
  - raw-loss selective:
    - `val_loss=6.9267`, `val_bpb=4.0038`
    - `adapted=0`, `skipped=12`
  - pilot-benefit `p25` (`0.001706`):
    - `val_loss=6.9286`, `val_bpb=4.0050`
    - `adapted=9`, `skipped=3`
  - pilot-benefit `median` (`0.002220`):
    - `val_loss=6.9310`, `val_bpb=4.0064`
    - `adapted=6`, `skipped=6`
  - pilot-benefit `p75` (`0.003872`):
    - `val_loss=6.9317`, `val_bpb=4.0067`
    - `adapted=4`, `skipped=8`
- Recommendation:
  - hybrid gating is justified as a research direction because the two signals disagree materially and raw-loss alone is missing high-gain docs
  - the hybrid should be asymmetric and low-cost:
    - keep raw-loss as a cheap first-pass feature only
    - use the probe as the decisive signal for borderline or budgeted docs
    - do not let warmup loss alone force final adapt decisions until a stronger correlation appears on a broader fixture
  - the most promising current benefit thresholds are around the lower-middle part of the distribution, roughly `0.0017` to `0.0022`, because that is where the gate first becomes selective without collapsing into the harsh `p75` regime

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

## 2026-03-20 Selective TTT v1
- Added a minimal selective-TTT gate in `eval_val_ttt_lora(...)`.
- New flags:
  - `TTT_SELECTIVE_ENABLE`
  - `TTT_SURPRISE_THRESHOLD`
  - `TTT_SURPRISE_WARMUP_CHUNKS`
- When enabled:
  - each document collects a cheap average loss over the first warmup chunk(s)
  - only documents at or above the threshold continue into LoRA adaptation
  - document reset boundaries stay unchanged
- Default behavior remains unchanged when the flag is off.
