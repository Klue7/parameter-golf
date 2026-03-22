# Run Log

## 2026-03-20
- Cloned the official repo into `parameter-golf/`.
- Read:
  - `README.md`
  - `data/README.md`
  - `train_gpt.py`
  - selected `records/.../README.md` files
- Added repo-local guidance docs:
  - `AGENTS.md`
  - `LOCAL_SETUP.md`
  - `EXPERIMENT_PLAN.md`
- Seeded the notes directory:
  - `notes/findings.md`
  - `notes/run_log.md`
  - `notes/ideas.md`
- No model or training code changed.
- Moved the working repo to `/home/klue/dev/projects/parameter-golf` for WSL-native execution.
- Created `.venv` and installed:
  - `torch==2.7.1+cu128`
  - repo Python dependencies from `LOCAL_SETUP.md`
- Verified CUDA in the venv:
  - `torch.cuda.is_available() == True`
  - device: `NVIDIA GeForce RTX 5050 Laptop GPU`
- Downloaded the local dataset subset with:
  ```bash
  . .venv/bin/activate && python data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
  ```
- Tiny train-smoke command:
  ```bash
  . .venv/bin/activate && \
  RUN_ID=local_smoke_tiny \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  LOCAL_SMOKE_MODE=1 \
  ITERATIONS=5 \
  WARMUP_STEPS=0 \
  TRAIN_BATCH_TOKENS=8192 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=2048 \
  VAL_LOSS_EVERY=0 \
  MAX_WALLCLOCK_SECONDS=60 \
  NUM_LAYERS=4 \
  MODEL_DIM=256 \
  NUM_HEADS=4 \
  NUM_KV_HEADS=2 \
  MLP_MULT=2 \
  python train_gpt.py
  ```
- Tiny train-smoke observed result:
  - completed step 1
  - first compiled step took about `75.7s`
  - wallclock cap tripped immediately after step 1
  - peak memory: `99 MiB allocated`, `122 MiB reserved`
  - skipped final serialization / roundtrip / TTT via `LOCAL_SMOKE_MODE`
- Full-val eval-smoke command attempted first:
  ```bash
  . .venv/bin/activate && \
  RUN_ID=local_eval_smoke \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  LOCAL_SMOKE_MODE=1 \
  ITERATIONS=6 \
  WARMUP_STEPS=0 \
  TRAIN_BATCH_TOKENS=8192 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=2048 \
  VAL_LOSS_EVERY=2 \
  MAX_WALLCLOCK_SECONDS=90 \
  NUM_LAYERS=4 \
  MODEL_DIM=256 \
  NUM_HEADS=4 \
  NUM_KV_HEADS=2 \
  MLP_MULT=2 \
  python train_gpt.py
  ```
- Full-val eval-smoke observed result:
  - validation tried to score the full `fineweb_val_*` split
  - at this local batch shape, that was not a practical local dev loop
  - run was stopped cleanly without patching around the behavior
- Eval-smoke-subset command:
  ```bash
  . .venv/bin/activate && \
  RUN_ID=local_eval_smoke_subset \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  LOCAL_SMOKE_MODE=1 \
  LOCAL_VAL_MAX_SEQS=64 \
  ITERATIONS=6 \
  WARMUP_STEPS=0 \
  TRAIN_BATCH_TOKENS=8192 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=2048 \
  VAL_LOSS_EVERY=2 \
  MAX_WALLCLOCK_SECONDS=90 \
  NUM_LAYERS=4 \
  MODEL_DIM=256 \
  NUM_HEADS=4 \
  NUM_KV_HEADS=2 \
  MLP_MULT=2 \
  python train_gpt.py
  ```
- Eval-smoke-subset observed result:
  - validation capped to `16384` tokens, matching `64 * 256`
  - periodic eval logged at steps `0`, `2`, and `4`
  - run completed all `6` iterations
  - peak memory: `82 MiB allocated`, `106 MiB reserved`
  - skipped final serialization / roundtrip / TTT via `LOCAL_SMOKE_MODE`
- Sliding-eval A/B harness command:
  ```bash
  . .venv/bin/activate && \
  PYTHONPATH=. \
  RUN_ID=local_slide_eval_ablation \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  LOCAL_SMOKE_MODE=1 \
  LOCAL_VAL_MAX_SEQS=64 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=2048 \
  NUM_LAYERS=4 \
  MODEL_DIM=256 \
  NUM_HEADS=4 \
  NUM_KV_HEADS=2 \
  MLP_MULT=2 \
  EVAL_STRIDE=64 \
  EVAL_BATCH_SEQS=8 \
  python /tmp/sliding_eval_ablation.py
  ```
- Sliding-eval A/B observed result:
  - standard eval: `val_loss=6.9349`, `val_bpb=4.0571`, `runtime_s=0.648`
  - sliding eval: `val_loss=6.9352`, `val_bpb=4.0537`, `runtime_s=0.230`
  - delta: `val_loss +0.0003`, `val_bpb -0.0034`
  - sliding runtime ratio vs standard: `0.354x`
- FP16 export protection roundtrip command:
  ```bash
  cat <<'EOF' >/tmp/fp16_roundtrip_ablation.py
  import random

  import numpy as np
  import sentencepiece as spm
  import torch

  import train_gpt as tg

  args = tg.Hyperparameters()
  device = torch.device('cuda')
  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  torch.cuda.manual_seed_all(args.seed)

  sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
  base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = tg.build_sentencepiece_luts(sp, args.vocab_size, device)
  val_tokens = tg.load_validation_tokens(args.val_files, args.train_seq_len, args.local_val_max_seqs)

  def build_model():
      model = tg.GPT(
          vocab_size=args.vocab_size,
          num_layers=args.num_layers,
          model_dim=args.model_dim,
          num_heads=args.num_heads,
          num_kv_heads=args.num_kv_heads,
          mlp_mult=args.mlp_mult,
          tie_embeddings=args.tie_embeddings,
          tied_embed_init_std=args.tied_embed_init_std,
          logit_softcap=args.logit_softcap,
          rope_base=args.rope_base,
          qk_gain_init=args.qk_gain_init,
      ).to(device).bfloat16()
      for module in model.modules():
          if isinstance(module, tg.CastedLinear):
              module.float()
          if isinstance(module, tg.Rotary):
              module.inv_freq.data = module.inv_freq.data.float()
      tg.restore_low_dim_params_to_fp32(model)
      return model

  def eval_model(model):
      if 0 < args.eval_stride < args.train_seq_len:
          return tg.eval_val_sliding(
              args, model, 0, 1, device, val_tokens,
              base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
              stride=args.eval_stride, batch_seqs=args.eval_batch_seqs,
          )
      return tg.eval_val(
          args, model, 0, 1, device, 8, val_tokens,
          base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
      )

  model = build_model()
  pre_loss, pre_bpb = eval_model(model)
  quant_obj, quant_stats = tg.quantize_state_dict_int8(model.state_dict())
  roundtrip_model = build_model()
  roundtrip_model.load_state_dict(tg.dequantize_state_dict_int8(quant_obj), strict=True)
  post_loss, post_bpb = eval_model(roundtrip_model)

  print(
      f"keep_tok_emb_fp16:{int(tg.INT8_KEEP_TOK_EMB_FP16)} "
      f"tok_emb_passthrough:{'tok_emb.weight' in quant_obj['passthrough']} "
      f"payload_bytes:{quant_stats['int8_payload_bytes']}"
  )
  print(f"pre_quant val_loss:{pre_loss:.4f} val_bpb:{pre_bpb:.4f}")
  print(f"post_dequant val_loss:{post_loss:.4f} val_bpb:{post_bpb:.4f}")
  print(f"delta_loss:{post_loss - pre_loss:+.4f} delta_bpb:{post_bpb - pre_bpb:+.4f}")
  EOF
  for flag in 0 1; do
    . .venv/bin/activate && \
    PYTHONPATH=. \
    DATA_PATH=./data/datasets/fineweb10B_sp1024 \
    TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
    VOCAB_SIZE=1024 \
    LOCAL_SMOKE_MODE=1 \
    LOCAL_VAL_MAX_SEQS=64 \
    TRAIN_SEQ_LEN=256 \
    VAL_BATCH_SIZE=2048 \
    NUM_LAYERS=4 \
    MODEL_DIM=256 \
    NUM_HEADS=4 \
    NUM_KV_HEADS=2 \
    MLP_MULT=2 \
    EVAL_STRIDE=64 \
    EVAL_BATCH_SEQS=8 \
    INT8_KEEP_TOK_EMB_FP16=$flag \
    python /tmp/fp16_roundtrip_ablation.py
  done
  ```
- FP16 export protection roundtrip observed result:
  - baseline export (`INT8_KEEP_TOK_EMB_FP16=0`):
    - `tok_emb_passthrough=False`
    - `payload_bytes=2910272`
    - pre-quant: `val_loss=6.9352`, `val_bpb=4.0537`
    - post-dequant: `val_loss=6.9356`, `val_bpb=4.0539`
    - delta: `val_loss +0.0004`, `val_bpb +0.0003`
  - protected export (`INT8_KEEP_TOK_EMB_FP16=1`):
    - `tok_emb_passthrough=True`
    - `payload_bytes=3170368`
    - pre-quant: `val_loss=6.9352`, `val_bpb=4.0537`
    - post-dequant: `val_loss=6.9352`, `val_bpb=4.0537`
    - delta: effectively zero on this slice
- Quantization sensitivity sweep command:
  ```bash
  . .venv/bin/activate && \
  PYTHONPATH=. \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  LOCAL_SMOKE_MODE=1 \
  LOCAL_VAL_MAX_SEQS=64 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=2048 \
  NUM_LAYERS=4 \
  MODEL_DIM=256 \
  NUM_HEADS=4 \
  NUM_KV_HEADS=2 \
  MLP_MULT=2 \
  EVAL_STRIDE=64 \
  EVAL_BATCH_SEQS=8 \
  python scripts/local_quant_sensitivity.py
  ```
- Quantization sensitivity sweep observed result:
  - `tok_emb_fp16`
    - `payload_bytes=3170368`, `extra_bytes=260096`
    - pre `val_loss=6.9352`, `val_bpb=4.0537`
    - post `val_loss=6.9352`, `val_bpb=4.0537`
    - delta effectively zero
    - `preserved_bpb_vs_baseline=+0.0003`
    - `preserved_bpb_per_extra_byte=9.82e-10`
  - `tok_emb_plus_norm_bias_fp16`
    - identical to `tok_emb_fp16` on this slice
  - `baseline_current_export`
    - `payload_bytes=2910272`
    - pre `val_loss=6.9352`, `val_bpb=4.0537`
    - post `val_loss=6.9356`, `val_bpb=4.0539`
    - `delta_loss=+0.0004`, `delta_bpb=+0.0003`
  - `norm_bias_fp16`
    - identical to baseline on this slice
- Pilot-benefit gating in-memory smoke command:
  ```bash
  . .venv/bin/activate && \
  PYTHONPATH=. \
  python -u /tmp/pilot_benefit_inmemory.py
  ```
- Pilot-benefit gating in-memory smoke observed result:
  - always-on TTT: `val_loss=6.9365`, `val_bpb=10.0726`
  - raw-loss selective TTT: `val_loss=6.9365`, `val_bpb=10.0726`
  - pilot-benefit gated TTT: `val_loss=6.9365`, `val_bpb=10.0726`
  - pilot counters: `total=4`, `adapted=0`, `skipped=4`, `probe_positive=0`, `mean_probe_gain=0.0000`
- Real-doc fixture sweep command:
  ```bash
  . .venv/bin/activate && \
  PYTHONPATH=. \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=1024 \
  NUM_LAYERS=2 \
  MODEL_DIM=64 \
  NUM_HEADS=2 \
  NUM_KV_HEADS=1 \
  MLP_MULT=2 \
  TTT_LORA_RANK=4 \
  TTT_CHUNK_SIZE=256 \
  TTT_EVAL_SEQ_LEN=256 \
  FIXTURE_DOC_COUNT=6 \
  FIXTURE_MIN_DOC_TOKENS=384 \
  FIXTURE_MAX_DOC_TOKENS=1536 \
  TTT_SURPRISE_THRESHOLD=6.93 \
  TTT_SURPRISE_WARMUP_CHUNKS=1 \
  TTT_BENEFIT_PROBE_CHUNKS=1 \
  BENEFIT_GAIN_SWEEP=0.0,1e-4,5e-4,1e-3 \
  python -u scripts/local_ttt_real_doc_fixture.py
  ```
- Real-doc fixture sweep observed result:
  - fixture: shard `fineweb_val_000000.bin`, docs `(0, 523)`, `(1, 1259)`, `(5, 515)`, `(7, 408)`, `(11, 1183)`, `(13, 867)`, total tokens `4755`
  - always-on TTT:
    - `val_loss=6.9295`, `val_bpb=3.9346`
    - `total_docs=6`, `adapted_docs=6`, `skipped_docs=0`
  - raw-loss selective TTT:
    - `val_loss=6.9295`, `val_bpb=3.9346`
    - `total_docs=6`, `adapted_docs=0`, `skipped_docs=6`
  - pilot-benefit gain `0.0`:
    - `val_loss=6.9298`, `val_bpb=3.9348`
    - `total_docs=6`, `adapted_docs=6`, `skipped_docs=0`
    - `probe_positive_docs=6`, `mean_probe_gain=0.0025`
  - pilot-benefit gain `1e-4`:
    - same as gain `0.0`
  - pilot-benefit gain `5e-4`:
    - same as gain `0.0`
  - pilot-benefit gain `1e-3`:
    - same as gain `0.0`
- Broadened real-doc gain-distribution sweep command:
  ```bash
  . .venv/bin/activate && \
  PYTHONPATH=. \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=1024 \
  NUM_LAYERS=2 \
  MODEL_DIM=64 \
  NUM_HEADS=2 \
  NUM_KV_HEADS=1 \
  MLP_MULT=2 \
  TTT_LORA_RANK=4 \
  TTT_CHUNK_SIZE=256 \
  TTT_EVAL_SEQ_LEN=256 \
  TTT_SURPRISE_THRESHOLD=6.93 \
  TTT_SURPRISE_WARMUP_CHUNKS=1 \
  TTT_BENEFIT_PROBE_CHUNKS=1 \
  python -u scripts/local_ttt_real_doc_fixture.py | tee logs/local_ttt_real_doc_fixture.txt
  ```
- Broadened real-doc gain-distribution sweep observed result:
  - fixture:
    - local shard count: `1`
    - sampled `12` docs across short, medium, and long buckets from `fineweb_val_000000.bin`
    - total tokens: `9554`
  - gain distribution:
    - per-doc gains: `0.007345`, `0.005808`, `0.000555`, `0.000903`, `0.003368`, `0.001942`, `0.004407`, `0.001240`, `0.000649`, `0.000751`, `0.000234`, `0.000395`
    - `min=0.000234`, `p25=0.000626`, `median=0.001071`, `p75=0.003628`, `max=0.007345`, `mean=0.002300`
  - always-on TTT:
    - `val_loss=6.9276`, `val_bpb=4.0044`
    - `total_docs=12`, `adapted_docs=12`, `skipped_docs=0`
  - raw-loss selective TTT:
    - `val_loss=6.9268`, `val_bpb=4.0039`
    - `total_docs=12`, `adapted_docs=0`, `skipped_docs=12`
  - pilot-benefit `p25` threshold `0.000626`:
    - `val_loss=6.9278`, `val_bpb=4.0045`
    - `total_docs=12`, `adapted_docs=12`, `skipped_docs=0`
    - `probe_positive_docs=12`, `mean_probe_gain=0.003453`
  - pilot-benefit `median` threshold `0.001071`:
    - `val_loss=6.9286`, `val_bpb=4.0050`
    - `total_docs=12`, `adapted_docs=8`, `skipped_docs=4`
    - `probe_positive_docs=12`, `mean_probe_gain=0.002757`
  - pilot-benefit `p75` threshold `0.003628`:
    - `val_loss=6.9312`, `val_bpb=4.0065`
    - `total_docs=12`, `adapted_docs=2`, `skipped_docs=10`
    - `probe_positive_docs=12`, `mean_probe_gain=0.003008`
- Warmup-loss vs probe-gain analysis command:
  ```bash
  . .venv/bin/activate && \
  PYTHONPATH=. \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=1024 \
  NUM_LAYERS=2 \
  MODEL_DIM=64 \
  NUM_HEADS=2 \
  NUM_KV_HEADS=1 \
  MLP_MULT=2 \
  TTT_LORA_RANK=4 \
  TTT_CHUNK_SIZE=256 \
  TTT_EVAL_SEQ_LEN=256 \
  TTT_SURPRISE_THRESHOLD=6.93 \
  TTT_SURPRISE_WARMUP_CHUNKS=1 \
  TTT_BENEFIT_PROBE_CHUNKS=1 \
  python -u scripts/local_ttt_real_doc_fixture.py | tee logs/local_ttt_real_doc_fixture.txt
  ```
- Warmup-loss vs probe-gain analysis observed result:
  - paired-weight fixture:
    - reused one base model snapshot across all cases
    - sampled `12` docs across short, medium, and long buckets from `fineweb_val_000000.bin`
    - total tokens: `9554`
  - always-on TTT:
    - `val_loss=6.9281`, `val_bpb=4.0047`
    - `total_docs=12`, `adapted_docs=12`, `skipped_docs=0`
  - raw-loss selective TTT:
    - `val_loss=6.9267`, `val_bpb=4.0038`
    - `total_docs=12`, `adapted_docs=0`, `skipped_docs=12`
  - warmup-loss summary:
    - `min=6.920223`, `median=6.932656`, `max=6.939462`, `mean=6.931870`
  - probe-gain summary:
    - `min=0.000767`, `p25=0.001706`, `median=0.002220`, `p75=0.003872`, `max=0.009502`, `mean=0.003297`
    - `correlation_with_warmup_loss=-0.055042`
  - disagreement counts:
    - `p25`: `4`
    - `median`: `5`
    - `p75`: `8`
  - pilot-benefit `p25` threshold `0.001706`:
    - `val_loss=6.9286`, `val_bpb=4.0050`
    - `total_docs=12`, `adapted_docs=9`, `skipped_docs=3`
  - pilot-benefit `median` threshold `0.002220`:
    - `val_loss=6.9310`, `val_bpb=4.0064`
    - `total_docs=12`, `adapted_docs=6`, `skipped_docs=6`
  - pilot-benefit `p75` threshold `0.003872`:
    - `val_loss=6.9317`, `val_bpb=4.0067`
    - `total_docs=12`, `adapted_docs=4`, `skipped_docs=8`
- Length-amortized benefit-gate sweep command:
  ```bash
  . .venv/bin/activate && \
  PYTHONPATH=. \
  DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  VOCAB_SIZE=1024 \
  TRAIN_SEQ_LEN=256 \
  VAL_BATCH_SIZE=1024 \
  NUM_LAYERS=2 \
  MODEL_DIM=64 \
  NUM_HEADS=2 \
  NUM_KV_HEADS=1 \
  MLP_MULT=2 \
  TTT_LORA_RANK=4 \
  TTT_CHUNK_SIZE=256 \
  TTT_EVAL_SEQ_LEN=256 \
  TTT_SURPRISE_THRESHOLD=6.93 \
  TTT_SURPRISE_WARMUP_CHUNKS=1 \
  TTT_BENEFIT_PROBE_CHUNKS=1 \
  BENEFIT_GAIN_SWEEP=0.0017,0.0020,0.0022 \
  BENEFIT_MIN_REMAINING_SWEEP=2,3 \
  python -u scripts/local_ttt_real_doc_fixture.py | tee logs/local_ttt_real_doc_fixture.txt
  ```
- Length-amortized benefit-gate sweep observed result:
  - controls:
    - always-on TTT:
      - `val_loss=6.9281`, `val_bpb=4.0047`
      - `adapted_docs=12`, `skipped_docs=0`
    - raw-loss selective TTT:
      - `val_loss=6.9267`, `val_bpb=4.0038`
      - `adapted_docs=0`, `skipped_docs=12`
  - length-aware cases:
    - remaining cutoff `2`, gain `0.0017`:
      - `probed_docs=8`, `adapted_docs=5`, `skipped_docs=7`
      - `val_loss=6.9289`, `val_bpb=4.0051`
    - remaining cutoff `2`, gain `0.0020`:
      - `probed_docs=8`, `adapted_docs=4`, `skipped_docs=8`
      - `val_loss=6.9298`, `val_bpb=4.0056`
    - remaining cutoff `2`, gain `0.0022`:
      - `probed_docs=8`, `adapted_docs=5`, `skipped_docs=7`
      - `val_loss=6.9294`, `val_bpb=4.0054`
    - remaining cutoff `3`, gain `0.0017`:
      - `probed_docs=5`, `adapted_docs=3`, `skipped_docs=9`
      - `val_loss=6.9283`, `val_bpb=4.0048`
    - remaining cutoff `3`, gain `0.0020`:
      - `probed_docs=5`, `adapted_docs=4`, `skipped_docs=8`
      - `val_loss=6.9275`, `val_bpb=4.0043`
    - remaining cutoff `3`, gain `0.0022`:
      - `probed_docs=5`, `adapted_docs=2`, `skipped_docs=10`
      - `val_loss=6.9301`, `val_bpb=4.0058`
## 2026-03-22 Local Quant Sensitivity Refresh

Command:
```bash
. .venv/bin/activate && \
PYTHONPATH=. \
DATA_PATH=./data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
LOCAL_SMOKE_MODE=1 \
LOCAL_VAL_MAX_SEQS=64 \
TRAIN_SEQ_LEN=256 \
VAL_BATCH_SIZE=2048 \
NUM_LAYERS=4 \
MODEL_DIM=256 \
NUM_HEADS=4 \
NUM_KV_HEADS=2 \
MLP_MULT=2 \
EVAL_STRIDE=64 \
EVAL_BATCH_SEQS=8 \
QUANT_SENSITIVITY_OUTPUT_JSON=logs/local_quant_sensitivity_refresh.json \
python scripts/local_quant_sensitivity.py | tee logs/local_quant_sensitivity_refresh.txt
```

Purpose:
- reconfirm `tok_emb` FP16 preservation on the current branch
- test one additional narrow untied late-stage matrix: the last block `mlp.proj.weight`
- keep the export microstudy small and interpretable

Result:
```text
case:tok_emb_fp16 payload_bytes:3170368 extra_bytes:260096 pre_loss:6.9352 pre_bpb:4.0537 post_loss:6.9352 post_bpb:4.0537 delta_loss:-0.0000 delta_bpb:-0.0000 preserved_bpb_vs_baseline:+0.0003 preserved_bpb_per_extra_byte:0.000000000982 tok_emb_passthrough:True extra_patterns:
case:tok_emb_plus_late_mlp_proj_fp16 payload_bytes:3300928 extra_bytes:390656 pre_loss:6.9352 pre_bpb:4.0537 post_loss:6.9352 post_bpb:4.0537 delta_loss:-0.0000 delta_bpb:-0.0000 preserved_bpb_vs_baseline:+0.0003 preserved_bpb_per_extra_byte:0.000000000654 tok_emb_passthrough:True extra_patterns:blocks.3.mlp.proj.weight
case:baseline_current_export payload_bytes:2910272 extra_bytes:0 pre_loss:6.9352 pre_bpb:4.0537 post_loss:6.9356 post_bpb:4.0539 delta_loss:+0.0004 delta_bpb:+0.0003 preserved_bpb_vs_baseline:+0.0000 preserved_bpb_per_extra_byte:0.000000000000 tok_emb_passthrough:False extra_patterns:
case:late_mlp_proj_fp16 payload_bytes:3040832 extra_bytes:130560 pre_loss:6.9352 pre_bpb:4.0537 post_loss:6.9356 post_bpb:4.0539 delta_loss:+0.0004 delta_bpb:+0.0003 preserved_bpb_vs_baseline:+0.0000 preserved_bpb_per_extra_byte:0.000000000000 tok_emb_passthrough:False extra_patterns:blocks.3.mlp.proj.weight
```
