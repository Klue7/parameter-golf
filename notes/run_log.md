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
