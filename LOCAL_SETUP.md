# LOCAL_SETUP.md

## Goal
Set up a WSL-native local smoke-test environment for the official `parameter-golf` repo on Windows 11 with an NVIDIA GPU.

## Current Repo Notes
- First scan pinned to repo commit `b774930`.
- Current inspected host: Ubuntu 24.04.3 LTS, WSL2 kernel `6.6.87.2-microsoft-standard-WSL2`, Python `3.12.3`.
- GPU visibility confirmed with `nvidia-smi` on `NVIDIA GeForce RTX 5050 Laptop GPU`.

## Recommended Path
Work from a Linux filesystem path, not `/mnt/c/...`, for better `torch.compile`, file IO, and training stability.

Fresh clone:

```bash
mkdir -p /home/$USER/dev/projects
cd /home/$USER/dev/projects
git clone https://github.com/openai/parameter-golf.git
cd parameter-golf
```

Copy the already-cloned Windows-side repo into WSL:

```bash
mkdir -p /home/$USER/dev/projects
rsync -a --delete \
  --exclude '.venv' \
  --exclude '__pycache__' \
  "/mnt/c/Users/rikus/OneDrive/Desktop/OpenAI - Golf Parameter Challenge/parameter-golf/" \
  "/home/$USER/dev/projects/parameter-golf/"
cd /home/$USER/dev/projects/parameter-golf
```

## 1. Windows-side prerequisites
Run these from PowerShell on Windows:

```powershell
wsl --install
wsl --update
```

Install the latest NVIDIA Windows driver for WSL2 support. Do not install a Linux NVIDIA driver inside WSL.

## 2. Ubuntu packages

```bash
sudo apt update
sudo apt install -y \
  build-essential \
  git \
  python3 \
  python3-dev \
  python3-pip \
  python3-venv \
  rsync \
  unzip
```

## 3. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
```

## 4. Install PyTorch with CUDA
The `2.7.1` `cu128` wheel is a reasonable first try on this machine, but treat it as provisional. If it fails, use the current official PyTorch local-install selector command instead.

```bash
python -m pip install \
  torch==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
```

## 5. Install repo dependencies

```bash
python -m pip install \
  numpy \
  tqdm \
  huggingface-hub \
  kernels \
  setuptools \
  typing-extensions==4.15.0 \
  datasets \
  tiktoken \
  sentencepiece
```

## 6. Verify CUDA from Python

```bash
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
PY
```

## 7. Syntax smoke check

```bash
python -m py_compile train_gpt.py train_gpt_mlx.py
python -m py_compile data/cached_challenge_fineweb.py data/download_hf_docs_and_tokenize.py
```

## 8. Download minimal dataset

```bash
python data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
```

This creates:
- `./data/datasets/fineweb10B_sp1024/`
- `./data/tokenizers/fineweb_1024_bpe.model`

Fallback if the pin above fails:

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

## 9. Single-GPU local smoke run
Use `LOCAL_SMOKE_MODE=1` to skip the end-stage validation and export paths that are not needed to prove local training correctness on a laptop:

```bash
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

Expected outputs:
- logs in `./logs/`
- training-step logs
- peak memory summary
- `local_smoke_mode: skipping final serialization, int8 roundtrip eval, and TTT eval`

If this still OOMs, retry with:

```bash
RUN_ID=local_smoke_tiny_oom_retry \
DATA_PATH=./data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
LOCAL_SMOKE_MODE=1 \
ITERATIONS=5 \
WARMUP_STEPS=0 \
TRAIN_BATCH_TOKENS=4096 \
TRAIN_SEQ_LEN=256 \
VAL_BATCH_SIZE=1024 \
VAL_LOSS_EVERY=0 \
MAX_WALLCLOCK_SECONDS=60 \
NUM_LAYERS=4 \
MODEL_DIM=192 \
NUM_HEADS=4 \
NUM_KV_HEADS=2 \
MLP_MULT=2 \
python train_gpt.py
```

## 10. Tiny eval-smoke on a validation subset
When `LOCAL_SMOKE_MODE=1` and `LOCAL_VAL_MAX_SEQS>0`, validation is capped to the first `LOCAL_VAL_MAX_SEQS` sequences, which means exactly `LOCAL_VAL_MAX_SEQS * TRAIN_SEQ_LEN + 1` validation tokens. This only changes local smoke behavior and does not affect training data or normal challenge evaluation.

```bash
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

If this is still slower than you want, drop `LOCAL_VAL_MAX_SEQS=32`.

## Known local blockers
- The scanned machine did not have `pip` installed in the system Python before setup.
- The scanned machine did not yet have `torch`, `numpy`, `sentencepiece`, `datasets`, `huggingface_hub`, or `tqdm` installed.
- Running from `/mnt/c/...` is acceptable for inspection, but not ideal for `torch.compile`, file IO, or longer training loops.

## References
- Microsoft CUDA on WSL: <https://learn.microsoft.com/windows/ai/directml/gpu-cuda-in-wsl>
- NVIDIA CUDA on WSL user guide: <https://docs.nvidia.com/cuda/wsl-user-guide/index.html>
- PyTorch local install guide: <https://pytorch.org/get-started/locally/>
- PyTorch versioned wheel commands: <https://pytorch.org/get-started/previous-versions/>
