import contextlib
import io
import os
import random
import re
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

import train_gpt as tg


SELECTIVE_RE = re.compile(r"ttt_selective_docs total:(\d+) adapted:(\d+) skipped:(\d+)")
BENEFIT_RE = re.compile(
    r"ttt_benefit_gate_docs total:(\d+) adapted:(\d+) skipped:(\d+) "
    r"probe_positive:(\d+) mean_probe_gain:([0-9eE+\-.]+)"
)


def build_model(args, device: torch.device) -> tg.GPT:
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


def load_real_doc_fixture(
    shard_path: Path,
    min_doc_tokens: int,
    max_doc_tokens: int,
    doc_count: int,
) -> tuple[torch.Tensor, list[tuple[int, int]], list[tuple[int, int]]]:
    shard_tokens = tg.load_data_shard(shard_path).to(dtype=torch.int64)
    source_docs = tg._find_docs(shard_tokens, include_next_bos=False)
    selected: list[tuple[int, int]] = []
    selected_ix: list[int] = []
    for idx, (start, doc_len) in enumerate(source_docs):
        if min_doc_tokens <= doc_len <= max_doc_tokens:
            selected.append((start, doc_len))
            selected_ix.append(idx)
            if len(selected) >= doc_count:
                break
    if len(selected) < doc_count:
        raise RuntimeError(
            f"Only found {len(selected)} docs in {shard_path} matching "
            f"{min_doc_tokens}<={max_doc_tokens} across requested {doc_count}"
        )
    fixture_tokens = torch.cat([shard_tokens[start:start + doc_len] for start, doc_len in selected]).contiguous()
    fixture_docs = tg._find_docs(fixture_tokens)
    if len(fixture_docs) != len(selected):
        raise RuntimeError(f"Expected {len(selected)} docs after concatenation, got {len(fixture_docs)}")
    return fixture_tokens, fixture_docs, list(zip(selected_ix, [doc_len for _, doc_len in selected], strict=True))


def run_case(
    name: str,
    mode: str,
    env_updates: dict[str, str],
    fixture_tokens: torch.Tensor,
    fixture_docs: list[tuple[int, int]],
    base_bytes_lut: torch.Tensor,
    has_leading_space_lut: torch.Tensor,
    is_boundary_token_lut: torch.Tensor,
) -> dict[str, object]:
    saved = {
        key: os.environ.get(key)
        for key in (
            "TTT_SELECTIVE_ENABLE",
            "TTT_SURPRISE_THRESHOLD",
            "TTT_SURPRISE_WARMUP_CHUNKS",
            "TTT_BENEFIT_GATE_ENABLE",
            "TTT_BENEFIT_PROBE_CHUNKS",
            "TTT_BENEFIT_MIN_GAIN",
        )
    }
    try:
        for key in saved:
            os.environ.pop(key, None)
        os.environ.update(env_updates)

        args = tg.Hyperparameters()
        device = torch.device("cuda")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        model = build_model(args, device)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if mode == "benefit":
                val_loss, val_bpb = tg._eval_val_ttt_lora_benefit_gate(
                    args,
                    model,
                    0,
                    1,
                    device,
                    fixture_tokens,
                    fixture_docs,
                    base_bytes_lut,
                    has_leading_space_lut,
                    is_boundary_token_lut,
                )
            else:
                val_loss, val_bpb = tg._eval_val_ttt_lora_standard(
                    args,
                    model,
                    0,
                    1,
                    device,
                    fixture_tokens,
                    fixture_docs,
                    base_bytes_lut,
                    has_leading_space_lut,
                    is_boundary_token_lut,
                )
        captured = buf.getvalue().strip()
        total_docs = len(fixture_docs)
        adapted_docs = total_docs if mode == "standard" and env_updates.get("TTT_SELECTIVE_ENABLE", "0") == "0" else 0
        skipped_docs = 0 if adapted_docs == total_docs else total_docs
        probe_positive_docs = 0
        mean_probe_gain = 0.0
        if captured:
            selective_match = SELECTIVE_RE.search(captured)
            benefit_match = BENEFIT_RE.search(captured)
            if selective_match:
                total_docs, adapted_docs, skipped_docs = (int(v) for v in selective_match.groups())
            elif benefit_match:
                total_docs = int(benefit_match.group(1))
                adapted_docs = int(benefit_match.group(2))
                skipped_docs = int(benefit_match.group(3))
                probe_positive_docs = int(benefit_match.group(4))
                mean_probe_gain = float(benefit_match.group(5))
        return {
            "case": name,
            "mode": mode,
            "gain_threshold": env_updates.get("TTT_BENEFIT_MIN_GAIN", "-"),
            "val_loss": float(val_loss),
            "val_bpb": float(val_bpb),
            "total_docs": total_docs,
            "adapted_docs": adapted_docs,
            "skipped_docs": skipped_docs,
            "probe_positive_docs": probe_positive_docs,
            "mean_probe_gain": mean_probe_gain,
        }
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> None:
    data_path = Path(os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024"))
    shard_name = os.environ.get("REAL_DOC_FIXTURE_SHARD", "fineweb_val_000000.bin")
    shard_path = data_path / shard_name
    min_doc_tokens = int(os.environ.get("FIXTURE_MIN_DOC_TOKENS", "384"))
    max_doc_tokens = int(os.environ.get("FIXTURE_MAX_DOC_TOKENS", "1536"))
    doc_count = int(os.environ.get("FIXTURE_DOC_COUNT", "6"))
    raw_threshold = os.environ.get("TTT_SURPRISE_THRESHOLD", "6.93")
    raw_warmup = os.environ.get("TTT_SURPRISE_WARMUP_CHUNKS", "1")
    benefit_probe_chunks = os.environ.get("TTT_BENEFIT_PROBE_CHUNKS", "1")
    gain_values = [value.strip() for value in os.environ.get("BENEFIT_GAIN_SWEEP", "0.0,1e-4,5e-4,1e-3").split(",") if value.strip()]

    fixture_tokens, fixture_docs, selected = load_real_doc_fixture(
        shard_path,
        min_doc_tokens=min_doc_tokens,
        max_doc_tokens=max_doc_tokens,
        doc_count=doc_count,
    )

    args = tg.Hyperparameters()
    device = torch.device("cuda")
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = tg.build_sentencepiece_luts(sp, args.vocab_size, device)

    print(
        f"fixture shard:{shard_path} doc_count:{len(fixture_docs)} "
        f"selected:{selected} total_tokens:{int(fixture_tokens.numel())}"
    )

    cases: list[tuple[str, str, dict[str, str]]] = [
        (
            "always_on_ttt",
            "standard",
            {
                "TTT_SELECTIVE_ENABLE": "0",
                "TTT_BENEFIT_GATE_ENABLE": "0",
            },
        ),
        (
            "raw_loss_selective_ttt",
            "standard",
            {
                "TTT_SELECTIVE_ENABLE": "1",
                "TTT_SURPRISE_THRESHOLD": raw_threshold,
                "TTT_SURPRISE_WARMUP_CHUNKS": raw_warmup,
                "TTT_BENEFIT_GATE_ENABLE": "0",
            },
        ),
    ]
    for gain in gain_values:
        cases.append(
            (
                f"pilot_benefit_gain_{gain}",
                "benefit",
                {
                    "TTT_SELECTIVE_ENABLE": "0",
                    "TTT_BENEFIT_GATE_ENABLE": "1",
                    "TTT_BENEFIT_PROBE_CHUNKS": benefit_probe_chunks,
                    "TTT_BENEFIT_MIN_GAIN": gain,
                },
            )
        )

    for name, mode, env_updates in cases:
        result = run_case(
            name,
            mode,
            env_updates,
            fixture_tokens,
            fixture_docs,
            base_bytes_lut,
            has_leading_space_lut,
            is_boundary_token_lut,
        )
        print(
            "case:{case} mode:{mode} gain_threshold:{gain_threshold} "
            "val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
            "total_docs:{total_docs} adapted_docs:{adapted_docs} skipped_docs:{skipped_docs} "
            "probe_positive_docs:{probe_positive_docs} mean_probe_gain:{mean_probe_gain:.4f}".format(**result)
        )


if __name__ == "__main__":
    main()
