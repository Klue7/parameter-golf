import json
import importlib
import os
import random
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch


def build_cases(args) -> list[tuple[str, dict[str, str]]]:
    last_block_mlp_proj = f"blocks.{args.num_layers - 1}.mlp.proj.weight"
    return [
        ("baseline_current_export", {}),
        ("tok_emb_fp16", {"INT8_KEEP_TOK_EMB_FP16": "1"}),
        ("late_mlp_proj_fp16", {"INT8_EXTRA_KEEP_FLOAT_PATTERNS": last_block_mlp_proj}),
        (
            "tok_emb_plus_late_mlp_proj_fp16",
            {
                "INT8_KEEP_TOK_EMB_FP16": "1",
                "INT8_EXTRA_KEEP_FLOAT_PATTERNS": last_block_mlp_proj,
            },
        ),
    ]


def build_model(tg, args, device: torch.device):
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


def eval_model(tg, args, model, device: torch.device, val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut):
    if 0 < args.eval_stride < args.train_seq_len:
        return tg.eval_val_sliding(
            args,
            model,
            0,
            1,
            device,
            val_tokens,
            base_bytes_lut,
            has_leading_space_lut,
            is_boundary_token_lut,
            stride=args.eval_stride,
            batch_seqs=args.eval_batch_seqs,
        )
    return tg.eval_val(
        args,
        model,
        0,
        1,
        device,
        8,
        val_tokens,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    )


def run_case(case_name: str, env_updates: dict[str, str]) -> dict[str, object]:
    saved = {
        key: os.environ.get(key)
        for key in ("INT8_KEEP_TOK_EMB_FP16", "INT8_EXTRA_KEEP_FLOAT_PATTERNS")
    }
    try:
        for key in saved:
            os.environ.pop(key, None)
        os.environ.update(env_updates)

        import train_gpt as tg

        tg = importlib.reload(tg)
        args = tg.Hyperparameters()
        device = torch.device("cuda")

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
        base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = tg.build_sentencepiece_luts(sp, args.vocab_size, device)
        val_tokens = tg.load_validation_tokens(args.val_files, args.train_seq_len, args.local_val_max_seqs)

        model = build_model(tg, args, device)
        pre_loss, pre_bpb = eval_model(
            tg, args, model, device, val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut
        )
        quant_obj, quant_stats = tg.quantize_state_dict_int8(model.state_dict())

        roundtrip_model = build_model(tg, args, device)
        roundtrip_model.load_state_dict(tg.dequantize_state_dict_int8(quant_obj), strict=True)
        post_loss, post_bpb = eval_model(
            tg, args, roundtrip_model, device, val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut
        )

        return {
            "case": case_name,
            "env": dict(env_updates),
            "payload_bytes": int(quant_stats["int8_payload_bytes"]),
            "pre_loss": float(pre_loss),
            "pre_bpb": float(pre_bpb),
            "post_loss": float(post_loss),
            "post_bpb": float(post_bpb),
            "delta_loss": float(post_loss - pre_loss),
            "delta_bpb": float(post_bpb - pre_bpb),
            "tok_emb_passthrough": bool("tok_emb.weight" in quant_obj["passthrough"]),
            "extra_patterns": ",".join(tg.INT8_EXTRA_KEEP_FLOAT_PATTERNS),
        }
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> None:
    import train_gpt as tg

    args = tg.Hyperparameters()
    results = [run_case(name, env_updates) for name, env_updates in build_cases(args)]
    baseline = results[0]
    ranked = []
    for result in results:
        extra_bytes = int(result["payload_bytes"]) - int(baseline["payload_bytes"])
        preserved_bpb = float(baseline["delta_bpb"]) - float(result["delta_bpb"])
        preserved_per_extra_byte = preserved_bpb / extra_bytes if extra_bytes > 0 else 0.0
        result["extra_bytes"] = extra_bytes
        result["preserved_bpb_vs_baseline"] = preserved_bpb
        result["preserved_bpb_per_extra_byte"] = preserved_per_extra_byte
        ranked.append(result)

    ranked.sort(key=lambda row: row["preserved_bpb_per_extra_byte"], reverse=True)

    output_path = os.environ.get("QUANT_SENSITIVITY_OUTPUT_JSON", "")
    if output_path:
        Path(output_path).write_text(json.dumps(ranked, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for row in ranked:
        print(
            "case:{case} payload_bytes:{payload_bytes} extra_bytes:{extra_bytes} "
            "pre_loss:{pre_loss:.4f} pre_bpb:{pre_bpb:.4f} post_loss:{post_loss:.4f} post_bpb:{post_bpb:.4f} "
            "delta_loss:{delta_loss:+.4f} delta_bpb:{delta_bpb:+.4f} "
            "preserved_bpb_vs_baseline:{preserved_bpb_vs_baseline:+.4f} "
            "preserved_bpb_per_extra_byte:{preserved_bpb_per_extra_byte:.12f} "
            "tok_emb_passthrough:{tok_emb_passthrough} extra_patterns:{extra_patterns}".format(**row)
        )


if __name__ == "__main__":
    main()
