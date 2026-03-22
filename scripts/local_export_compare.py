#!/usr/bin/env python3
import csv
import importlib
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FORMATS = ("torchsave_zlib", "compact_v1", "compact_v2")
REPEATS = int(os.environ.get("EXPORT_COMPARE_REPEATS", "3"))
TEST_CORRUPTION = bool(int(os.environ.get("EXPORT_COMPARE_TEST_CORRUPTION", "1")))
FIXTURE_TIER = os.environ.get("EXPORT_COMPARE_TIER", "standard")

TIER_DEFAULTS = {
    "tiny": {
        "LOCAL_VAL_MAX_SEQS": "16",
        "TRAIN_SEQ_LEN": "128",
        "VAL_BATCH_SIZE": "1024",
        "NUM_LAYERS": "2",
        "MODEL_DIM": "128",
        "NUM_HEADS": "2",
        "NUM_KV_HEADS": "1",
        "MLP_MULT": "2",
        "EVAL_STRIDE": "32",
        "EVAL_BATCH_SEQS": "4",
    },
    "standard": {
        "LOCAL_VAL_MAX_SEQS": "64",
        "TRAIN_SEQ_LEN": "256",
        "VAL_BATCH_SIZE": "2048",
        "NUM_LAYERS": "4",
        "MODEL_DIM": "256",
        "NUM_HEADS": "4",
        "NUM_KV_HEADS": "2",
        "MLP_MULT": "2",
        "EVAL_STRIDE": "64",
        "EVAL_BATCH_SEQS": "8",
    },
    "stress": {
        "LOCAL_VAL_MAX_SEQS": "128",
        "TRAIN_SEQ_LEN": "256",
        "VAL_BATCH_SIZE": "4096",
        "NUM_LAYERS": "6",
        "MODEL_DIM": "256",
        "NUM_HEADS": "4",
        "NUM_KV_HEADS": "2",
        "MLP_MULT": "2",
        "EVAL_STRIDE": "64",
        "EVAL_BATCH_SEQS": "8",
    },
}


def git_value(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return ""


def apply_fixture_tier() -> None:
    defaults = TIER_DEFAULTS.get(FIXTURE_TIER)
    if defaults is None:
        raise ValueError(f"Unknown EXPORT_COMPARE_TIER: {FIXTURE_TIER}")
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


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


def quant_state_equivalence(a: dict[str, object], b: dict[str, object]) -> dict[str, bool]:
    names_match = True
    count_match = True
    shape_match = True
    exact_match = True
    passthrough_exact = True
    for group in ("quantized", "scales", "passthrough"):
        a_names = sorted(a[group].keys())
        b_names = sorted(b[group].keys())
        if a_names != b_names:
            names_match = False
        if len(a_names) != len(b_names):
            count_match = False
        for name in set(a_names) & set(b_names):
            if tuple(a[group][name].shape) != tuple(b[group][name].shape):
                shape_match = False
            if not torch.equal(a[group][name], b[group][name]):
                exact_match = False
                if group == "passthrough":
                    passthrough_exact = False
    return {
        "tensor_name_match": names_match,
        "tensor_count_match": count_match,
        "tensor_shape_match": shape_match,
        "stored_tensor_exact_match": exact_match,
        "passthrough_exact_match": passthrough_exact,
    }


def run_case(serializer_format: str, repeat_idx: int) -> dict[str, object]:
    saved = {key: os.environ.get(key) for key in ("INT8_SERIALIZER_FORMAT", "INT8_KEEP_TOK_EMB_FP16")}
    try:
        os.environ["INT8_SERIALIZER_FORMAT"] = serializer_format
        os.environ["INT8_KEEP_TOK_EMB_FP16"] = "1"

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
        storage_stats = tg.quant_state_storage_stats(quant_obj)

        t0 = time.perf_counter()
        blob, serializer_stats = tg.serialize_quant_state(quant_obj, serializer_format=serializer_format)
        save_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        quant_state = tg.deserialize_quant_state(blob)
        load_time_s = time.perf_counter() - t1
        blob_again, _ = tg.serialize_quant_state(quant_obj, serializer_format=serializer_format)
        determinism_ok = blob == blob_again
        equivalence = quant_state_equivalence(quant_obj, quant_state)

        corruption_ok = None
        corruption_error = ""
        if TEST_CORRUPTION and len(blob) > 8:
            try:
                tg.deserialize_quant_state(blob[:-8])
                corruption_ok = False
                corruption_error = "truncated blob unexpectedly loaded"
            except Exception as exc:
                corruption_ok = True
                corruption_error = type(exc).__name__

        roundtrip_model = build_model(tg, args, device)
        roundtrip_model.load_state_dict(tg.dequantize_state_dict_int8(quant_state), strict=True)
        post_loss, post_bpb = eval_model(
            tg, args, roundtrip_model, device, val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut
        )

        return {
            "run_id": f"local_export_compare_r{repeat_idx}_{serializer_format}",
            "repeat_idx": repeat_idx,
            "branch": git_value(["rev-parse", "--abbrev-ref", "HEAD"]),
            "commit_sha": git_value(["rev-parse", "HEAD"]),
            "hostname": socket.gethostname(),
            "status": "completed",
            "serializer_format": serializer_format,
            "fixture_tier": FIXTURE_TIER,
            "artifact_bytes": len(blob),
            "save_time_s": save_time_s,
            "load_time_s": load_time_s,
            "pre_loss": float(pre_loss),
            "pre_bpb": float(pre_bpb),
            "post_loss": float(post_loss),
            "post_bpb": float(post_bpb),
            "delta_loss": float(post_loss - pre_loss),
            "delta_bpb": float(post_bpb - pre_bpb),
            "payload_bytes": int(quant_stats["int8_payload_bytes"]),
            "quantized_bytes": int(storage_stats["quantized_bytes"]),
            "scales_bytes": int(storage_stats["scales_bytes"]),
            "passthrough_bytes": int(storage_stats["passthrough_bytes"]),
            "raw_container_bytes": int(serializer_stats["raw_container_bytes"]),
            "header_bytes": int(serializer_stats["header_bytes"]),
            "determinism_ok": determinism_ok,
            "corruption_ok": corruption_ok,
            "corruption_error": corruption_error,
            **equivalence,
        }
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> None:
    apply_fixture_tier()
    results = [
        run_case(serializer_format, repeat_idx)
        for repeat_idx in range(REPEATS)
        for serializer_format in FORMATS
    ]
    baseline_by_repeat = {
        row["repeat_idx"]: row for row in results if row["serializer_format"] == FORMATS[0]
    }
    for row in results:
        baseline = baseline_by_repeat[row["repeat_idx"]]
        row["artifact_delta_vs_baseline"] = int(row["artifact_bytes"]) - int(baseline["artifact_bytes"])
        row["post_bpb_delta_vs_baseline"] = float(row["post_bpb"]) - float(baseline["post_bpb"])

    log_path = Path(os.environ.get("EXPORT_COMPARE_LOG_TXT", "logs/local_export_compare.txt"))
    json_path = Path(os.environ.get("EXPORT_COMPARE_OUTPUT_JSON", "logs/local_export_compare.json"))
    csv_path = Path(os.environ.get("EXPORT_COMPARE_OUTPUT_CSV", "notes/export_compare.csv"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for row in results:
        lines.append(
            "repeat:{repeat_idx} serializer_format:{serializer_format} artifact_bytes:{artifact_bytes} "
            "artifact_delta_vs_baseline:{artifact_delta_vs_baseline:+d} payload_bytes:{payload_bytes} "
            "quantized_bytes:{quantized_bytes} scales_bytes:{scales_bytes} passthrough_bytes:{passthrough_bytes} "
            "raw_container_bytes:{raw_container_bytes} header_bytes:{header_bytes} "
            "save_time_s:{save_time_s:.6f} load_time_s:{load_time_s:.6f} "
            "post_bpb:{post_bpb:.6f} post_bpb_delta_vs_baseline:{post_bpb_delta_vs_baseline:+.6f} "
            "determinism_ok:{determinism_ok} corruption_ok:{corruption_ok} corruption_error:{corruption_error} "
            "tensor_name_match:{tensor_name_match} tensor_count_match:{tensor_count_match} "
            "tensor_shape_match:{tensor_shape_match} passthrough_exact_match:{passthrough_exact_match}".format(**row)
        )
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    grouped: dict[str, dict[str, object]] = {}
    for serializer_format in FORMATS:
        rows = [row for row in results if row["serializer_format"] == serializer_format]
        grouped[serializer_format] = {
            "serializer_format": serializer_format,
            "branch": rows[0]["branch"],
            "commit_sha": rows[0]["commit_sha"],
            "hostname": rows[0]["hostname"],
            "fixture_tier": rows[0]["fixture_tier"],
            "repeats": len(rows),
            "artifact_bytes_values": [int(row["artifact_bytes"]) for row in rows],
            "artifact_bytes_min": min(int(row["artifact_bytes"]) for row in rows),
            "artifact_bytes_max": max(int(row["artifact_bytes"]) for row in rows),
            "save_time_s_mean": sum(float(row["save_time_s"]) for row in rows) / len(rows),
            "load_time_s_mean": sum(float(row["load_time_s"]) for row in rows) / len(rows),
            "post_bpb_mean": sum(float(row["post_bpb"]) for row in rows) / len(rows),
            "post_bpb_values": [float(row["post_bpb"]) for row in rows],
            "determinism_ok_all": all(bool(row["determinism_ok"]) for row in rows),
            "corruption_ok_all": all(bool(row["corruption_ok"]) for row in rows if row["corruption_ok"] is not None),
            "tensor_name_match_all": all(bool(row["tensor_name_match"]) for row in rows),
            "tensor_count_match_all": all(bool(row["tensor_count_match"]) for row in rows),
            "tensor_shape_match_all": all(bool(row["tensor_shape_match"]) for row in rows),
            "passthrough_exact_match_all": all(bool(row["passthrough_exact_match"]) for row in rows),
            "status": "completed",
        }

    json_path.write_text(json.dumps({"runs": results, "summary": grouped}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for row in results:
        summary_path = json_path.parent / f"local_export_compare_{row['serializer_format']}_r{row['repeat_idx']}.summary.json"
        summary_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for serializer_format, summary in grouped.items():
        summary_path = json_path.parent / f"local_export_compare_{serializer_format}.summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "repeat_idx",
                "serializer_format",
                "fixture_tier",
                "artifact_bytes",
                "artifact_delta_vs_baseline",
                "payload_bytes",
                "quantized_bytes",
                "scales_bytes",
                "passthrough_bytes",
                "raw_container_bytes",
                "header_bytes",
                "save_time_s",
                "load_time_s",
                "pre_bpb",
                "post_bpb",
                "delta_bpb",
                "post_bpb_delta_vs_baseline",
                "determinism_ok",
                "corruption_ok",
                "corruption_error",
                "tensor_name_match",
                "tensor_count_match",
                "tensor_shape_match",
                "stored_tensor_exact_match",
                "passthrough_exact_match",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
