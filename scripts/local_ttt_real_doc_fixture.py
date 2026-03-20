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


def build_model(
    args,
    device: torch.device,
    model_state: dict[str, torch.Tensor] | None = None,
) -> tg.GPT:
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
    if model_state is not None:
        model.load_state_dict(model_state)
    return model


def capture_model_state(model: tg.GPT) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def summarize(values: list[float], with_quartiles: bool) -> dict[str, float]:
    if not values:
        zero_stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}
        if with_quartiles:
            zero_stats.update({"p25": 0.0, "p75": 0.0})
        return zero_stats
    arr = np.asarray(values, dtype=np.float64)
    stats = {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
    }
    if with_quartiles:
        stats["p25"] = float(np.quantile(arr, 0.25))
        stats["p75"] = float(np.quantile(arr, 0.75))
    return stats


def select_real_docs(
    shard_paths: list[Path],
    bucket_specs: list[tuple[str, int, int, int]],
) -> tuple[torch.Tensor, list[tuple[int, int]], list[dict[str, object]]]:
    selected_chunks: list[torch.Tensor] = []
    selected_meta: list[dict[str, object]] = []

    for shard_path in shard_paths:
        shard_tokens = tg.load_data_shard(shard_path).to(dtype=torch.int64)
        source_docs = tg._find_docs(shard_tokens, include_next_bos=False)
        bucket_hits: dict[str, int] = {name: 0 for name, _, _, _ in bucket_specs}
        target_hits = {name: count for name, _, _, count in bucket_specs}

        for doc_idx, (start, doc_len) in enumerate(source_docs):
            for bucket_name, lo, hi, _ in bucket_specs:
                if bucket_hits[bucket_name] >= target_hits[bucket_name]:
                    continue
                if lo <= doc_len <= hi:
                    selected_chunks.append(shard_tokens[start:start + doc_len])
                    selected_meta.append(
                        {
                            "bucket": bucket_name,
                            "shard": shard_path.name,
                            "doc_idx": doc_idx,
                            "doc_len": doc_len,
                        }
                    )
                    bucket_hits[bucket_name] += 1
                    break
            if all(bucket_hits[name] >= target_hits[name] for name, _, _, _ in bucket_specs):
                break
        if all(
            sum(meta["bucket"] == name for meta in selected_meta) >= target_hits[name]
            for name in target_hits
        ):
            break

    missing = [
        name
        for name, _, _, count in bucket_specs
        if sum(meta["bucket"] == name for meta in selected_meta) < count
    ]
    if missing:
        raise RuntimeError(f"Could not satisfy fixture bucket counts for: {missing}")

    fixture_tokens = torch.cat(selected_chunks).contiguous()
    fixture_docs = tg._find_docs(fixture_tokens)
    if len(fixture_docs) != len(selected_meta):
        raise RuntimeError(f"Expected {len(selected_meta)} docs after concatenation, got {len(fixture_docs)}")
    return fixture_tokens, fixture_docs, selected_meta


def run_standard_case(
    args,
    device: torch.device,
    model_state: dict[str, torch.Tensor],
    env_updates: dict[str, str],
    fixture_tokens: torch.Tensor,
    fixture_docs: list[tuple[int, int]],
    base_bytes_lut: torch.Tensor,
    has_leading_space_lut: torch.Tensor,
    is_boundary_token_lut: torch.Tensor,
) -> dict[str, object]:
    saved = {
        key: os.environ.get(key)
        for key in ("TTT_SELECTIVE_ENABLE", "TTT_SURPRISE_THRESHOLD", "TTT_SURPRISE_WARMUP_CHUNKS")
    }
    try:
        for key in saved:
            os.environ.pop(key, None)
        os.environ.update(env_updates)
        std_args = tg.Hyperparameters()
        model = build_model(std_args, device, model_state)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            val_loss, val_bpb = tg._eval_val_ttt_lora_standard(
                std_args,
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
        adapted_docs = total_docs if env_updates.get("TTT_SELECTIVE_ENABLE", "0") == "0" else 0
        skipped_docs = 0 if adapted_docs == total_docs else total_docs
        selective_match = SELECTIVE_RE.search(captured)
        if selective_match:
            total_docs, adapted_docs, skipped_docs = (int(v) for v in selective_match.groups())
        return {
            "val_loss": float(val_loss),
            "val_bpb": float(val_bpb),
            "total_docs": total_docs,
            "adapted_docs": adapted_docs,
            "skipped_docs": skipped_docs,
            "probe_positive_docs": 0,
            "mean_probe_gain": 0.0,
            "probe_gains": [],
        }
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_benefit_case(
    args,
    device: torch.device,
    model_state: dict[str, torch.Tensor],
    gain_threshold: float,
    min_remaining_chunks: int,
    max_probe_docs: int,
    max_probe_fraction: float,
    fixture_tokens: torch.Tensor,
    fixture_docs: list[tuple[int, int]],
    base_bytes_lut: torch.Tensor,
    has_leading_space_lut: torch.Tensor,
    is_boundary_token_lut: torch.Tensor,
) -> dict[str, object]:
    model = build_model(args, device, model_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    probe_chunks = max(args.ttt_benefit_probe_chunks, 1)
    chunk_size = args.ttt_chunk_size
    eval_seq_len = args.ttt_eval_seq_len

    lora = tg.BatchedTTTLoRA(1, model, args.ttt_lora_rank).to(device)
    opt = tg._build_ttt_optimizer(lora, args)

    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    byte_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.float64)

    total_docs = len(fixture_docs)
    adapted_docs = 0
    skipped_docs = 0
    probed_docs = 0
    probe_positive_docs = 0
    probe_gains: list[float] = []

    doc_plans = []
    for doc_start, doc_len in fixture_docs:
        pred_len = doc_len - 1
        num_chunks = (pred_len + chunk_size - 1) // chunk_size
        probe_train_chunks = min(probe_chunks, max(num_chunks - 1, 0))
        remaining_chunks = max(num_chunks - probe_train_chunks, 0)
        doc_plans.append(
            {
                "doc_start": doc_start,
                "doc_len": doc_len,
                "pred_len": pred_len,
                "num_chunks": num_chunks,
                "probe_train_chunks": probe_train_chunks,
                "remaining_chunks": remaining_chunks,
            }
        )
    probe_candidates = tg._select_benefit_probe_candidates(
        doc_plans,
        min_remaining_chunks=min_remaining_chunks,
        max_probe_docs=max_probe_docs,
        max_probe_fraction=max_probe_fraction,
    )

    def _accumulate_doc_without_probe(doc_start: int, pred_len: int, num_chunks: int) -> None:
        for ci in range(num_chunks):
            x, y, co, cl = tg._load_ttt_doc_chunk(
                fixture_tokens, doc_start, pred_len, num_chunks, ci, chunk_size, eval_seq_len, device
            )
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ptl = model(x, y, lora=lora)
            tg._accumulate_bpb(
                ptl, x, y, 0, co, cl,
                base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
                loss_sum, byte_sum, token_count,
            )

    for doc_i, plan in enumerate(doc_plans):
        lora.reset()
        tg._reset_ttt_optimizer(opt)

        doc_start = plan["doc_start"]
        pred_len = plan["pred_len"]
        num_chunks = plan["num_chunks"]
        if num_chunks <= 0:
            skipped_docs += 1
            continue

        probe_train_chunks = plan["probe_train_chunks"]
        if doc_i not in probe_candidates:
            skipped_docs += 1
            _accumulate_doc_without_probe(doc_start, pred_len, num_chunks)
            continue
        probed_docs += 1

        probe_next_ci = probe_train_chunks
        x_next, y_next, next_co, next_cl = tg._load_ttt_doc_chunk(
            fixture_tokens, doc_start, pred_len, num_chunks, probe_next_ci, chunk_size, eval_seq_len, device
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            baseline_next_ptl = model(x_next, y_next, lora=lora)
        baseline_next_loss = float(baseline_next_ptl[0, next_co:next_co + next_cl].mean().item())

        for ci in range(probe_train_chunks):
            x, y, co, cl = tg._load_ttt_doc_chunk(
                fixture_tokens, doc_start, pred_len, num_chunks, ci, chunk_size, eval_seq_len, device
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ptl = model(x, y, lora=lora)
            with torch.no_grad():
                tg._accumulate_bpb(
                    ptl, x, y, 0, co, cl,
                    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
                    loss_sum, byte_sum, token_count,
                )
            probe_loss = ptl[:, co:co + cl].mean(dim=-1)
            opt.zero_grad()
            probe_loss.sum().backward()
            opt.step()

        probe_next_trainable = probe_next_ci < num_chunks - 1
        if probe_next_trainable:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                probed_next_ptl = model(x_next, y_next, lora=lora)
        else:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                probed_next_ptl = model(x_next, y_next, lora=lora)
        probed_next_loss = float(probed_next_ptl[0, next_co:next_co + next_cl].mean().item())
        probe_gain = baseline_next_loss - probed_next_loss
        probe_gains.append(probe_gain)
        if probe_gain > 0.0:
            probe_positive_docs += 1

        if probe_gain >= gain_threshold:
            adapted_docs += 1
            with torch.no_grad():
                tg._accumulate_bpb(
                    probed_next_ptl, x_next, y_next, 0, next_co, next_cl,
                    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
                    loss_sum, byte_sum, token_count,
                )
            if probe_next_trainable:
                next_loss = probed_next_ptl[:, next_co:next_co + next_cl].mean(dim=-1)
                opt.zero_grad()
                next_loss.sum().backward()
                opt.step()
            for ci in range(probe_next_ci + 1, num_chunks):
                x, y, co, cl = tg._load_ttt_doc_chunk(
                    fixture_tokens, doc_start, pred_len, num_chunks, ci, chunk_size, eval_seq_len, device
                )
                if ci < num_chunks - 1:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        ptl = model(x, y, lora=lora)
                else:
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        ptl = model(x, y, lora=lora)
                with torch.no_grad():
                    tg._accumulate_bpb(
                        ptl, x, y, 0, co, cl,
                        base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
                        loss_sum, byte_sum, token_count,
                    )
                if ci < num_chunks - 1:
                    step_loss = ptl[:, co:co + cl].mean(dim=-1)
                    opt.zero_grad()
                    step_loss.sum().backward()
                    opt.step()
        else:
            skipped_docs += 1
            lora.reset()
            tg._reset_ttt_optimizer(opt)
            tg._accumulate_bpb(
                baseline_next_ptl, x_next, y_next, 0, next_co, next_cl,
                base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
                loss_sum, byte_sum, token_count,
            )
            for ci in range(probe_next_ci + 1, num_chunks):
                x, y, co, cl = tg._load_ttt_doc_chunk(
                    fixture_tokens, doc_start, pred_len, num_chunks, ci, chunk_size, eval_seq_len, device
                )
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ptl = model(x, y, lora=lora)
                tg._accumulate_bpb(
                    ptl, x, y, 0, co, cl,
                    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
                    loss_sum, byte_sum, token_count,
                )

    gain_np = np.asarray(probe_gains, dtype=np.float64) if probe_gains else np.asarray([0.0], dtype=np.float64)
    return {
        "val_loss": float(loss_sum.item() / token_count.item()),
        "val_bpb": float((loss_sum.item() / np.log(2.0)) / byte_sum.item()),
        "total_docs": total_docs,
        "adapted_docs": adapted_docs,
        "skipped_docs": skipped_docs,
        "probed_docs": probed_docs,
        "probe_positive_docs": probe_positive_docs,
        "mean_probe_gain": float(gain_np.mean()),
        "probe_gains": [float(v) for v in probe_gains],
        "gain_stats": {
            "min": float(gain_np.min()),
            "max": float(gain_np.max()),
            "mean": float(gain_np.mean()),
            "median": float(np.median(gain_np)),
            "p25": float(np.quantile(gain_np, 0.25)),
            "p75": float(np.quantile(gain_np, 0.75)),
        },
    }


def collect_doc_signals(
    args,
    device: torch.device,
    model_state: dict[str, torch.Tensor],
    fixture_tokens: torch.Tensor,
    fixture_docs: list[tuple[int, int]],
    selected_meta: list[dict[str, object]],
) -> list[dict[str, object]]:
    model = build_model(args, device, model_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    chunk_size = args.ttt_chunk_size
    eval_seq_len = args.ttt_eval_seq_len
    warmup_chunks = max(args.ttt_surprise_warmup_chunks, 1)
    probe_chunks = max(args.ttt_benefit_probe_chunks, 1)

    records: list[dict[str, object]] = []

    for meta, (doc_start, doc_len) in zip(selected_meta, fixture_docs):
        pred_len = doc_len - 1
        num_chunks = (pred_len + chunk_size - 1) // chunk_size
        warmup_target = min(warmup_chunks, num_chunks)
        probe_train_chunks = min(probe_chunks, max(num_chunks - 1, 0))
        warmup_lora = tg.BatchedTTTLoRA(1, model, args.ttt_lora_rank).to(device)

        warmup_loss_sum = 0.0
        warmup_loss_count = 0
        for ci in range(warmup_target):
            x, y, co, cl = tg._load_ttt_doc_chunk(
                fixture_tokens, doc_start, pred_len, num_chunks, ci, chunk_size, eval_seq_len, device
            )
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ptl = model(x, y, lora=warmup_lora)
            warmup_loss_sum += float(ptl[0, co:co + cl].mean().item())
            warmup_loss_count += 1
        warmup_loss = warmup_loss_sum / warmup_loss_count if warmup_loss_count > 0 else 0.0

        probe_gain = 0.0
        if probe_train_chunks > 0:
            lora = tg.BatchedTTTLoRA(1, model, args.ttt_lora_rank).to(device)
            opt = tg._build_ttt_optimizer(lora, args)
            probe_next_ci = probe_train_chunks
            x_next, y_next, next_co, next_cl = tg._load_ttt_doc_chunk(
                fixture_tokens, doc_start, pred_len, num_chunks, probe_next_ci, chunk_size, eval_seq_len, device
            )
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                baseline_next_ptl = model(x_next, y_next, lora=lora)
            baseline_next_loss = float(baseline_next_ptl[0, next_co:next_co + next_cl].mean().item())

            for ci in range(probe_train_chunks):
                x, y, co, cl = tg._load_ttt_doc_chunk(
                    fixture_tokens, doc_start, pred_len, num_chunks, ci, chunk_size, eval_seq_len, device
                )
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ptl = model(x, y, lora=lora)
                probe_loss = ptl[:, co:co + cl].mean(dim=-1)
                opt.zero_grad()
                probe_loss.sum().backward()
                opt.step()

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                probed_next_ptl = model(x_next, y_next, lora=lora)
            probed_next_loss = float(probed_next_ptl[0, next_co:next_co + next_cl].mean().item())
            probe_gain = baseline_next_loss - probed_next_loss

        record = dict(meta)
        record.update(
            {
                "doc_source": f"{meta['shard']}#{meta['doc_idx']}",
                "num_chunks": int(num_chunks),
                "remaining_chunks": int(max(num_chunks - probe_train_chunks, 0)),
                "warmup_loss": float(warmup_loss),
                "probe_gain": float(probe_gain),
                "raw_adapt": bool(warmup_loss >= args.ttt_surprise_threshold),
            }
        )
        records.append(record)

    return records


def main() -> None:
    data_path = Path(os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024"))
    shard_paths = sorted(data_path.glob("fineweb_val_*.bin"))
    if not shard_paths:
        raise FileNotFoundError(f"No validation shards found under {data_path}")

    bucket_specs = [
        ("short", 256, 512, int(os.environ.get("FIXTURE_SHORT_DOCS", "4"))),
        ("medium", 513, 1024, int(os.environ.get("FIXTURE_MEDIUM_DOCS", "4"))),
        ("long", 1025, 2048, int(os.environ.get("FIXTURE_LONG_DOCS", "4"))),
    ]
    raw_threshold = os.environ.get("TTT_SURPRISE_THRESHOLD", "6.93")
    raw_warmup = os.environ.get("TTT_SURPRISE_WARMUP_CHUNKS", "1")
    gain_sweep = [
        float(v) for v in os.environ.get("BENEFIT_GAIN_SWEEP", "0.0017,0.0020,0.0022").split(",") if v
    ]
    remaining_sweep = [
        int(v) for v in os.environ.get("BENEFIT_MIN_REMAINING_SWEEP", "2,3").split(",") if v
    ]
    max_probe_docs = int(os.environ.get("TTT_BENEFIT_MAX_PROBE_DOCS", "0"))
    max_probe_fraction = float(os.environ.get("TTT_BENEFIT_MAX_PROBE_FRACTION", "0.0"))

    fixture_tokens, fixture_docs, selected_meta = select_real_docs(shard_paths, bucket_specs)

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
    base_model_state = capture_model_state(build_model(args, device))

    print(
        f"fixture shards:{len(shard_paths)} doc_count:{len(fixture_docs)} total_tokens:{int(fixture_tokens.numel())} "
        f"selected:{selected_meta}"
    )

    always_on = run_standard_case(
        args,
        device,
        base_model_state,
        {"TTT_SELECTIVE_ENABLE": "0"},
        fixture_tokens,
        fixture_docs,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    )
    print(
        "case:always_on_ttt val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
        "total_docs:{total_docs} adapted_docs:{adapted_docs} skipped_docs:{skipped_docs}".format(**always_on)
    )

    raw_loss = run_standard_case(
        args,
        device,
        base_model_state,
        {
            "TTT_SELECTIVE_ENABLE": "1",
            "TTT_SURPRISE_THRESHOLD": raw_threshold,
            "TTT_SURPRISE_WARMUP_CHUNKS": raw_warmup,
        },
        fixture_tokens,
        fixture_docs,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    )
    print(
        "case:raw_loss_selective_ttt val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
        "total_docs:{total_docs} adapted_docs:{adapted_docs} skipped_docs:{skipped_docs}".format(**raw_loss)
    )

    doc_signals = collect_doc_signals(
        args,
        device,
        base_model_state,
        fixture_tokens,
        fixture_docs,
        selected_meta,
    )

    warmup_losses = [record["warmup_loss"] for record in doc_signals]
    probe_gains = [record["probe_gain"] for record in doc_signals]
    warmup_stats = summarize(warmup_losses, with_quartiles=False)
    gain_stats = summarize(probe_gains, with_quartiles=True)
    corr = float(np.corrcoef(np.asarray(warmup_losses), np.asarray(probe_gains))[0, 1])

    thresholds = []
    for label in ("p25", "median", "p75"):
        value = gain_stats[label]
        thresholds.append((label, value))

    decision_labels: list[str] = []
    for label, threshold in thresholds:
        decision_labels.append(label)
        for record in doc_signals:
            record[f"benefit_adapt_{label}"] = bool(record["probe_gain"] >= threshold)

    print(
        "warmup_distribution min:{min:.6f} median:{median:.6f} max:{max:.6f} mean:{mean:.6f}".format(
            min=warmup_stats["min"],
            median=warmup_stats["median"],
            max=warmup_stats["max"],
            mean=warmup_stats["mean"],
        )
    )
    print(
        "gain_distribution min:{min:.6f} p25:{p25:.6f} median:{median:.6f} "
        "p75:{p75:.6f} max:{max:.6f} mean:{mean:.6f} correlation:{corr:.6f} per_doc:{gains}".format(
            min=gain_stats["min"],
            p25=gain_stats["p25"],
            median=gain_stats["median"],
            p75=gain_stats["p75"],
            max=gain_stats["max"],
            mean=gain_stats["mean"],
            corr=corr,
            gains=",".join(f"{g:.6f}" for g in probe_gains),
        )
    )
    for record in doc_signals:
        decision_bits = " ".join(
            f"benefit_{label}:{int(record[f'benefit_adapt_{label}'])}" for label in decision_labels
        )
        print(
            "doc_signal source:{doc_source} bucket:{bucket} len:{doc_len} chunks:{num_chunks} "
            "remaining_chunks:{remaining_chunks} warmup_loss:{warmup_loss:.6f} "
            "probe_gain:{probe_gain:.6f} raw_adapt:{raw_adapt} {decision_bits}".format(
                decision_bits=decision_bits,
                **record,
            )
        )

    for label, threshold in thresholds:
        result = run_benefit_case(
            args,
            device,
            base_model_state,
            gain_threshold=float(threshold),
            min_remaining_chunks=0,
            max_probe_docs=0,
            max_probe_fraction=0.0,
            fixture_tokens=fixture_tokens,
            fixture_docs=fixture_docs,
            base_bytes_lut=base_bytes_lut,
            has_leading_space_lut=has_leading_space_lut,
            is_boundary_token_lut=is_boundary_token_lut,
        )
        print(
            "case:pilot_benefit_{label} gain_threshold:{threshold:.6f} "
            "val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
            "total_docs:{total_docs} adapted_docs:{adapted_docs} skipped_docs:{skipped_docs} "
            "probe_positive_docs:{probe_positive_docs} mean_probe_gain:{mean_probe_gain:.6f}".format(
                label=label,
                threshold=threshold,
                **result,
            )
        )

    for label, threshold in thresholds:
        disagreements = [
            f"{record['doc_source']}@{record['doc_len']}"
            for record in doc_signals
            if record["raw_adapt"] != record[f"benefit_adapt_{label}"]
        ]
        print(
            "disagreement_{label} threshold:{threshold:.6f} count:{count} docs:{docs}".format(
                label=label,
                threshold=threshold,
                count=len(disagreements),
                docs=",".join(disagreements) if disagreements else "none",
            )
        )

    for remaining_cutoff in remaining_sweep:
        for gain_threshold in gain_sweep:
            result = run_benefit_case(
                args,
                device,
                base_model_state,
                gain_threshold=float(gain_threshold),
                min_remaining_chunks=remaining_cutoff,
                max_probe_docs=max_probe_docs,
                max_probe_fraction=max_probe_fraction,
                fixture_tokens=fixture_tokens,
                fixture_docs=fixture_docs,
                base_bytes_lut=base_bytes_lut,
                has_leading_space_lut=has_leading_space_lut,
                is_boundary_token_lut=is_boundary_token_lut,
            )
            print(
                "case:length_amortized remaining_cutoff:{remaining_cutoff} gain_threshold:{gain_threshold:.4f} "
                "val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
                "total_docs:{total_docs} probed_docs:{probed_docs} adapted_docs:{adapted_docs} skipped_docs:{skipped_docs} "
                "probe_positive_docs:{probe_positive_docs} mean_probe_gain:{mean_probe_gain:.6f}".format(
                    remaining_cutoff=remaining_cutoff,
                    gain_threshold=gain_threshold,
                    **result,
                )
            )


if __name__ == "__main__":
    main()
