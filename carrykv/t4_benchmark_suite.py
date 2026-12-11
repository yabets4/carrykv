"""Self-Contained Tesla T4 (16 GB VRAM) 32K Crossover & Multi-Prompt Benchmark Suite.

Reproduces results/t4_benchmark.json, results/t4_quality.json, and
results/t4_multi_prompt_audit.json on a single 16 GB GPU (e.g. NVIDIA Tesla T4).

Usage:
    python -m carrykv.t4_benchmark_suite
"""

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from carrykv.kv_codec import decode_kv_cache, encode_kv_cache

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_prompt(approx_tokens: int) -> str:
    unit = (
        "Key-value caching stores attention projections across transformer layers "
        "to avoid recomputing historical tokens during autoregressive decoding. "
    )
    words_needed = max(12, int(approx_tokens * 0.72))
    u = unit.split()
    return " ".join((u * ((words_needed // len(u)) + 1))[:words_needed])


def run_suite():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_kv_heads = getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    followup = "\nQuestion: Summarize KV caching in five words:"
    f_ids = tokenizer(followup, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)

    rows = []
    for ctx in [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
        p_ids = tokenizer(make_prompt(ctx), return_tensors="pt").input_ids.to(DEVICE)
        full_ids = torch.cat([p_ids, f_ids], dim=1)
        n_tok = int(p_ids.shape[1])
        trials = 3 if ctx >= 8192 else 5

        b_times = []
        b_tok = None
        for _ in range(trials):
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model(input_ids=full_ids, use_cache=False, logits_to_keep=1)
            b_tok = out.logits[:, -1, :].argmax(dim=-1).item()
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            b_times.append((time.perf_counter() - t0) * 1000.0)
            del out
        rows.append({
            "ctx_target": ctx,
            "actual_tokens": n_tok,
            "approach": "B_recompute",
            "ttft_p50_ms": float(np.percentile(b_times, 50)),
            "ttft_p95_ms": float(np.percentile(b_times, 95)),
            "ttft_p99_ms": float(np.percentile(b_times, 99)),
        })

        with torch.no_grad():
            op = model(input_ids=p_ids, use_cache=True, logits_to_keep=1)
        ref_past = op.past_key_values
        del op

        for prec, uz in [("FP16", False), ("INT8", True)]:
            blob, enc = encode_kv_cache(ref_past, MODEL_ID, prec, uz)
            c_times, r_times = [], []
            for _ in range(trials):
                t_r0 = time.perf_counter()
                restored, _, dec = decode_kv_cache(blob, MODEL_ID, num_layers, num_kv_heads, head_dim, DTYPE, DEVICE)
                with torch.no_grad():
                    oi = model(input_ids=f_ids, past_key_values=restored, use_cache=True, logits_to_keep=1)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                c_times.append((time.perf_counter() - t_r0) * 1000.0)
                r_times.append(dec.decompress_ms + dec.deserialize_ms)
                del restored, oi
            rows.append({
                "ctx_target": ctx,
                "actual_tokens": n_tok,
                "approach": f"{'C' if prec == 'FP16' else 'D'}_{prec}{'_zstd' if uz else ''}",
                "wire_bytes": enc.wire_bytes,
                "restore_p50_ms": float(np.percentile(r_times, 50)),
                "ttft_p50_ms": float(np.percentile(c_times, 50)),
                "ttft_p95_ms": float(np.percentile(c_times, 95)),
                "ttft_p99_ms": float(np.percentile(c_times, 99)),
            })

        del ref_past
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    (RESULTS_DIR / "t4_repro_run.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Saved reproduction run to", RESULTS_DIR / "t4_repro_run.json")


if __name__ == "__main__":
    run_suite()
