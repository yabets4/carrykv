"""Empirical benchmark using Ollama with hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M.

Measures:
- Approach A (Warm KV cache retention in Ollama)
- Approach B (Cold / Evicted KV cache forcing full prefix recomputation)
Across context lengths 128..8192 tokens.
"""

import json
import time
from pathlib import Path
import requests

OLLAMA_URL = "http://localhost:11434"
MODEL = "hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_prompt(approx_tokens: int, salt: str = "") -> str:
    # ~1 token per word/chunk; build deterministic filler text
    unit = (
        "Distributed inference systems manage key-value attention caches across "
        "memory tiers including GPU HBM, host DRAM, and local NVMe storage. "
    )
    words_needed = max(16, int(approx_tokens * 0.72))
    unit_words = unit.split()
    reps = (words_needed // len(unit_words)) + 1
    body = " ".join((unit_words * reps)[:words_needed])
    return f"{salt}{body}\n\nQuestion: Summarize the main topic in five words."


def stream_generate(prompt: str, num_ctx: int = 8192, keep_alive: str = "5m", num_predict: int = 16):
    t0 = time.perf_counter()
    first_token_t = None
    tokens_out = []
    final_stats = {}

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": 0.0,
            "seed": 42,
        },
    }
    with requests.post(f"{OLLAMA_URL}/api/generate", json=payload, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            if first_token_t is None and data.get("response"):
                first_token_t = time.perf_counter()
            if data.get("response"):
                tokens_out.append(data["response"])
            if data.get("done"):
                final_stats = data
                break

    t_end = time.perf_counter()
    ttft_ms = ((first_token_t or t_end) - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    return {
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "load_ms": final_stats.get("load_duration", 0) / 1e6,
        "prompt_eval_count": final_stats.get("prompt_eval_count", 0),
        "prompt_eval_ms": final_stats.get("prompt_eval_duration", 0) / 1e6,
        "eval_count": final_stats.get("eval_count", 0),
        "eval_ms": final_stats.get("eval_duration", 0) / 1e6,
        "ollama_total_ms": final_stats.get("total_duration", 0) / 1e6,
    }


def main():
    # Ensure Ollama is reachable and warm up model
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Ollama server not reachable at {OLLAMA_URL}: {e}")

    print(f"Warming up {MODEL}...")
    _ = stream_generate("Hello", num_ctx=8192, keep_alive="10m", num_predict=4)

    contexts = [128, 512, 1024, 2048, 4096, 8192]
    rows = []

    for ctx in contexts:
        # 1. Cold/Evicted (Approach B): unique salt busts prefix cache so full prompt is prefilled
        cold_prompt = make_prompt(ctx, salt=f"[COLD-{time.time_ns()}] ")
        cold = stream_generate(cold_prompt, num_ctx=8192, keep_alive="10m", num_predict=16)
        cold_tps = (cold["prompt_eval_count"] / (cold["prompt_eval_ms"] / 1000.0)) if cold["prompt_eval_ms"] > 0 else 0.0
        rows.append({"context_target": ctx, "mode": "B_cold_recompute", **cold, "prefill_tps": cold_tps})
        print(
            f"[ctx={ctx:4d}] COLD  prompt_toks={cold['prompt_eval_count']:4d} "
            f"prefill={cold['prompt_eval_ms']:7.1f}ms ({cold_tps:6.1f} tok/s) "
            f"TTFT={cold['ttft_ms']:7.1f}ms"
        )

        # 2. Warm KV retention (Approach A): same prefix + short continuation
        warm_prompt = cold_prompt + "\nFollow-up: List two keywords."
        warm = stream_generate(warm_prompt, num_ctx=8192, keep_alive="10m", num_predict=16)
        rows.append({"context_target": ctx, "mode": "A_warm_kv_retain", **warm, "prefill_tps": 0.0})
        print(
            f"[ctx={ctx:4d}] WARM  new_toks   ={warm['prompt_eval_count']:4d} "
            f"prefill={warm['prompt_eval_ms']:7.1f}ms "
            f"TTFT={warm['ttft_ms']:7.1f}ms"
        )

    out_path = RESULTS_DIR / "ollama_benchmark.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
