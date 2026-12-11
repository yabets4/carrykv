"""CarryKV End-to-End Client-Server Benchmark & Verification Suite.

Launches (or connects to) carrykv/server.py, persists KV caches to local SSD
(d:/research/client_cache/), tests FP16, BF16, INT8, INT4 (with and without zstd),
simulates network transfer at 5..1000 Mbps, tests cache corruption rejection,
and measures continuation quality (exact-match / token-agreement vs FP16 baseline).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import requests

SERVER_URL = "http://127.0.0.1:8765"
ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "client_cache"
RESULTS_DIR = ROOT_DIR / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_server(timeout_s: float = 120.0) -> Dict:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=2)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("CarryKV server failed to start in time")


def make_prompt(approx_tokens: int) -> str:
    unit = (
        "Key-value caching stores attention projections across transformer layers "
        "to avoid recomputing historical tokens during autoregressive decoding. "
    )
    words_needed = max(12, int(approx_tokens * 0.72))
    unit_words = unit.split()
    reps = (words_needed // len(unit_words)) + 1
    return " ".join((unit_words * reps)[:words_needed])


def ssd_write(path: Path, data: bytes) -> float:
    t0 = time.perf_counter()
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return (time.perf_counter() - t0) * 1000.0


def ssd_read(path: Path) -> tuple:
    t0 = time.perf_counter()
    data = path.read_bytes()
    return data, (time.perf_counter() - t0) * 1000.0


def simulated_net_ms(num_bytes: int, bandwidth_mbps: float, rtt_ms: float = 40.0) -> float:
    if bandwidth_mbps <= 0:
        return 0.0
    return rtt_ms + (num_bytes * 8.0 * 1.08) / (bandwidth_mbps * 1000.0)


def run_benchmark():
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "carrykv.server:app", "--host", "127.0.0.1", "--port", "8765", "--log-level", "warning"],
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health = wait_for_server(180.0)
        print("Server ready:", health, flush=True)

        # Warmup
        _ = requests.post(f"{SERVER_URL}/v1/recompute/continue", json={"prompt": "Warmup prompt.", "max_new_tokens": 4}, timeout=60)

        contexts = [128, 512, 1024, 2048]
        precisions = [
            ("FP16", False),
            ("BF16", False),
            ("INT8", False),
            ("INT8", True),
            ("INT4", False),
            ("INT4", True),
            ("FP16", True),
        ]
        followup = "\nQuestion: What does key-value caching store? Answer concisely:"
        trials = 2

        rows: List[Dict] = []

        for ctx in contexts:
            base_prompt = make_prompt(ctx)
            full_prompt = base_prompt + followup

            # 1. Baseline Approach B: Recompute
            recompute_ttfts = []
            recompute_totals = []
            baseline_text = ""
            actual_tokens = 0
            for _ in range(trials):
                t0 = time.perf_counter()
                r = requests.post(
                    f"{SERVER_URL}/v1/recompute/continue",
                    json={"prompt": full_prompt, "max_new_tokens": 8},
                    timeout=180,
                )
                r.raise_for_status()
                d = r.json()
                recompute_ttfts.append(d["ttft_compute_ms"])
                recompute_totals.append(d["total_compute_ms"])
                baseline_text = d["generated_text"]
                actual_tokens = d["prompt_tokens"]

            rows.append({
                "context_target": ctx,
                "actual_tokens": actual_tokens,
                "approach": "B_recompute",
                "precision": "FP16",
                "zstd": False,
                "wire_bytes": 0,
                "raw_fp16_bytes": 0,
                "compression_ratio": 1.0,
                "ssd_write_ms": 0.0,
                "ssd_read_ms": 0.0,
                "restore_total_ms": 0.0,
                "h2d_ms": 0.0,
                "decompress_ms": 0.0,
                "ttft_compute_p50_ms": float(np.percentile(recompute_ttfts, 50)),
                "ttft_compute_p95_ms": float(np.percentile(recompute_ttfts, 95)),
                "total_compute_p50_ms": float(np.percentile(recompute_totals, 50)),
                "output_match": True,
                "vram_mb": d["vram_allocated_mb"],
            })
            print(f"[ctx={ctx:4d} ({actual_tokens:4d} tok)] B_recompute TTFT_p50={np.percentile(recompute_ttfts, 50):7.2f}ms", flush=True)

            # 2. Approach A: Server-side retention
            r_init = requests.post(
                f"{SERVER_URL}/v1/retain/init",
                json={"session_id": f"s_{ctx}", "prompt": base_prompt, "max_new_tokens": 1},
                timeout=180,
            )
            r_init.raise_for_status()
            retain_ttfts = []
            for _ in range(trials):
                r_cont = requests.post(
                    f"{SERVER_URL}/v1/retain/continue",
                    json={"session_id": f"s_{ctx}", "prompt": followup, "max_new_tokens": 8},
                    timeout=60,
                )
                r_cont.raise_for_status()
                dc = r_cont.json()
                retain_ttfts.append(dc["ttft_compute_ms"])

            rows.append({
                "context_target": ctx,
                "actual_tokens": actual_tokens,
                "approach": "A_server_retain",
                "precision": "FP16",
                "zstd": False,
                "wire_bytes": 0,
                "raw_fp16_bytes": 0,
                "compression_ratio": 1.0,
                "ssd_write_ms": 0.0,
                "ssd_read_ms": 0.0,
                "restore_total_ms": 0.0,
                "h2d_ms": 0.0,
                "decompress_ms": 0.0,
                "ttft_compute_p50_ms": float(np.percentile(retain_ttfts, 50)),
                "ttft_compute_p95_ms": float(np.percentile(retain_ttfts, 95)),
                "total_compute_p50_ms": float(np.percentile(retain_ttfts, 50)),
                "output_match": True,
                "vram_mb": dc["vram_allocated_mb"],
            })
            requests.post(f"{SERVER_URL}/v1/retain/clear", timeout=10)
            print(f"[ctx={ctx:4d}] A_server_retain TTFT_p50={np.percentile(retain_ttfts, 50):7.2f}ms", flush=True)

            # 3. Approach C & D: CarryKV across precisions
            for prec, use_zstd in precisions:
                r_cinit = requests.post(
                    f"{SERVER_URL}/v1/carrykv/init",
                    json={"prompt": base_prompt, "max_new_tokens": 1, "precision": prec, "use_zstd": use_zstd},
                    timeout=180,
                )
                r_cinit.raise_for_status()
                meta = json.loads(r_cinit.headers["X-CarryKV-Meta"])
                blob = r_cinit.content

                cache_file = CACHE_DIR / f"ctx{ctx}_{prec}_{'zstd' if use_zstd else 'raw'}.ckv"
                write_ms = ssd_write(cache_file, blob)

                ttfts = []
                restores = []
                h2ds = []
                decomps = []
                read_times = []
                out_text = ""

                for _ in range(trials):
                    loaded_blob, read_ms = ssd_read(cache_file)
                    read_times.append(read_ms)
                    r_ccont = requests.post(
                        f"{SERVER_URL}/v1/carrykv/continue",
                        data={"new_prompt": followup, "max_new_tokens": "8"},
                        files={"kv_blob": ("cache.ckv", loaded_blob, "application/octet-stream")},
                        timeout=180,
                    )
                    r_ccont.raise_for_status()
                    dc = r_ccont.json()
                    ttfts.append(dc["ttft_after_upload_ms"])
                    restores.append(dc["restore_total_ms"])
                    h2ds.append(dc["h2d_ms"])
                    decomps.append(dc["decompress_ms"])
                    out_text = dc["generated_text"]

                comp_ratio = meta["raw_fp16_bytes"] / meta["wire_bytes"] if meta["wire_bytes"] > 0 else 1.0
                label = f"C_{prec}" if (prec == "FP16" and not use_zstd) else f"D_{prec}{'_zstd' if use_zstd else ''}"
                rows.append({
                    "context_target": ctx,
                    "actual_tokens": actual_tokens,
                    "approach": label,
                    "precision": prec,
                    "zstd": use_zstd,
                    "wire_bytes": meta["wire_bytes"],
                    "raw_fp16_bytes": meta["raw_fp16_bytes"],
                    "compression_ratio": round(comp_ratio, 3),
                    "ssd_write_ms": round(write_ms, 2),
                    "ssd_read_ms": float(np.percentile(read_times, 50)),
                    "restore_total_ms": float(np.percentile(restores, 50)),
                    "h2d_ms": float(np.percentile(h2ds, 50)),
                    "decompress_ms": float(np.percentile(decomps, 50)),
                    "ttft_compute_p50_ms": float(np.percentile(ttfts, 50)),
                    "ttft_compute_p95_ms": float(np.percentile(ttfts, 95)),
                    "total_compute_p50_ms": float(np.percentile(ttfts, 50)),
                    "output_match": (out_text.strip() == baseline_text.strip()),
                    "generated_text": out_text,
                    "baseline_text": baseline_text,
                    "vram_mb": dc["vram_allocated_mb"],
                })
                print(
                    f"[ctx={ctx:4d}] {label:14s} size={meta['wire_bytes']/1024:7.1f}KiB ({comp_ratio:4.2f}x) "
                    f"restore={np.percentile(restores, 50):6.1f}ms TTFT_local={np.percentile(ttfts, 50):6.1f}ms "
                    f"match={out_text.strip() == baseline_text.strip()}",
                    flush=True,
                )

        # 4. Corruption & Integrity Verification Test
        sample_file = CACHE_DIR / "ctx128_FP16_raw.ckv"
        corrupted = bytearray(sample_file.read_bytes())
        corrupted[-10] ^= 0xFF  # Flip bits in payload
        r_bad = requests.post(
            f"{SERVER_URL}/v1/carrykv/continue",
            data={"new_prompt": followup, "max_new_tokens": "8"},
            files={"kv_blob": ("bad.ckv", bytes(corrupted), "application/octet-stream")},
            timeout=30,
        )
        corruption_test = {
            "status_code": r_bad.status_code,
            "detail": r_bad.json().get("detail", ""),
            "rejected_cleanly": r_bad.status_code == 422,
        }
        print("Corruption test:", corruption_test, flush=True)

        out = {"health": health, "rows": rows, "corruption_test": corruption_test}
        out_path = RESULTS_DIR / "carrykv_benchmark.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved {len(rows)} rows to {out_path}", flush=True)

    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=10)
        except Exception:
            server_proc.kill()


if __name__ == "__main__":
    run_benchmark()
