"""CarryKV Phase 2: Full-Conversation Lifecycle Simulator & Economic Model.

Uses measured Tesla T4 timings and byte sizes from results/t4_phase2.json
to evaluate Variant 1 (Full Upload), Variant 2 (Incremental Stateless), and
Variant 3 (Hybrid Hot-Block + Client Durable) across:
  - Contexts: 4K, 8K, 16K, 32K
  - Turns: 1, 5, 10, 20
  - Return intervals: 10s (hot), 3600s (cold eviction)
  - Topologies: single_worker, multi_worker_rr3 (3 workers round-robin)
  - Bandwidths: 50, 100, 200, 500 Mbps
  - Precisions: FP16, INT8 (+Zstd)
"""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
# Tesla T4 Cloud Pricing (e.g., AWS g4dn.xlarge / GCP T4)
T4_HOURLY_USD = 0.526
T4_VRAM_GB = 16.0
T4_PER_SEC_USD = T4_HOURLY_USD / 3600.0
VRAM_PER_GB_SEC_USD = T4_HOURLY_USD / (T4_VRAM_GB * 3600.0)
EGRESS_USD_PER_GB = 0.09  # Standard cloud internet egress
RTT_MS = 40.0
SYNC_OVERHEAD_MS = 12.0  # Manifest hash check RPC (1 RTT/header)


def net_ms(num_bytes: float, bw_mbps: float) -> float:
    if num_bytes <= 0:
        return 0.0
    return (num_bytes * 8.0 * 1.08) / (bw_mbps * 1000.0)


def simulate_conversation(
    bench_row: Dict,
    variant: str,
    turns: int,
    bw_mbps: float,
    precision: str,
    topology: str,
    return_interval_s: float,
    worker_ttl_s: float = 300.0,
    egress_usd_per_gb: float = EGRESS_USD_PER_GB,
) -> Dict:
    """Simulate a full conversation: Turn 0 (initial prefill) + `turns` continuations."""
    full_bytes_0 = bench_row["full"][precision]["bytes"]
    full_enc_ms = bench_row["full"][precision]["enc_ms"]
    full_dec_ms = bench_row["full"][precision]["dec_ms"]
    delta_bytes = bench_row["delta_80tok"][precision]["bytes"]
    delta_enc_ms = bench_row["delta_80tok"][precision]["enc_ms"]
    delta_dec_ms = bench_row["delta_80tok"][precision]["dec_ms"]
    inc_turn_ms = bench_row["inc_turn_p50_ms"]

    # Turn 0: Initial prefill (same for all variants)
    total_up_bytes = 0.0
    total_down_bytes = 0.0
    client_storage_bytes = 0.0
    server_compute_s = bench_row["init_prefill_ms"] / 1000.0
    server_vram_gb_sec = 0.0
    turn_latencies_ms: List[float] = []

    if variant == "V1_full_upload":
        # Turn 0 downloads full cache
        total_down_bytes += full_bytes_0
        client_storage_bytes = full_bytes_0
        server_compute_s += full_enc_ms / 1000.0
    else:
        # V2 & V3 download initial blocks (same size as full_bytes_0 + tiny manifest)
        total_down_bytes += full_bytes_0
        client_storage_bytes = full_bytes_0
        server_compute_s += full_enc_ms / 1000.0

    # Track per-worker hot block ownership for V3 (single_worker or 3-worker RR)
    num_workers = 1 if topology == "single_worker" else 3
    # worker_blocks[w] = set of turn_indices whose blocks are cached on worker w, plus last_seen_t
    worker_has_prefix = [False] * num_workers
    worker_last_t = [0.0] * num_workers
    worker_turns_cached = [set() for _ in range(num_workers)]

    # Turn 0 ran on Worker 0 at t = 0
    if variant == "V3_hybrid":
        worker_has_prefix[0] = True
        worker_last_t[0] = 0.0

    sim_t = 0.0
    for t in range(1, turns + 1):
        sim_t += return_interval_s
        w = 0 if topology == "single_worker" else (t % num_workers)
        cur_full_bytes = full_bytes_0 + (t - 1) * delta_bytes

        if variant == "V1_full_upload":
            # Upload full cache, server decodes full cache, processes new tokens, encodes & returns full cache
            up_b = cur_full_bytes
            down_b = cur_full_bytes + delta_bytes
            t_up = RTT_MS + net_ms(up_b, bw_mbps)
            t_sync = 0.0
            t_rest = full_dec_ms
            t_comp = inc_turn_ms
            t_down_enc = full_enc_ms
            t_down_net = net_ms(down_b, bw_mbps)
            client_storage_bytes = down_b  # Overwrites previous full cache

        elif variant == "V2_incremental_stateless":
            # Stateless workers hold NO hot blocks across turns; client must upload all missing blocks,
            # BUT server only returns the newly generated delta block (80 tokens)!
            up_b = cur_full_bytes
            down_b = delta_bytes
            t_up = RTT_MS + SYNC_OVERHEAD_MS + net_ms(up_b, bw_mbps)
            t_sync = SYNC_OVERHEAD_MS
            t_rest = full_dec_ms
            t_comp = inc_turn_ms
            t_down_enc = delta_enc_ms
            t_down_net = net_ms(down_b, bw_mbps)
            client_storage_bytes += delta_bytes  # Append-only block store

        elif variant == "V3_hybrid":
            # Check if worker w still has blocks within TTL
            is_hot = (sim_t - worker_last_t[w]) <= worker_ttl_s
            if not is_hot:
                worker_has_prefix[w] = False
                worker_turns_cached[w].clear()

            missing_bytes = 0.0
            missing_dec_ms = 0.0
            if not worker_has_prefix[w]:
                missing_bytes += full_bytes_0
                missing_dec_ms += full_dec_ms
            missing_turns = (t - 1) - len(worker_turns_cached[w])
            if missing_turns > 0:
                missing_bytes += missing_turns * delta_bytes
                missing_dec_ms += missing_turns * delta_dec_ms

            up_b = missing_bytes + 256  # + manifest hashes
            down_b = delta_bytes
            t_sync = SYNC_OVERHEAD_MS
            t_up = RTT_MS + t_sync + net_ms(up_b, bw_mbps)
            t_rest = missing_dec_ms
            t_comp = inc_turn_ms
            t_down_enc = delta_enc_ms
            t_down_net = net_ms(down_b, bw_mbps)
            client_storage_bytes += delta_bytes

            # Update worker w hot cache
            worker_has_prefix[w] = True
            worker_turns_cached[w] = set(range(1, t + 1))
            worker_last_t[w] = sim_t
            # Server VRAM occupancy for hot blocks during active TTL window
            vram_gb = (cur_full_bytes / (1024**3))
            server_vram_gb_sec += vram_gb * min(return_interval_s, worker_ttl_s)
        else:
            raise ValueError(variant)

        total_up_bytes += up_b
        total_down_bytes += down_b
        server_compute_s += (t_rest + t_comp + t_down_enc) / 1000.0
        # User-perceived continuation latency = Upload + Restore + Incremental Compute (+ first-token ready)
        turn_latencies_ms.append(t_up + t_rest + t_comp)

    total_bytes = total_up_bytes + total_down_bytes
    c_compute = server_compute_s * T4_PER_SEC_USD
    c_network = (total_down_bytes / (1024**3)) * egress_usd_per_gb
    c_storage = server_vram_gb_sec * VRAM_PER_GB_SEC_USD
    c_total = c_compute + c_network + c_storage

    return {
        "ctx_target": bench_row["ctx_target"],
        "actual_tokens": bench_row["actual_tokens"],
        "variant": variant,
        "turns": turns,
        "bw_mbps": bw_mbps,
        "precision": precision,
        "topology": topology,
        "return_interval_s": return_interval_s,
        "total_upload_mb": round(total_up_bytes / 1e6, 3),
        "total_download_mb": round(total_down_bytes / 1e6, 3),
        "total_transfer_mb": round(total_bytes / 1e6, 3),
        "client_storage_mb": round(client_storage_bytes / 1e6, 3),
        "p50_turn_ms": round(float(np.percentile(turn_latencies_ms, 50)), 2),
        "p95_turn_ms": round(float(np.percentile(turn_latencies_ms, 95)), 2),
        "p99_turn_ms": round(float(np.percentile(turn_latencies_ms, 99)), 2),
        "turn_std_ms": round(float(np.std(turn_latencies_ms)), 2),
        "cost_compute_usd": round(c_compute, 6),
        "cost_network_usd": round(c_network, 6),
        "cost_storage_usd": round(c_storage, 6),
        "cost_total_usd": round(c_total, 6),
    }


def main():
    p2 = json.loads((RESULTS_DIR / "t4_phase2.json").read_text(encoding="utf-8"))
    rows = []
    for brow in p2["benchmarks"]:
        for variant in ("V1_full_upload", "V2_incremental_stateless", "V3_hybrid"):
            for turns in (1, 5, 10, 20):
                for bw in (50, 100, 200, 500):
                    for prec in ("FP16", "INT8"):
                        for topo in ("single_worker", "multi_worker_rr3"):
                            for iv in (10.0, 3600.0):
                                rows.append(simulate_conversation(brow, variant, turns, bw, prec, topo, iv))

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "phase2_lifecycle_grid.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} lifecycle simulations to {out_csv}")

    # Summary: 20 turns, 100 Mbps, INT8, 10s vs 3600s
    sub = df[(df["turns"] == 20) & (df["bw_mbps"] == 100) & (df["precision"] == "INT8") & (df["ctx_target"].isin([4096, 32768]))]
    piv = sub.pivot_table(index=["ctx_target", "topology", "return_interval_s"], columns="variant", values=["total_transfer_mb", "p50_turn_ms", "p95_turn_ms", "p99_turn_ms", "cost_total_usd"])
    print("\n=== Phase 2 Summary (20 turns, 100 Mbps, INT8+Zstd) ===")
    print(piv.to_string())


if __name__ == "__main__":
    main()
