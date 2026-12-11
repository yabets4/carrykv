"""User-Centric Mathematical Cost Model for Project CarryKV.

Implements:
    C_total = C_compute + C_network + C_storage + C_restoration + lambda * T_user

Compares Approaches A, B, C, D across context lengths, bandwidths,
return intervals, precisions, and hardware profiles.
"""

from dataclasses import dataclass
from typing import Dict, List, Literal

from carrykv.calculator import (
    MODELS,
    ModelArch,
    kv_cache_bytes,
    transfer_time_seconds,
)

Approach = Literal["A_server_retain", "B_server_recompute", "C_client_uncompressed", "D_client_compressed"]


@dataclass(frozen=True)
class InfraPricing:
    name: str
    gpu_hourly_usd: float
    gpu_vram_gb: float
    egress_usd_per_gb: float       # Server -> Client (Turn 1 export)
    ingress_usd_per_gb: float      # Client -> Server (Turn 2 upload; $0 on major clouds)
    client_storage_usd_per_gb_month: float
    pcie_h2d_gbps: float           # Host-to-Device PCIe bandwidth (GB/s)
    nvme_gbps: float               # Local NVMe read bandwidth (for reference)
    rtt_s: float = 0.040           # 40ms WAN RTT

    @property
    def gpu_per_sec_usd(self) -> float:
        return self.gpu_hourly_usd / 3600.0

    @property
    def vram_per_gb_sec_usd(self) -> float:
        """Opportunity cost of occupying 1 GB of GPU VRAM for 1 second."""
        return self.gpu_hourly_usd / (self.gpu_vram_gb * 3600.0)


H100_CLOUD = InfraPricing(
    name="Cloud H100 (80GB, Standard Egress)",
    gpu_hourly_usd=2.50,
    gpu_vram_gb=80.0,
    egress_usd_per_gb=0.09,
    ingress_usd_per_gb=0.00,
    client_storage_usd_per_gb_month=0.02,
    pcie_h2d_gbps=25.0,   # PCIe Gen4/5 effective H2D
    nvme_gbps=7.0,
)

A100_CLOUD = InfraPricing(
    name="Cloud A100 (80GB, Standard Egress)",
    gpu_hourly_usd=1.50,
    gpu_vram_gb=80.0,
    egress_usd_per_gb=0.09,
    ingress_usd_per_gb=0.00,
    client_storage_usd_per_gb_month=0.02,
    pcie_h2d_gbps=20.0,
    nvme_gbps=5.0,
)

EDGE_GPU = InfraPricing(
    name="Consumer/Edge GPU (e.g. GTX/T4-class)",
    gpu_hourly_usd=0.35,
    gpu_vram_gb=16.0,
    egress_usd_per_gb=0.01,
    ingress_usd_per_gb=0.00,
    client_storage_usd_per_gb_month=0.02,
    pcie_h2d_gbps=8.0,
    nvme_gbps=3.0,
)


@dataclass
class CostBreakdown:
    approach: str
    model: str
    context_tokens: int
    bandwidth_mbps: float
    return_interval_s: float
    precision: str
    compression_ratio: float
    lambda_usd_per_s: float
    c_compute_usd: float
    c_network_usd: float
    c_storage_usd: float
    c_restoration_usd: float
    t_user_s: float
    c_user_time_usd: float
    c_total_usd: float
    kv_payload_bytes: float

    @property
    def cost_per_1000_usd(self) -> float:
        return self.c_total_usd * 1000.0


def evaluate_approach(
    approach: Approach,
    model: ModelArch,
    context_tokens: int,
    bandwidth_mbps: float,
    return_interval_s: float,
    pricing: InfraPricing = H100_CLOUD,
    precision: str = "FP16",
    compression_ratio: float = 1.0,
    lambda_usd_per_s: float = 0.0,
    new_tokens: int = 16,
    prefill_tps_override: float = None,
) -> CostBreakdown:
    """Evaluate C_total and T_user for one continuation under a given approach."""
    prefill_tps = prefill_tps_override or model.h100_prefill_tps
    # Incremental processing time for the new user message (small constant)
    t_new_prefill = new_tokens / prefill_tps
    # Time to first visible token after prefill/restore
    t_decode_first = 0.015  # ~15 ms decode step on datacenter GPU

    kv_fp16_bytes = kv_cache_bytes(model, context_tokens, "FP16", 1.0)
    kv_fp16_gb = kv_fp16_bytes / (1024**3)

    if approach == "A_server_retain":
        # Kept in GPU VRAM during return_interval_s
        c_compute = pricing.gpu_per_sec_usd * (t_new_prefill + t_decode_first)
        c_network = 0.0
        c_storage = pricing.vram_per_gb_sec_usd * kv_fp16_gb * return_interval_s
        c_restoration = 0.0
        t_user = pricing.rtt_s + t_new_prefill + t_decode_first
        payload = 0.0

    elif approach == "B_server_recompute":
        # Evicted; full prefix recomputed on return
        # Include quadratic attention penalty for >8K tokens (approx 1 + (N/32768)*0.35)
        quad_factor = 1.0 + (context_tokens / 32768.0) * 0.35
        t_prefill_full = (context_tokens / prefill_tps) * quad_factor
        c_compute = pricing.gpu_per_sec_usd * (t_prefill_full + t_new_prefill + t_decode_first)
        c_network = 0.0
        c_storage = 0.0
        c_restoration = 0.0
        t_user = pricing.rtt_s + t_prefill_full + t_new_prefill + t_decode_first
        payload = 0.0

    elif approach in ("C_client_uncompressed", "D_client_compressed"):
        prec = "FP16" if approach == "C_client_uncompressed" else precision
        comp = 1.0 if approach == "C_client_uncompressed" else compression_ratio
        payload = kv_cache_bytes(model, context_tokens, prec, comp)
        payload_gb = payload / (1024**3)

        # Network transfer time on Turn 2 (client -> server upload)
        t_upload = transfer_time_seconds(payload, bandwidth_mbps)
        # Restoration: H2D PCIe copy + deserialization/decompression overhead
        t_h2d = payload_gb / pricing.pcie_h2d_gbps
        t_decomp = 0.0 if approach == "C_client_uncompressed" else (0.002 + 0.0000015 * context_tokens)
        t_restore = t_h2d + t_decomp + 0.002  # +2ms integrity/metadata check

        c_compute = pricing.gpu_per_sec_usd * (t_new_prefill + t_decode_first)
        # Turn 1 egress + Turn 2 ingress
        c_network = payload_gb * (pricing.egress_usd_per_gb + pricing.ingress_usd_per_gb)
        # Client SSD storage amortized over return_interval_s (1 month = 2,592,000 s)
        c_storage = payload_gb * pricing.client_storage_usd_per_gb_month * (return_interval_s / 2_592_000.0)
        c_restoration = pricing.gpu_per_sec_usd * t_restore
        t_user = pricing.rtt_s + t_upload + t_restore + t_new_prefill + t_decode_first

    else:
        raise ValueError(f"Unknown approach: {approach}")

    c_user_time = lambda_usd_per_s * t_user
    c_total = c_compute + c_network + c_storage + c_restoration + c_user_time

    return CostBreakdown(
        approach=approach,
        model=model.name,
        context_tokens=context_tokens,
        bandwidth_mbps=bandwidth_mbps,
        return_interval_s=return_interval_s,
        precision=precision if approach == "D_client_compressed" else "FP16",
        compression_ratio=compression_ratio if approach == "D_client_compressed" else 1.0,
        lambda_usd_per_s=lambda_usd_per_s,
        c_compute_usd=c_compute,
        c_network_usd=c_network,
        c_storage_usd=c_storage,
        c_restoration_usd=c_restoration,
        t_user_s=t_user,
        c_user_time_usd=c_user_time,
        c_total_usd=c_total,
        kv_payload_bytes=payload,
    )


def run_grid_analysis() -> List[Dict[str, object]]:
    """Sweep all requested dimensions and return rows for analysis."""
    contexts = [128, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    bandwidths = [5, 10, 25, 50, 100, 500, 1000]
    intervals = [10, 60, 300, 1800, 3600, 86400]
    results = []
    model = MODELS["llama3.1-8b"]
    for ctx in contexts:
        for bw in bandwidths:
            for iv in intervals:
                for app in ("A_server_retain", "B_server_recompute", "C_client_uncompressed", "D_client_compressed"):
                    # For D, test INT4 + zstd (~4x) and KVTC-20x
                    if app == "D_client_compressed":
                        res_int4 = evaluate_approach(app, model, ctx, bw, iv, H100_CLOUD, "INT4", 1.15, 0.0)
                        res_kvtc = evaluate_approach(app, model, ctx, bw, iv, H100_CLOUD, "FP16", 20.0, 0.0)
                        for label, r in [("D_client_INT4", res_int4), ("D_client_KVTC20x", res_kvtc)]:
                            results.append({
                                "approach": label,
                                "context_tokens": ctx,
                                "bandwidth_mbps": bw,
                                "return_interval_s": iv,
                                "t_user_ms": r.t_user_s * 1000.0,
                                "c_infra_per_1k_usd": (r.c_total_usd - r.c_user_time_usd) * 1000.0,
                                "c_network_per_1k_usd": r.c_network_usd * 1000.0,
                                "c_storage_per_1k_usd": r.c_storage_usd * 1000.0,
                                "c_compute_per_1k_usd": r.c_compute_usd * 1000.0,
                                "c_restore_per_1k_usd": r.c_restoration_usd * 1000.0,
                            })
                    else:
                        r = evaluate_approach(app, model, ctx, bw, iv, H100_CLOUD, "FP16", 1.0, 0.0)
                        results.append({
                            "approach": app,
                            "context_tokens": ctx,
                            "bandwidth_mbps": bw,
                            "return_interval_s": iv,
                            "t_user_ms": r.t_user_s * 1000.0,
                            "c_infra_per_1k_usd": (r.c_total_usd - r.c_user_time_usd) * 1000.0,
                            "c_network_per_1k_usd": r.c_network_usd * 1000.0,
                            "c_storage_per_1k_usd": r.c_storage_usd * 1000.0,
                            "c_compute_per_1k_usd": r.c_compute_usd * 1000.0,
                            "c_restore_per_1k_usd": r.c_restoration_usd * 1000.0,
                        })
    return results


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame(run_grid_analysis())
    print("Grid rows:", len(df))
    # Show 8K context, 100 Mbps, across return intervals
    sub = df[(df["context_tokens"] == 8192) & (df["bandwidth_mbps"] == 100)]
    piv = sub.pivot(index="return_interval_s", columns="approach", values="c_infra_per_1k_usd")
    print("\n=== Infra Cost per 1,000 Continuations ($ USD) | Llama-3.1-8B | 8K ctx | 100 Mbps ===")
    print(piv.to_string(float_format=lambda x: f"${x:,.4f}"))
    sub_lat = df[(df["context_tokens"] == 8192) & (df["return_interval_s"] == 300)]
    piv_lat = sub_lat.pivot(index="bandwidth_mbps", columns="approach", values="t_user_ms")
    print("\n=== User Latency T_user (ms) | Llama-3.1-8B | 8K ctx | 5m interval ===")
    print(piv_lat.to_string(float_format=lambda x: f"{x:,.1f}"))
