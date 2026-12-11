"""CarryKV Phase 2: Content-Addressed Block KV Store & Three Synchronization Variants.

Implements:
  Variant 1: Full-cache upload on every continuation.
  Variant 2: Incremental block upload with content-addressed blocks.
  Variant 3: Hybrid caching (server-side hot-block retention + client-side durable storage).
"""

import hashlib
import json
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import zstandard as zstd
from transformers.cache_utils import DynamicCache

BLOCK_MAGIC = b"CKB2"


def compute_block_hash(prev_hash: str, token_ids: List[int]) -> str:
    """Content-addressed prefix hash: H(prev_hash || token_ids), matching vLLM APC semantics."""
    h = hashlib.sha256()
    h.update(prev_hash.encode("ascii"))
    h.update(np.asarray(token_ids, dtype=np.int32).tobytes())
    return h.hexdigest()[:32]


def encode_block(
    k_block: torch.Tensor,
    v_block: torch.Tensor,
    block_hash: str,
    precision: str = "FP16",
    use_zstd: bool = True,
    group_size: int = 64,
) -> bytes:
    """Encode a single KV block of shape (L, H_kv, block_len, d_h) into wire bytes."""
    kv = torch.stack([k_block, v_block], dim=1)  # (L, 2, H_kv, block_len, d_h)
    shape = list(kv.shape)
    if precision == "FP16":
        d_bytes = kv.to(torch.float16).contiguous().cpu().numpy().tobytes()
        s_bytes = b""
    elif precision == "INT8":
        flat = kv.float().reshape(-1, group_size)
        max_abs = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scales = (max_abs / 127.0).to(torch.float16)
        q = torch.round(flat / scales.float()).clamp(-127, 127).to(torch.int8)
        d_bytes = q.reshape(shape).contiguous().cpu().numpy().tobytes()
        s_bytes = scales.contiguous().cpu().numpy().tobytes()
    else:
        raise ValueError(f"Unsupported Phase 2 precision: {precision}")

    raw_payload = d_bytes + s_bytes
    if use_zstd:
        wire_payload = zstd.ZstdCompressor(level=3).compress(raw_payload)
        comp = "zstd"
    else:
        wire_payload = raw_payload
        comp = "none"

    sha = hashlib.sha256(wire_payload).hexdigest()
    header = {
        "block_hash": block_hash,
        "shape": shape,
        "precision": precision,
        "compression": comp,
        "group_size": group_size,
        "d_len": len(d_bytes),
        "s_len": len(s_bytes),
        "sha256": sha,
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return BLOCK_MAGIC + struct.pack("<I", len(hb)) + hb + wire_payload


def decode_block(blob: bytes, device: str, target_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Verify integrity and decode a wire block back to (k_block, v_block) on `device`."""
    assert blob[:4] == BLOCK_MAGIC, "Invalid block magic"
    hlen = struct.unpack("<I", blob[4:8])[0]
    header = json.loads(blob[8 : 8 + hlen].decode("utf-8"))
    wire_payload = blob[8 + hlen :]
    assert hashlib.sha256(wire_payload).hexdigest() == header["sha256"], "Block checksum mismatch"

    raw_payload = (
        zstd.ZstdDecompressor().decompress(wire_payload)
        if header["compression"] == "zstd"
        else wire_payload
    )
    shape = tuple(header["shape"])
    prec = header["precision"]
    gs = header["group_size"]
    d_bytes = raw_payload[: header["d_len"]]
    s_bytes = raw_payload[header["d_len"] :]

    if prec == "FP16":
        dev_kv = torch.from_numpy(np.frombuffer(d_bytes, dtype=np.float16).reshape(shape).copy()).to(
            device=device, dtype=target_dtype
        )
    elif prec == "INT8":
        num_elems = int(np.prod(shape))
        num_groups = num_elems // gs
        q_dev = torch.from_numpy(np.frombuffer(d_bytes, dtype=np.int8).reshape(shape).copy()).to(device)
        s_dev = torch.from_numpy(np.frombuffer(s_bytes, dtype=np.float16).reshape(num_groups, 1).copy()).to(
            device=device, dtype=target_dtype
        )
        dev_kv = (q_dev.reshape(num_groups, gs).to(target_dtype) * s_dev).reshape(shape)
    else:
        raise ValueError(prec)

    return dev_kv[:, 0], dev_kv[:, 1], header["block_hash"]


@dataclass
class WorkerStats:
    worker_id: str
    hits: int = 0
    misses: int = 0
    vram_blocks: int = 0


class WorkerHotCache:
    """Per-worker LRU + TTL hot-block cache for Variant 2/3."""

    def __init__(self, worker_id: str, max_blocks: int = 256, ttl_s: float = 300.0):
        self.worker_id = worker_id
        self.max_blocks = max_blocks
        self.ttl_s = ttl_s
        self.store: OrderedDict[str, Tuple[bytes, float]] = OrderedDict()

    def missing_hashes(self, requested_hashes: List[str], now_s: float) -> List[str]:
        missing = []
        for h in requested_hashes:
            entry = self.store.get(h)
            if entry is None or (now_s - entry[1]) > self.ttl_s:
                if entry is not None:
                    del self.store[h]
                missing.append(h)
            else:
                self.store.move_to_end(h)
        return missing

    def put_block(self, block_hash: str, blob: bytes, now_s: float):
        self.store[block_hash] = (blob, now_s)
        self.store.move_to_end(block_hash)
        while len(self.store) > self.max_blocks:
            self.store.popitem(last=False)

    def get_block(self, block_hash: str) -> Optional[bytes]:
        entry = self.store.get(block_hash)
        return entry[0] if entry is not None else None
