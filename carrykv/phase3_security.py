"""CarryKV Phase 3: Authenticated Block Codec (CKB2-SEC) & Security Audit Primitives.

Adds:
  - Model, tokenizer, and RoPE configuration fingerprint verification
  - Session authorization & monotonic turn/epoch binding
  - HMAC-SHA256 authenticated ownership over header + compressed KV payload
  - Clean rejection of tampered, replayed, or incompatible blocks
"""

import hashlib
import hmac
import json
import struct
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import zstandard as zstd

SEC_MAGIC = b"CKS3"


@dataclass(frozen=True)
class ModelFingerprint:
    model_id: str
    vocab_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    max_position_embeddings: int

    def digest(self) -> str:
        raw = (
            f"{self.model_id}|{self.vocab_size}|{self.num_layers}|"
            f"{self.num_kv_heads}|{self.head_dim}|{self.rope_theta}|{self.max_position_embeddings}"
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


class SecurityValidationError(ValueError):
    """Raised when block integrity, HMAC ownership, session, or model compatibility fails."""


def _compute_hmac(secret_key: bytes, header_canonical: bytes, wire_payload: bytes) -> str:
    mac = hmac.new(secret_key, digestmod=hashlib.sha256)
    mac.update(header_canonical)
    mac.update(wire_payload)
    return mac.hexdigest()


def encode_secure_block(
    k_slice: torch.Tensor,
    v_slice: torch.Tensor,
    block_hash: str,
    session_id: str,
    epoch: int,
    fingerprint: ModelFingerprint,
    secret_key: bytes,
    precision: str = "INT8",
    use_zstd: bool = True,
    group_size: int = 64,
) -> bytes:
    """Encode, compress, and HMAC-authenticate a KV block bound to session_id + epoch + model."""
    kv = torch.stack([k_slice, v_slice], dim=1)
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
        raise ValueError(f"Unsupported precision: {precision}")

    raw_payload = d_bytes + s_bytes
    wire_payload = zstd.ZstdCompressor(level=3).compress(raw_payload) if use_zstd else raw_payload
    payload_sha = hashlib.sha256(wire_payload).hexdigest()

    core_header = {
        "v": "CKB2-SEC",
        "block_hash": block_hash,
        "session_id": session_id,
        "epoch": epoch,
        "model_fp": fingerprint.digest(),
        "shape": shape,
        "precision": precision,
        "zstd": use_zstd,
        "group_size": group_size,
        "d_len": len(d_bytes),
        "s_len": len(s_bytes),
        "sha256": payload_sha,
    }
    core_bytes = json.dumps(core_header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tag = _compute_hmac(secret_key, core_bytes, wire_payload)
    full_header = {**core_header, "hmac": tag}
    hb = json.dumps(full_header, separators=(",", ":")).encode("utf-8")
    return SEC_MAGIC + struct.pack("<I", len(hb)) + hb + wire_payload


def decode_secure_block(
    blob: bytes,
    expected_session_id: str,
    expected_fingerprint: ModelFingerprint,
    secret_key: bytes,
    device: str,
    target_dtype: torch.dtype,
    min_epoch: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Verify HMAC, session, model/RoPE fingerprint, epoch, and SHA-256 before restoring."""
    if len(blob) < 8 or blob[:4] != SEC_MAGIC:
        raise SecurityValidationError("Invalid CKS3 magic header")
    hlen = struct.unpack("<I", blob[4:8])[0]
    if len(blob) < 8 + hlen:
        raise SecurityValidationError("Truncated block header")

    header = json.loads(blob[8 : 8 + hlen].decode("utf-8"))
    wire_payload = blob[8 + hlen :]

    # 1. Authenticate ownership & tamper resistance via constant-time HMAC check
    tag = header.pop("hmac", None)
    if not tag:
        raise SecurityValidationError("Missing HMAC tag")
    core_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_tag = _compute_hmac(secret_key, core_bytes, wire_payload)
    if not hmac.compare_digest(tag, expected_tag):
        raise SecurityValidationError("HMAC authentication failed (tampered or forged block)")

    # 2. Session authorization & replay protection
    if header.get("session_id") != expected_session_id:
        raise SecurityValidationError("Session authorization mismatch (cross-session replay blocked)")
    if header.get("epoch", -1) < min_epoch:
        raise SecurityValidationError("Stale epoch replay blocked")

    # 3. Model, tokenizer & RoPE compatibility
    if header.get("model_fp") != expected_fingerprint.digest():
        raise SecurityValidationError("Model/tokenizer/RoPE fingerprint mismatch")

    # 4. Payload SHA-256
    if hashlib.sha256(wire_payload).hexdigest() != header.get("sha256"):
        raise SecurityValidationError("Payload SHA-256 mismatch")

    raw = zstd.ZstdDecompressor().decompress(wire_payload) if header["zstd"] else wire_payload
    shape = tuple(header["shape"])
    d_bytes, s_bytes = raw[: header["d_len"]], raw[header["d_len"] :]
    if header["precision"] == "FP16":
        dev_kv = torch.from_numpy(np.frombuffer(d_bytes, dtype=np.float16).reshape(shape).copy()).to(
            device=device, dtype=target_dtype
        )
    else:
        gs = header["group_size"]
        ng = int(np.prod(shape)) // gs
        qd = torch.from_numpy(np.frombuffer(d_bytes, dtype=np.int8).reshape(shape).copy()).to(device)
        sd = torch.from_numpy(np.frombuffer(s_bytes, dtype=np.float16).reshape(ng, 1).copy()).to(
            device=device, dtype=target_dtype
        )
        dev_kv = (qd.reshape(ng, gs).to(target_dtype) * sd).reshape(shape)

    return dev_kv[:, 0], dev_kv[:, 1], header


def run_security_audit_tests() -> dict:
    """Self-test all security failure modes on synthetic KV tensors."""
    fp = ModelFingerprint("Qwen/Qwen2.5-1.5B-Instruct", 151936, 28, 2, 128, 1000000.0, 32768)
    fp_other = ModelFingerprint("Qwen/Qwen2.5-1.5B-Instruct", 151936, 28, 2, 128, 10000.0, 32768)
    key = b"cluster-secret-key-0123456789abcdef"
    k = torch.randn(2, 2, 16, 64)
    v = torch.randn(2, 2, 16, 64)
    blob = encode_secure_block(k, v, "blk0", "sess-A", 1, fp, key, "INT8", True, 64)

    results = {}
    # Valid decode
    kd, vd, hdr = decode_secure_block(blob, "sess-A", fp, key, "cpu", torch.float32, min_epoch=1)
    results["valid_restore"] = (kd.shape == k.shape and hdr["block_hash"] == "blk0")

    # 1. Payload bit-flip
    bad_payload = bytearray(blob)
    bad_payload[-5] ^= 0xFF
    try:
        decode_secure_block(bytes(bad_payload), "sess-A", fp, key, "cpu", torch.float32)
        results["payload_tamper_blocked"] = False
    except SecurityValidationError:
        results["payload_tamper_blocked"] = True

    # 2. Cross-session replay
    try:
        decode_secure_block(blob, "sess-B", fp, key, "cpu", torch.float32)
        results["cross_session_replay_blocked"] = False
    except SecurityValidationError:
        results["cross_session_replay_blocked"] = True

    # 3. Stale epoch replay
    try:
        decode_secure_block(blob, "sess-A", fp, key, "cpu", torch.float32, min_epoch=2)
        results["stale_epoch_blocked"] = False
    except SecurityValidationError:
        results["stale_epoch_blocked"] = True

    # 4. RoPE theta mismatch
    try:
        decode_secure_block(blob, "sess-A", fp_other, key, "cpu", torch.float32)
        results["rope_mismatch_blocked"] = False
    except SecurityValidationError:
        results["rope_mismatch_blocked"] = True

    # 5. Wrong HMAC key
    try:
        decode_secure_block(blob, "sess-A", fp, b"wrong-key", "cpu", torch.float32)
        results["forged_hmac_blocked"] = False
    except SecurityValidationError:
        results["forged_hmac_blocked"] = True

    return results


if __name__ == "__main__":
    print("Security audit:", run_security_audit_tests())
