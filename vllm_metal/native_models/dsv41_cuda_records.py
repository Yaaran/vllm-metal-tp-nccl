# SPDX-License-Identifier: Apache-2.0
"""Decode DeepSeek V4.1 cache records written by vLLM's CUDA backend.

vLLM (CUDA, 584-byte "fp8_ds_mla" records) keeps, per kv-source layer, one
compressed-KV row and one indexer key per ``compress_ratio`` tokens. A
compressed-KV page (one KV block: 32 rows at ratio 2, 64 at ratio 1) is
segregated: all rows' values, then all rows' scales. Indexer keys are stored
one row per page, so each key is followed by its own scale (checked against
chunks stored by vLLM 0.35.0 on SM120).

  compressed KV row, 584 B:
      448 x fp8 e4m3   no-position dims, one power-of-two scale per 64 dims
      64  x bf16       position dims, already rotated (128 B)
      7 x UE8M0 scale bytes + 1 pad
  indexer key, 132 B:
      128 x fp8 e4m3 with one float32 scale for the row

The functions here turn such pages into float rows. The MLX side re-packs them
in its own (4-bit) layout.
"""

from __future__ import annotations

import numpy as np

KV_RECORD_BYTES = 584
KV_VALUE_BYTES = 576
KV_NOPE_DIM = 448
KV_ROPE_DIM = 64
KV_QUANT_BLOCK = 64
INDEX_RECORD_BYTES = 132
INDEX_DIM = 128


def _e4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint32)
    sign = np.where(codes & 0x80, -1.0, 1.0)
    exponent = ((codes >> 3) & 0xF).astype(np.int32)
    mantissa = (codes & 0x7).astype(np.float64)
    normal = (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    subnormal = (mantissa / 8.0) * np.exp2(-6.0)
    table = sign * np.where(exponent == 0, subnormal, normal)
    # 0x7F / 0xFF are NaN in e4m3; the writer never stores them.
    table[[0x7F, 0xFF]] = 0.0
    return table.astype(np.float32)


_E4M3 = _e4m3_table()


def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)


def decode_kv_pages(pages: np.ndarray, rows_per_page: int) -> np.ndarray:
    """``pages``: uint8, any shape holding whole pages of ``rows_per_page`` rows.

    Returns float32 ``[rows, 512]`` in row order.
    """
    page_bytes = rows_per_page * KV_RECORD_BYTES
    flat = np.ascontiguousarray(pages, dtype=np.uint8).reshape(-1, page_bytes)
    n_pages = flat.shape[0]
    values = flat[:, : rows_per_page * KV_VALUE_BYTES].reshape(
        n_pages * rows_per_page, KV_VALUE_BYTES
    )
    scales = flat[:, rows_per_page * KV_VALUE_BYTES :].reshape(
        n_pages * rows_per_page, 8
    )
    blocks = KV_NOPE_DIM // KV_QUANT_BLOCK
    nope = _E4M3[values[:, :KV_NOPE_DIM]].reshape(-1, blocks, KV_QUANT_BLOCK)
    nope = nope * np.exp2(scales[:, :blocks].astype(np.float32) - 127.0)[..., None]
    rope_raw = np.ascontiguousarray(values[:, KV_NOPE_DIM:]).view("<u2")
    rope = _bf16_to_f32(rope_raw)
    return np.concatenate([nope.reshape(-1, KV_NOPE_DIM), rope], axis=1)


def decode_index_pages(pages: np.ndarray, rows_per_page: int = 1) -> np.ndarray:
    """Indexer-key pages to float32 ``[rows, 128]`` (fp8 values, fp32 row scale)."""
    page_bytes = rows_per_page * INDEX_RECORD_BYTES
    flat = np.ascontiguousarray(pages, dtype=np.uint8).reshape(-1, page_bytes)
    n_pages = flat.shape[0]
    values = flat[:, : rows_per_page * INDEX_DIM].reshape(-1, INDEX_DIM)
    scales = np.ascontiguousarray(flat[:, rows_per_page * INDEX_DIM :]).view("<f4")
    return _E4M3[values] * scales.reshape(n_pages * rows_per_page, 1)
