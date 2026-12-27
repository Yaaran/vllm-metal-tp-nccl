# SPDX-License-Identifier: Apache-2.0
"""Read DeepSeek V4.1 compressed history that a CUDA vLLM stored in LMCache.

A CUDA vLLM with the LMCache MP connector (engine-driven transfer) stores, per
256-token chunk, the compressed-KV rows and indexer keys of the kv-source
layers; nothing else of this model's state is cacheable. Those rows are the
same on every tensor-parallel rank, and only rank 0 stores them. This reader
registers a context with the same layout the writers use, looks the prompt's
chunks up under rank 0's key, and returns the rows as floats.

The server keeps one layout per (model name, world size) and a registration
replaces it, so the layout below must stay equal to what vLLM 0.35.0 registers
for this model (block size 64, SM120 584-byte records).
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm.logger import init_logger

from vllm_metal.native_models import dsv41_cuda_records as records

logger = init_logger(__name__)

CHUNK_TOKENS = 256
# (layers, record bytes, slots per chunk, model layers) in the writers' group order.
_GROUPS = (
    ("kv", (2, 8, 14), records.KV_RECORD_BYTES, 128),
    ("index", (2, 8, 14), records.INDEX_RECORD_BYTES, 128),
    ("kv", (20,), records.KV_RECORD_BYTES, 256),
    ("index", (20,), records.INDEX_RECORD_BYTES, 256),
)
# Rows per compressed-KV page: a 64-token block at ratio 2 and at ratio 1.
_KV_ROWS_PER_PAGE = {128: 32, 256: 64}


@dataclass
class PrefillHit:
    tokens: int
    kv: dict[int, np.ndarray]
    index: dict[int, np.ndarray]
    seconds: float


# A miss this long after the last registration triggers one re-registration.
_REREGISTER_AFTER = 30.0


class LMCachePrefillSource:
    def __init__(self, server: str, model_name: str, world_size: int) -> None:
        self._server = server if "://" in server else "grpc://" + server
        self._model_name = model_name
        self._world = world_size
        self._timeout = 20.0
        self._lock = threading.Lock()
        self._client: Any = None
        self._ctx: Any = None
        self._iid = 2_000_000_000 + os.getpid() % 100_000_000

    @classmethod
    def from_env(cls) -> LMCachePrefillSource | None:
        server = os.environ.get("VLLM_METAL_DSV41_PREFILL_LMCACHE")
        if not server:
            return None
        return cls(
            server,
            os.environ.get("VLLM_METAL_DSV41_PREFILL_MODEL", ""),
            int(os.environ.get("VLLM_METAL_DSV41_PREFILL_WORLD", "1")),
        )

    def _connect(self) -> None:
        self._connected_at = time.monotonic()
        import torch
        from lmcache.v1.client.transfer_context.base import (
            create_engine_driven_context,
        )
        from lmcache.v1.client.transport.grpc_impl import create_request_client
        from lmcache.v1.common.api import MemoryLayoutDesc
        from lmcache.v1.common.custom_types import (
            GroupLayout,
            RegisterEngineDrivenContextPayload,
        )
        from lmcache.v1.common.transfer_context import EngineDrivenContextMetadata

        payload = RegisterEngineDrivenContextPayload(
            instance_id=self._iid,
            model_name=self._model_name,
            world_size=self._world,
            block_size=32,
            num_layers=51,
            hidden_dim_size=records.KV_RECORD_BYTES,
            dtype_str="uint8",
            use_mla=True,
            chunk_size=CHUNK_TOKENS,
            num_physical_slots=CHUNK_TOKENS,
            group_layouts=[
                GroupLayout(
                    num_layers=len(layers),
                    hidden_dim_size=width,
                    dtype_str="uint8",
                    tokens_per_block=64,
                    num_physical_slots=slots,
                    window_tokens=CHUNK_TOKENS,
                    kv_size=1,
                    window_chunks=0,
                    recurrent=False,
                )
                for _, layers, width, slots in _GROUPS
            ],
        )
        layouts = [
            MemoryLayoutDesc(
                shapes=[torch.Size([len(layers), slots, width])], dtypes=[torch.uint8]
            )
            for _, layers, width, slots in _GROUPS
        ]
        client = create_request_client(self._server)
        client.register_kv_cache_engine_driven_context(payload).result(
            timeout=self._timeout
        )
        meta = EngineDrivenContextMetadata(
            layout_desc=layouts[0], block_size=32, use_mla=True, group_layouts=layouts
        )
        self._ctx = create_engine_driven_context(
            meta, client, self._timeout, shm_name="", pool_size=0
        )
        self._layouts = layouts
        self._client = client
        logger.info(
            "DeepSeek V4.1 prefill source: LMCache %s, model %r, world %d",
            self._server,
            self._model_name,
            self._world,
        )

    def fetch(self, tokens: list[int]) -> PrefillHit | None:
        """Rows for the longest stored whole-chunk prefix of *tokens*, if any."""
        chunks = len(tokens) // CHUNK_TOKENS
        if chunks < 1:
            return None
        with self._lock:
            if self._client is None:
                self._connect()
            started = time.perf_counter()
            try:
                hit = self._fetch(tokens, chunks)
            except Exception:
                # The server may have restarted: register again on the next request.
                self._client = None
                raise
            if hit is None and time.monotonic() - self._connected_at > _REREGISTER_AFTER:
                # A restarted server answers lookups with a miss until this
                # reader registers again: do that at most once per interval.
                try:
                    self._drop()
                    self._connect()
                    hit = self._fetch(tokens, chunks)
                except Exception:
                    self._client = None
                    raise
            if hit is not None:
                hit.seconds = time.perf_counter() - started
            return hit

    def _drop(self) -> None:
        """Unregister and close the client, ignoring a server that forgot us."""
        client, self._client = self._client, None
        if client is None:
            return
        try:
            self._ctx.close()
            client.unregister_kv_cache_engine_driven_context(self._iid).result(
                timeout=self._timeout
            )
        except Exception:  # noqa: BLE001
            pass
        finally:
            client.close()

    def covers(self, tokens: list[int]) -> bool:
        """Whether every whole chunk of *tokens* is stored (nothing is fetched)."""
        from lmcache.v1.common.custom_types import IPCCacheServerKey

        chunks = len(tokens) // CHUNK_TOKENS
        if chunks < 1:
            return False
        with self._lock:
            if self._client is None:
                self._connect()
            client, timeout = self._client, self._timeout
            rid = "dsv41-mlx-" + uuid.uuid4().hex[:12]
            key = IPCCacheServerKey.from_token_ids(
                self._model_name,
                self._world,
                0,
                tokens[: chunks * CHUNK_TOKENS],
                0,
                chunks * CHUNK_TOKENS,
                rid,
            )
            try:
                client.lookup(key, self._world).result(timeout=timeout)
                found = client.wait_prefetch_status(rid, timeout).result(
                    timeout=timeout + 5
                )
                if found:
                    client.free_lookup_locks(key, self._world).result(timeout=timeout)
                client.end_session(rid).result(timeout=timeout)
            except Exception:
                self._client = None
                raise
            return (found or 0) // CHUNK_TOKENS == chunks

    def _fetch(self, tokens: list[int], chunks: int) -> PrefillHit | None:
        from lmcache.v1.common.custom_types import IPCCacheServerKey

        client, timeout = self._client, self._timeout
        rid = "dsv41-mlx-" + uuid.uuid4().hex[:12]

        def key(n: int) -> Any:
            # Rank 0 is the only writer of these rank-replicated groups.
            return IPCCacheServerKey.from_token_ids(
                self._model_name,
                self._world,
                0,
                tokens[: n * CHUNK_TOKENS],
                0,
                n * CHUNK_TOKENS,
                rid,
            )

        try:
            while chunks:
                k = key(chunks)
                client.lookup(k, self._world).result(timeout=timeout)
                found = client.wait_prefetch_status(rid, timeout).result(
                    timeout=timeout + 5
                )
                found_chunks = (found or 0) // CHUNK_TOKENS
                if found_chunks == chunks:
                    break
                if found:
                    client.free_lookup_locks(k, self._world).result(timeout=timeout)
                chunks = found_chunks
            if not chunks:
                return None
            expected = [(d.shapes[0], d.dtypes[0], chunks) for d in self._layouts]
            with self._ctx.transfer_guard():
                groups = self._ctx.prepare_retrieve_multigroup(
                    k, self._iid, expected, [0] * len(_GROUPS)
                )
                ok = groups is not None and all(
                    idx == list(range(chunks)) for idx, _ in groups
                )
                raw = (
                    [np.stack([t.numpy().copy() for t in ts]) for _, ts in groups]
                    if ok
                    else None
                )
                self._ctx.commit_retrieve(k, self._iid, not ok)
            if raw is None:
                return None
        finally:
            client.end_session(rid).result(timeout=timeout)

        hit = PrefillHit(tokens=chunks * CHUNK_TOKENS, kv={}, index={}, seconds=0.0)
        for (kind, layers, _width, slots), data in zip(_GROUPS, raw, strict=True):
            # data: [chunks, layers, slots, record bytes]
            for i, layer in enumerate(layers):
                per_layer = data[:, i]
                if kind == "kv":
                    hit.kv[layer] = records.decode_kv_pages(
                        per_layer, _KV_ROWS_PER_PAGE[slots]
                    )
                else:
                    hit.index[layer] = records.decode_index_pages(per_layer)
        return hit

    def close(self) -> None:
        with self._lock:
            if self._client is None:
                return
            try:
                self._ctx.close()
                self._client.unregister_kv_cache_engine_driven_context(
                    self._iid
                ).result(timeout=self._timeout)
            except Exception:  # noqa: BLE001
                logger.warning("DeepSeek V4.1 prefill source: unregister failed")
            finally:
                self._client.close()
                self._client = None
