# SPDX-License-Identifier: Apache-2.0
"""CPU replay of the top-k/top-p kernel that CUDA ranks run, for mixed tensor-parallel groups.

In a tensor-parallel group every rank samples for itself, so all ranks must keep exactly the same candidate set
at every step. Upstream's Triton kernel is not IEEE arithmetic on an NVIDIA GPU: division is x * MUFU.RCP(y), exp is
MUFU.EX2(x * log2 e), sqrt is MUFU.SQRT (hardware approximations), multiply-adds are fused by LLVM and by ptxas, and
sums run in the order of an 8-warp program. ``vllm_metal/cuda_parity`` holds a C port of the kernel that reproduces
all of that bit for bit (``gbtopk.c``, ``gbmath.c``, libdevice's logf as ``nv_host.ll``) plus the three hardware
functions as tables read from a GB10 (``mufu.npz``, ``sqrt.npz``; ``mufu_harvest.py`` / ``sqrt_harvest.py`` re-create
and verify them on a CUDA node).

Covered: the monolithic kernel of vLLM 0.35.0, i.e. every row with an active top-k (with or without top-p) at any
batch size, and top-p-only rows when the batch is larger than 64. Not covered: top-p-only rows at batch <= 64, which
CUDA ranks send through the separate "split" pipeline; `replay` reports those rows so the caller can warn.
"""
import ctypes
import os

import numpy as np
import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

_DIR = os.environ.get(
    "VLLM_METAL_TP_PARITY_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cuda_parity"),
)
_SPLIT_MAX_BATCH = 64  # vllm.v1.sample.ops.topk_topp_triton._SPLIT_MAX_BATCH
_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int32)
_lib = None
_keep: list = []
_failed = False


def available() -> bool:
    return _load() is not None


def _load():
    global _lib, _failed
    if _lib is not None or _failed:
        return _lib
    try:
        from vllm.v1.sample.ops import topk_topp_triton as upstream

        lib = ctypes.CDLL(os.path.join(_DIR, "libgbmath.dylib"))
        mufu = np.load(os.path.join(_DIR, "mufu.npz"))
        sqrt = np.load(os.path.join(_DIR, "sqrt.npz"))
        tabs = [np.ascontiguousarray(mufu[k], dtype=np.float32) for k in ("rcp", "ex2p", "ex2n")]
        sq = [np.ascontiguousarray(sqrt[k], dtype=np.float32) for k in ("s0", "s1")]
        pct = np.array(upstream._PERCENTILE_TO_STD_TABLE, dtype=np.float32)
        cdf = np.array(upstream._NORMAL_CDF_TO_SIGMA_TABLE, dtype=np.float32)
        _keep.extend(tabs + sq + [pct, cdf])
        lib.gb_set_tables(*[a.ctypes.data_as(_F) for a in tabs])
        lib.gb_set_sqrt_tables(*[a.ctypes.data_as(_F) for a in sq])
        lib.gb_topk_topp.restype = ctypes.c_int
        lib.gb_topk_topp.argtypes = [_F, ctypes.c_long, ctypes.c_long, _I, _F, ctypes.c_int, ctypes.c_float, _F, _F, _I]
        lib.pct, lib.cdf = pct, cdf
        _lib = lib
        logger.info("CUDA-parity top-k/top-p replay loaded from %s", _DIR)
    except Exception as exc:  # noqa: BLE001 - any failure means "not available"
        _failed = True
        logger.warning("CUDA-parity top-k/top-p replay unavailable (%s): %s", _DIR, exc)
    return _lib


def replay(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> np.ndarray | None:
    """Mask `logits` ([batch, vocab] fp32, any device) in place exactly as a CUDA rank would.

    Returns None when every row is handled, else a boolean array marking the rows that were left untouched because
    CUDA ranks route them through the split top-p pipeline (top-p-only rows at batch <= 64).
    """
    lib = _load()
    assert lib is not None
    batch, vocab = logits.shape
    host = logits.detach().to("cpu", torch.float32).contiguous().numpy()
    k_np = None if k is None else np.ascontiguousarray(k.detach().cpu().numpy(), dtype=np.int32)
    p_np = None if p is None else np.ascontiguousarray(p.detach().cpu().numpy(), dtype=np.float32)
    use_split = p_np is not None and batch <= _SPLIT_MAX_BATCH
    left = None
    if use_split:
        ponly = (p_np < 1.0) if k_np is None else ((k_np >= vocab) & (p_np < 1.0))
        if ponly.any():
            left = ponly
        if k_np is None:
            return left  # upstream runs only the split pipeline here; nothing for the monolithic kernel to do
    rc = lib.gb_topk_topp(
        host.ctypes.data_as(_F), batch, vocab,
        None if k_np is None else k_np.ctypes.data_as(_I),
        None if p_np is None else p_np.ctypes.data_as(_F),
        int(use_split), float("-inf"), lib.pct.ctypes.data_as(_F), lib.cdf.ctypes.data_as(_F), None,
    )
    if rc != 0:
        raise RuntimeError("gb_topk_topp failed")
    logits.copy_(torch.from_numpy(host))
    return left
