# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 hosted through oMLX's MLX implementation.

The architecture (sliding-window attention over compressed latents, a sparse
indexer, Engram n-gram tables, MoE) does not fit the paged attention runtimes,
which replace standard K/V attention. Here the model keeps its own cache
objects, one list per request, and is called as it is.

The engine still plans and allocates a paged KV pool, from a small stand-in
geometry (one layer, one head), so scheduling, block tables and admission work
unchanged. Nothing is stored in that pool: the block table only identifies the
request (its first block id), and the per-segment offset says whether the
segment starts a request.

Limits: text only; requests are run one after another within a step; no prefix
caching (the native cache cannot be rewound or shared); no KV connector.

Prefill hand-off: with VLLM_METAL_DSV41_PREFILL_LMCACHE (server),
VLLM_METAL_DSV41_PREFILL_MODEL (the writer's model string) and
VLLM_METAL_DSV41_PREFILL_WORLD (its tensor-parallel size) set, a new request
adopts the compressed history a CUDA vLLM stored for the same prompt and only
runs the tokens after the last stored chunk boundary minus one window. Every
scheduled prefill segment is looked up, so a long prompt is adopted piece by
piece while --max-num-batched-tokens bounds the per-step logits table.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from vllm.logger import init_logger

from vllm_metal.attention.context import get_context

logger = init_logger(__name__)

MODEL_TYPE = "deepseek_v41_native"
_CONFIG_KEY = "omlx_deepseek_v41"
# Test hook: keep only the first N decoder layers (wrong output, fast load).
_PROBE_LAYERS_ENV = "VLLM_METAL_DSV41_PROBE_LAYERS"
# Tokens fed to the model per call during prefill.
_PREFILL_PIECE = 512
# Shortest prefill segment worth a lookup in the prefill source.
_ADOPT_MIN_SEGMENT = 256
# Tokens per stored chunk of the prefill source.
_CHUNK_TOKENS = 256
# Draft depth for the checkpoint's DSpark stages (0 = off): the stages draft a
# block of tokens and one target forward verifies them. Greedy drafting; the
# token closing each block is still sampled by the engine from real logits.
_DSPARK_ENV = "VLLM_METAL_DSV41_DSPARK"
# Seconds of idle after which a one-token forward keeps the model warm (0 = off).
_KEEP_WARM_ENV = "VLLM_METAL_DSV41_KEEP_WARM"


def is_native_checkpoint(model_path: str | os.PathLike[str]) -> bool:
    """Whether *model_path* is a local checkpoint in oMLX's V4.1 format."""
    config_file = Path(model_path) / "config.json"
    if not config_file.is_file():
        return False
    try:
        config = json.loads(config_file.read_text())
    except (OSError, ValueError):
        return False
    return config.get("model_type") == "deepseek_v41" and _CONFIG_KEY in config


class DeepseekV41NativeModel(nn.Module):
    """Present oMLX's language model with the call the paged runner makes."""

    model_type = MODEL_TYPE

    def __init__(self, omlx_model: Any, vocab_size: int) -> None:
        super().__init__()
        self._omlx_model = omlx_model
        self.language = omlx_model.language_model
        # No layer is patched: the paged pool is a stand-in.
        self.layers: list[Any] = []
        self.args = {
            "model_type": MODEL_TYPE,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "hidden_size": 64,
            "head_dim": 64,
            "vocab_size": int(vocab_size),
        }
        # Native caches by the request's first KV block id.
        self._caches: dict[int, list[Any]] = {}
        # DSpark state by the request's first KV block id (see _dspark_step).
        self.dspark_depth = 0
        self._lock = threading.Lock()
        self._last_call_end = time.perf_counter()
        self.dspark_steps = 0
        self.dspark_tokens = 0
        self._dspark: dict[int, dict[str, Any]] = {}
        # Prompt tokens seen so far, per request, while it is still prefilling.
        self._prompts: dict[int, list[int]] = {}
        # Optional source of compressed history prefilled elsewhere.
        from vllm_metal.native_models.dsv41_lmcache_source import LMCachePrefillSource

        self.prefill_source: Any = LMCachePrefillSource.from_env()
        if self.prefill_source is not None:
            import atexit

            atexit.register(self.prefill_source.close)

    def _segment(self, ids: mx.array, cache: list[Any]) -> mx.array:
        """Run one request's tokens, a bounded piece at a time.

        Prefill activations grow with the piece length (MoE, window attention),
        so long prefills are fed in pieces and evaluated as they go.
        """
        total = int(ids.shape[0])
        if total <= _PREFILL_PIECE:
            return self.language(ids[None], cache=cache)[0]
        pieces = []
        for start in range(0, total, _PREFILL_PIECE):
            logits = self.language(ids[None, start : start + _PREFILL_PIECE], cache=cache)
            mx.eval(logits)
            pieces.append(logits[0])
        return mx.concatenate(pieces, axis=0)

    def _adopt(self, tokens: list[int], offset: int) -> tuple[list[Any] | None, int]:
        """A cache seeded from prefilled history, and how far into this segment it starts.

        *tokens* is the request's prompt up to the end of the segment that
        starts at *offset*. With a prefill source set, the compressed history
        a CUDA vLLM wrote for the same prompt is adopted up to a chunk
        boundary C and a fresh cache starts at C - window: the window and the
        open compression state are rebuilt by running the last tokens again,
        as vLLM does after a hit. Returns (None, 0) when nothing new is found.
        """
        source = self.prefill_source
        if source is None:
            return None, offset
        try:
            hit = source.fetch(tokens)
        except Exception:  # noqa: BLE001 - a cache miss must never fail a request
            logger.exception("DeepSeek V4.1: prefill source failed; computing locally")
            return None, offset
        if hit is None:
            return None, offset
        start = int(hit.tokens) - int(self.language._config.window_size)
        if start <= offset:
            # Nothing beyond what this request already holds.
            return None, offset
        native = self.language.make_cache()
        self.seed_cache(native, tokens, hit)
        logger.info(
            "DeepSeek V4.1: adopted %d prefilled tokens (fetch %.3fs); "
            "running tokens %d..%d",
            hit.tokens,
            getattr(hit, "seconds", 0.0),
            start,
            len(tokens),
        )
        return native, start

    def seed_cache(self, native: list[Any], tokens: list[int], hit: Any) -> int:
        """Put ``hit`` (float rows per kv-source layer) into a fresh cache.

        ``hit.kv[layer]`` / ``hit.index[layer]``: float32 ``[rows, dim]`` covering
        tokens ``[0, hit.tokens)``. Returns the token position to resume from.
        """
        from omlx.patches.deepseek_v41.quantization import pack_activation

        config = self.language._config
        window = int(config.window_size)
        start = int(hit.tokens) - window
        if start <= 0:
            return 0
        depth = int(config.engram_max_ngram_size) - 1
        for layer, item in enumerate(native):
            ratio = int(item.compress_ratio or 0)
            state: list[Any] = [mx.array([start], mx.int32)] + [None] * 6
            if layer in hit.kv:
                rows = start // ratio
                state[2] = pack_activation(
                    mx.array(hit.kv[layer][:rows])[None].astype(mx.bfloat16),
                    bits=4,
                    group_size=16,
                    e4m3_scale=True,
                )
                state[3] = pack_activation(
                    mx.array(hit.index[layer][:rows])[None].astype(mx.bfloat16),
                    bits=4,
                )
            if layer == 0:
                state[6] = mx.array([tokens[start - depth : start]], mx.int64)
            item.cache = state
        mx.eval([a for item in native for a in item.cache if a is not None])
        return start

    @staticmethod
    def _forced(token: int, like: mx.array) -> mx.array:
        """Logits that make the engine emit *token* (already verified)."""
        vocab = like.shape[-1]
        row = mx.where(mx.arange(vocab) == token, 0.0, -1e9)
        return row.astype(like.dtype)[None]

    def _dspark_step(
        self, key: int, native: list[Any], token: int, offset: int
    ) -> mx.array:
        """One decode step of a request under DSpark; returns logits ``[1, V]``.

        The engine asks for one token per step. A draft/verify forward yields
        the accepted drafts plus the target's own next token; they are handed
        out one per step: accepted drafts as forced logits, the closing token
        as the target's real logits. Between forwards the native cache is
        ahead of the scheduler by the tokens still to hand out.
        """
        lm = self.language
        state = self._dspark.get(key)
        ahead = 0 if state is None else len(state["pending"])
        have = int(native[0].offset)
        if have != offset + ahead:
            raise RuntimeError(
                "DeepSeek V4.1 native cache is out of step with the scheduler "
                f"(decode at token {offset}, cache holds {have}, {ahead} drafted)."
            )
        if state is None:
            # First decode token: its hidden taps seed the first draft.
            logits, hidden = lm(mx.array([[token]]), cache=native, return_hidden=True)
            primed = lm.mtp_take_primed(native, token)
            self._dspark[key] = {
                "draft_cache": primed[0] if primed is not None else lm.make_mtp_cache(),
                "hidden": hidden,
                "pending": [],
                "closing": None,
            }
            return logits[0, -1:]
        pending = state["pending"]
        if pending:
            nxt = pending.pop(0)
            return state["closing"] if not pending else self._forced(nxt, state["closing"])
        depth = self.dspark_depth
        draft_logits, _ = lm.dspark_forward(
            state["hidden"], mx.array([[token]]), state["draft_cache"], draft_length=depth
        )
        prev, drafts = mx.array([token]), []
        for i in range(depth):
            bias, _ = lm.dspark_markov(prev)
            prev = mx.argmax(draft_logits[:, i] + bias, axis=-1)
            drafts.append(prev)
        draft_ids = mx.concatenate(drafts).tolist()
        logits, hidden = lm(
            mx.array([[token] + draft_ids]), cache=native, return_hidden=True, n_confirmed=1
        )
        targets = mx.argmax(logits[0], axis=-1).tolist()
        accepted = 0
        while accepted < depth and draft_ids[accepted] == targets[accepted]:
            accepted += 1
        if not lm.mtp_partial_rollback(native, accepted, depth):
            raise RuntimeError("DeepSeek V4.1: DSpark rollback refused")
        mx.eval([item.state for item in native])
        state["hidden"] = hidden[:, : accepted + 1]
        state["closing"] = logits[0, accepted : accepted + 1]
        lm.dspark_expect(native, targets[accepted])
        emitted = draft_ids[:accepted] + [targets[accepted]]
        state["pending"] = emitted[1:]
        self.dspark_steps += 1
        self.dspark_tokens += len(emitted)
        if accepted == 0:
            return state["closing"]
        return self._forced(emitted[0], state["closing"])

    def __call__(self, input_ids: mx.array, cache: Any = None, **kwargs: Any):
        del cache, kwargs  # the runner's offset shims carry nothing we need
        with self._lock:
            started = time.perf_counter()
            out = self._forward(input_ids)
            mx.eval(out)
            elapsed = time.perf_counter() - started
        gap = started - self._last_call_end
        self._last_call_end = time.perf_counter()
        if elapsed > 0.5 and input_ids.size <= 8:
            logger.info(
                "DeepSeek V4.1: slow small step: %.2fs for %d tokens after %.1fs idle",
                elapsed,
                input_ids.size,
                gap,
            )
        return out

    def start_keep_warm(self, period: float) -> None:
        """Run a one-token forward whenever the model has been idle for *period* s.

        The first forward after a pause is slow in proportion to the pause
        (about 2.3 s after 6 s idle on an M5 Ultra with the 2-bit build), so a
        waiting server answers late. A token every *period* seconds keeps it warm.
        """

        def loop() -> None:
            while True:
                time.sleep(period / 2)
                if time.perf_counter() - self._last_call_end < period:
                    continue
                if not self._lock.acquire(blocking=False):
                    continue
                try:
                    out = self.language(
                        mx.array([[1]]), cache=self.language.make_cache()
                    )
                    mx.eval(out)
                    self._last_call_end = time.perf_counter()
                except Exception:  # noqa: BLE001
                    logger.exception("DeepSeek V4.1: keep-warm forward failed; stopping it")
                    return
                finally:
                    self._lock.release()

        threading.Thread(target=loop, name="dsv41-keep-warm", daemon=True).start()

    def _prefill_segment(
        self, key: int, prompt: list[int], rows: int, intermediate: bool
    ) -> mx.array:
        """Logits ``[rows, V]`` for the prompt's last *rows* tokens.

        The native cache may be behind the prompt: a chunk that is not the
        request's last and whose history the prefill source already holds is
        not computed at all (none of its rows is sampled), and the following
        chunk adopts that history instead.
        """
        native = self._caches[key]
        source = self.prefill_source
        aligned = len(prompt) % _CHUNK_TOKENS == 0
        t0 = time.perf_counter()
        if source is not None and rows >= _ADOPT_MIN_SEGMENT:
            if intermediate and aligned:
                try:
                    if source.covers(prompt):
                        logger.info(
                            "DeepSeek V4.1: chunk to %d held by the prefill source "
                            "(lookup %.3fs)", len(prompt), time.perf_counter() - t0
                        )
                        zero = mx.zeros((1, self.args["vocab_size"]), mx.float16)
                        return mx.broadcast_to(zero, (rows, zero.shape[-1]))
                except Exception:  # noqa: BLE001
                    logger.exception("DeepSeek V4.1: prefill source lookup failed")
            adopted, _ = self._adopt(prompt, int(native[0].offset))
            if adopted is not None:
                mx.eval([item.state for item in adopted])
                native = self._caches[key] = adopted
        t1 = time.perf_counter()
        have = int(native[0].offset)
        logits = self._segment(mx.array(prompt[have:]), native)
        mx.eval(logits)
        if source is not None:
            logger.info(
                "DeepSeek V4.1: prefill chunk to %d: adopt %.3fs, ran %d tokens in %.3fs",
                len(prompt), t1 - t0, len(prompt) - have, time.perf_counter() - t1,
            )
        got = logits.shape[0]
        if got >= rows:
            return logits[got - rows :]
        # Rows of adopted tokens are never sampled; keep the row count.
        pad = mx.zeros((rows - got, logits.shape[-1]), logits.dtype)
        return mx.concatenate([pad, logits], axis=0)

    def _forward(self, input_ids: mx.array) -> mx.array:
        ids = input_ids.reshape(-1)
        ctx = get_context()
        if ctx is None or not ctx.cu_seqlens:
            # Profiling and warm-up forwards: no request, nothing kept.
            return self._segment(ids, self.language.make_cache())[None]
        bounds = ctx.cu_seqlens
        rows = []
        for i in range(len(bounds) - 1):
            start, end = bounds[i], bounds[i + 1]
            if end == start:
                continue
            key = int(ctx.block_tables[i][0])
            offset = int(ctx.offsets[i])
            skip = 0
            if offset == 0:
                self._caches[key] = self.language.make_cache()
                self._prompts[key] = []
                self._dspark.pop(key, None)
            native = self._caches.get(key)
            if self.dspark_depth and offset > 0 and end - start == 1 and native is not None:
                self._prompts.pop(key, None)
                rows.append(
                    self._dspark_step(key, native, int(ids[start].item()), offset)
                )
                continue
            prompt = self._prompts.get(key)
            if (
                prompt is not None
                and end - start == 1
                and offset > 0
                and native is not None
                and int(native[0].offset) == offset
            ):
                # A decode step: the prompt is complete and the cache in step.
                prompt = None
                self._prompts.pop(key, None)
            if prompt is not None and len(prompt) == offset:
                # A prefill segment: the prompt so far is known in full.
                prompt.extend(int(t) for t in ids[start:end].tolist())
                rows.append(
                    self._prefill_segment(
                        key, prompt, end - start, key in ctx.intermediate_first_blocks
                    )
                )
                continue
            self._prompts.pop(key, None)
            have = None if native is None else int(native[0].offset)
            if have != offset:
                raise RuntimeError(
                    "DeepSeek V4.1 native cache is out of step with the scheduler "
                    f"(segment starts at token {offset}, cache holds {have}). "
                    "Prefix caching and KV reuse are not supported for this model."
                )
            logits = self._segment(ids[start:end], native)
            rows.append(logits)
        return mx.concatenate(rows, axis=0)[None]

    def release_all(self) -> None:
        self._caches.clear()


def load(model_path: str | os.PathLike[str]) -> DeepseekV41NativeModel:
    """Load the language model with Engram tables left on disk."""
    try:
        from omlx.patches.deepseek_v41 import loading
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "This checkpoint is in oMLX's DeepSeek V4.1 format; install the "
            "`omlx` package to serve it."
        ) from exc

    probe_layers = int(os.environ.get(_PROBE_LAYERS_ENV, "0"))

    def stage(lm: Any) -> None:
        # One-stage load: the loader then skips the MTP head and vision tower.
        if probe_layers:
            del lm.layers[probe_layers:]

    depth = 0 if probe_layers else int(os.environ.get(_DSPARK_ENV, "0"))
    if depth:
        # Without a stage callable the loader keeps the DSpark stages.
        omlx_model, _processor = loading.load(str(model_path), engram_ssd_offload=True)
    else:
        omlx_model, _processor = loading.load(
            str(model_path), engram_ssd_offload=True, stage=stage
        )
    config = json.loads((Path(model_path) / "config.json").read_text())
    text_config = config.get("text_config", config)
    vocab_size = int(text_config.get("vocab_size") or config["vocab_size"])
    if probe_layers:
        logger.warning(
            "DeepSeek V4.1: probe load with %d decoder layers; output is not valid",
            probe_layers,
        )
    model = DeepseekV41NativeModel(omlx_model, vocab_size)
    keep_warm = float(os.environ.get(_KEEP_WARM_ENV, "0"))
    if keep_warm > 0 and not probe_layers:
        model.start_keep_warm(keep_warm)
        logger.info("DeepSeek V4.1: keep-warm forward every %.1fs of idle", keep_warm)
    if depth:
        # Arms prompt capture for the draft context and the verify kernels.
        model.language.configure_mtp(True, depth)
        model.dspark_depth = depth
        logger.info("DeepSeek V4.1: DSpark drafting on, depth %d", depth)
    return model
