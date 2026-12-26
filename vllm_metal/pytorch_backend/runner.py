# SPDX-License-Identifier: Apache-2.0
"""Upstream vLLM Model Runner V2 with MPS device operations."""

import torch
from vllm.config import set_current_vllm_config
from vllm.logger import init_logger
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_metal.pytorch_backend.bindings import install

logger = init_logger(__name__)


class MPSKVBlockZeroer:
    """Clear scheduler blocks through the allocator's existing tensor views."""

    def __init__(self, caches, num_blocks):
        self.pages = [
            cache.unflatten(0, (num_blocks, cache.shape[0] // num_blocks))
            for cache in caches
        ]

    def zero_block_ids(self, block_ids):
        if not block_ids or not self.pages:
            return
        # MPS index_fill_ requires 32-bit offsets across the entire strided view.
        unique_ids = dict.fromkeys(block_ids)
        for pages in self.pages:
            for block_id in unique_ids:
                pages[block_id].zero_()


class MPSModelRunner(GPUModelRunner):
    def __init__(self, vllm_config):
        install()
        super().__init__(vllm_config, torch.device("mps:0"))

    def load_model(self, *args, **kwargs):
        self.vllm_config.load_config.device = "mps"
        with set_current_vllm_config(self.vllm_config):
            super().load_model(*args, **kwargs)

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        self.kv_block_zeroer = MPSKVBlockZeroer(
            self.kv_caches, kv_cache_config.num_blocks
        )

    def _dummy_sampler_run(self, hidden_states):
        # Upstream's second pass (SamplingParams.for_sampler_warmup) runs
        # Triton kernels with no Metal counterpart. The pass kept here has the
        # run's only collective: the all-gather inside compute_logits.
        if self.model_state.dummy_sampler_run(self.sampler, hidden_states):
            return
        from vllm.v1.worker.gpu.input_batch import InputBatch

        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        self.sampler(
            logits, InputBatch.make_dummy(num_reqs, num_reqs, self.input_buffers)
        )

    def warm_up(self):
        with set_current_vllm_config(self.vllm_config):
            self._dummy_run(min(16, self.max_num_tokens))
        torch.mps.synchronize()

    def probe_forward(self):
        try:
            with set_current_vllm_config(self.vllm_config):
                self._dummy_run(
                    self.decode_query_len, uniform_decode=True, num_active_loras=0
                )
        finally:
            self.kv_connector.set_disabled(False)

    def get_kv_cache_layer_configs(self):
        configs = super().get_kv_cache_layer_configs()
        if self.parallel_config.tensor_parallel_size == 1:
            return configs
        # The engine core requires every TP rank to report an equal config per
        # layer. This backend lists fixed kernel block sizes, which upstream
        # records as ``block_stride_alignment=MultipleOf(max)``; CUDA backends
        # (``[MultipleOf(16)]``) leave it None. Where it is a no-op (the block
        # is one kernel block), drop it so a mixed Metal/CUDA group agrees.
        from dataclasses import replace

        from vllm.v1.attention.backend import MultipleOf

        for name, config in configs.items():
            spec = config.spec
            if (
                isinstance(getattr(spec, "block_stride_alignment", None), MultipleOf)
                and spec.get_block_stride_alignment() == 1
            ):
                configs[name] = replace(
                    config, spec=replace(spec, block_stride_alignment=None)
                )
        if configs:
            name, config = next(iter(configs.items()))
            logger.info("TP KV cache layer config (%s): %r", name, config)
        return configs

    def get_cache_block_size_bytes(self):
        return sum(
            layer.spec.page_size_bytes
            for layer in self.get_kv_cache_layer_configs().values()
        )
