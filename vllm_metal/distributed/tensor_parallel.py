# SPDX-License-Identifier: Apache-2.0
"""Tensor parallelism for the PyTorch-MPS backend over NCCL.

A Mac rank is meant to look, to its peers, like a stock vLLM CUDA rank:

* torch.distributed groups are created in the same order with the same
  calls. A CUDA rank creates its default group and every device group with
  torch's ``nccl`` backend, which publishes nothing at creation (its
  communicator is lazy), and every CPU group with ``gloo``. torch has no
  ``nccl`` backend here, so the default and device groups use a placeholder
  backend (:data:`PLACEHOLDER_BACKEND`) that also publishes nothing and
  refuses collectives; CPU groups are real Gloo groups.
* Device collectives go through vLLM's own ``PyNcclCommunicator`` (ctypes on
  the library named by ``VLLM_NCCL_SO_PATH``): unique id from rank 0
  broadcast over the CPU group, ``ncclCommInitRank``, a one-float warm-up
  all-reduce, then the same NCCL calls as ``CudaCommunicator``'s pynccl
  paths.

The NCCL macOS port works on host memory. An MPS tensor's storage is a
shared-mode ``MTLBuffer``, so its ``contents`` pointer is the tensor's memory
as the CPU sees it (``torch.mps._host_alias_storage``). Ordering is explicit:
the GPU work that produces an input is finished before NCCL reads it
(``torch.mps.synchronize``), and NCCL is finished before the GPU reads the
output (``ncclHostStreamSynchronize``; a collective is asynchronous on a
stream of the library).
"""

from __future__ import annotations

import ctypes
import os
import threading
import time

import torch
from torch.distributed import ProcessGroup, ReduceOp
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.logger import init_logger

logger = init_logger(__name__)

# Stands in for torch's ``nccl`` backend (default and device groups).
PLACEHOLDER_BACKEND = "metal_nccl"

MPS_DEVICE = torch.device("mps:0")
_CPU_DEVICE = torch.device("cpu")


def _create_placeholder_group(common_opts, backend_opts):
    """A group that publishes nothing to the store and refuses collectives."""
    from torch.distributed._backends.fake import FakeProcessGroup

    options = FakeProcessGroup.Options()
    options.error_on_collective = True
    return FakeProcessGroup._create_internal(
        common_opts.group_rank, common_opts.group_size, options
    )


def register_placeholder_backend() -> str:
    """Register :data:`PLACEHOLDER_BACKEND` with torch.distributed (idempotent)."""
    from torch.distributed import Backend

    if PLACEHOLDER_BACKEND.upper() not in Backend._plugins:
        Backend.register_backend(
            PLACEHOLDER_BACKEND,
            _create_placeholder_group,
            extended_api=True,
            devices=["mps"],
        )
    return PLACEHOLDER_BACKEND


class _DefaultStream:
    """What pynccl reads from a stream: NULL selects the library's default."""

    cuda_stream = 0


_DEFAULT_STREAM = _DefaultStream()


class CollectiveStats:
    """Per-process collective counters; logged when VLLM_METAL_TP_STATS=1."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (collective, shape, dtype) -> [calls, seconds]
        self.entries: dict[tuple[str, tuple[int, ...], str], list[float]] = {}
        self._last_call = 0.0
        self._dirty = False
        self._reporter: threading.Thread | None = None

    def add(self, name: str, seconds: float, tensor: torch.Tensor) -> None:
        key = (name, tuple(tensor.shape), str(tensor.dtype).removeprefix("torch."))
        with self._lock:
            entry = self.entries.setdefault(key, [0, 0.0])
            entry[0] += 1
            entry[1] += seconds
            self._last_call = time.monotonic()
            self._dirty = True

    def snapshot(self) -> dict[tuple[str, tuple[int, ...], str], tuple[int, float]]:
        with self._lock:
            return {key: (int(v[0]), v[1]) for key, v in self.entries.items()}

    def reset(self) -> None:
        with self._lock:
            self.entries.clear()
            self._dirty = False

    def report(self) -> str:
        snapshot = self.snapshot()
        calls = sum(v[0] for v in snapshot.values())
        seconds = sum(v[1] for v in snapshot.values())
        lines = [f"collectives since last report: {calls} calls, {seconds:.4f} s"]
        for (name, shape, dtype), (count, spent) in sorted(snapshot.items()):
            lines.append(
                f"  {name} {list(shape)} {dtype}: {count} calls, "
                f"{spent / count * 1e6:.0f} us/call"
            )
        return "\n".join(lines)

    def start_reporter(self, idle_seconds: float = 1.0) -> None:
        """Log and reset the counters whenever collectives pause."""
        if self._reporter is not None:
            return

        def loop() -> None:
            while True:
                time.sleep(idle_seconds / 2)
                with self._lock:
                    quiet = time.monotonic() - self._last_call >= idle_seconds
                    ready = self._dirty and quiet
                if ready:
                    text = self.report()
                    self.reset()
                    logger.info("%s", text)
                    if _FAST_WAIT is not None and _FAST_WAIT.fallbacks:
                        logger.info("fast GPU wait: %d fallbacks to synchronize so far", _FAST_WAIT.fallbacks)
                    if _PHASE_TIMING:
                        logger.info("%s", PHASES.report_and_reset())

        self._reporter = threading.Thread(
            target=loop, daemon=True, name="MetalTPStats"
        )
        self._reporter.start()


STATS = CollectiveStats()


class PhaseStats:
    """Where a decoding step's wall time goes on this rank (VLLM_METAL_TP_STATS=1 VLLM_METAL_TP_PHASES=1).

    Phases of every collective: ``gpu_wait`` (torch.mps.synchronize: the Metal work queued
    since the previous collective finishes), ``alias`` (host views of the buffers),
    ``nccl_call`` (the ncclXxx call returns after enqueueing), ``nccl_wait``
    (ncclHostStreamSynchronize: the collective itself, including waiting for peers),
    ``stage`` (copies when a buffer cannot be used in place). ``between`` is the time
    from the end of one collective to the start of the next (Python, building and
    encoding the next Metal commands); gaps over 0.5 ms are counted as ``step_gap``
    (end of a step: logits, sampler, scheduler, next step's inputs). Logged once
    collectives pause.
    """

    NAMES = ("between", "step_gap", "gpu_wait", "alias", "nccl_call", "nccl_wait", "stage")

    def __init__(self) -> None:
        self.t = dict.fromkeys(self.NAMES, 0.0)
        self.calls = 0
        self.last_end = 0.0
        self.gap_limit = 0.25  # longer gaps are idle time between requests, not a step
        self.step_gap = 0.0005  # longer gaps are the end of a step (logits, sampler, scheduler)
        self.steps = 0

    def report_and_reset(self) -> str:
        total = sum(self.t.values())
        calls = max(self.calls, 1)
        text = (
            f"phase breakdown over {self.calls} collectives, {total:.3f} s, {self.steps} gaps over "
            f"{self.step_gap * 1e6:.0f} us (mean {self.t['step_gap'] / max(self.steps, 1) * 1e6:.0f} us):"
        ) + "".join(
            f"\n  {name:9s} {self.t[name]:8.3f} s  {self.t[name] / total * 100 if total else 0:5.1f}%  "
            f"{self.t[name] / calls * 1e6:7.0f} us/collective"
            for name in self.NAMES
        )
        self.t = dict.fromkeys(self.NAMES, 0.0)
        self.calls = 0
        self.steps = 0
        return text


PHASES = PhaseStats()
_PHASE_TIMING = False


class FastGpuWait:
    """Wait for the Metal work behind a collective's inputs without ``waitUntilCompleted``.

    Measured on an M-series GPU, a small command buffer takes about 130 us from commit to
    the return of ``waitUntilCompleted``: the idle GPU starts it 70-100 us after the commit
    and the waiter wakes up about 50 us after the GPU has finished, while the work of one
    half layer at batch 1 is about 25 us. A decoding step has two collectives per layer,
    so this is most of a Mac rank's step. Two measures (``metal_wait/metalwait.m``):

    * a trivial kernel on a queue of its own keeps the GPU awake while collectives arrive,
      so a committed command buffer starts after about 15 us;
    * the last kernel of the command buffer writes a counter into a shared buffer after
      reading the collective's input, and the CPU spins on that word. The buffers are
      shared-mode, so the input is complete in host memory once the counter is visible.

    Nothing about the collective itself changes. ``wait`` falls back to
    ``torch.mps.synchronize`` when the counter does not appear within ``SPIN_US``.
    """

    SPIN_US = 2000
    _SHADER = """
kernel void mark(device int *flag, constant int &value, device ushort *src,
                 constant uint &last, uint idx [[thread_position_in_grid]]) {
  flag[1] = int(src[last]);
  flag[0] = value;
}"""

    def __init__(self) -> None:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "metal_wait",
            "libmetalwait.dylib",
        )
        lib = ctypes.CDLL(path)
        lib.mw_init.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        lib.mw_spin.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64]
        lib.mw_touch.restype = None
        result = lib.mw_init(0, 0)
        if result != 0:
            raise RuntimeError(f"mw_init failed: {result}")
        self._lib = lib
        self._touch = lib.mw_touch
        self._spin = lib.mw_spin
        self._mark = torch.mps.compile_shader(self._SHADER).mark
        self._flag = torch.zeros(2, dtype=torch.int32, device=MPS_DEVICE)
        torch.mps.synchronize()
        # Keeps the host mapping alive; the address is what mw_spin reads.
        self._flag_host = torch.mps._host_alias_storage(self._flag.untyped_storage())
        self._flag_addr = self._flag_host.data_ptr()
        self._stream = torch.mps.current_stream()
        self._count = 0
        self.fallbacks = 0

    def touch(self) -> None:
        self._touch()

    def wait(self, tensor: torch.Tensor) -> None:
        self._count = count = (self._count + 1) & 0x7FFFFFFF
        halves = tensor.numel() * tensor.element_size() // 2
        last = halves - 1 if tensor.is_contiguous() and halves > 0 else 0
        self._mark(self._flag, count, tensor, last)
        # Commits the command buffer without waiting for it.
        self._stream.query()
        if not self._spin(self._flag_addr, count, self.SPIN_US):
            self.fallbacks += 1
            torch.mps.synchronize()


_FAST_WAIT: FastGpuWait | None = None


class MetalPyNcclCommunicator(PyNcclCommunicator):
    """``PyNcclCommunicator`` for MPS tensors and the host-memory NCCL port.

    The constructor (unique id, CPU-group broadcast) is upstream's. Every
    collective runs upstream's own method on CPU tensors that stand for the
    MPS tensors, so the NCCL call sequence is upstream's.
    """

    def __init__(
        self,
        group,
        device: int | str | torch.device = MPS_DEVICE,
        library_path: str | None = None,
        buffer_mode: str | None = None,
    ):
        if buffer_mode is None:
            from vllm_metal import envs

            buffer_mode = envs.VLLM_METAL_NCCL_BUFFER_MODE
        if buffer_mode not in ("zerocopy", "copy"):
            raise ValueError(f"unknown NCCL buffer mode {buffer_mode!r}")
        self.buffer_mode = buffer_mode
        super().__init__(group, device, library_path)

    def _init_comm(self, device: int | str | torch.device) -> None:
        # Upstream binds the CUDA device and stream here; neither exists.
        self.tensor_device = MPS_DEVICE
        # The device upstream's methods check their (host) tensors against.
        self.device = _CPU_DEVICE
        self._stream_comms: dict[int, PyNcclCommunicator] = {}
        synchronize = getattr(self.nccl.lib, "ncclHostStreamSynchronize", None)
        if synchronize is None:
            raise RuntimeError(
                "The NCCL library has no ncclHostStreamSynchronize: Metal "
                "tensor parallelism needs the NCCL macOS port. Point "
                "VLLM_NCCL_SO_PATH at its libnccl.2.dylib."
            )
        synchronize.restype = ctypes.c_int
        synchronize.argtypes = [ctypes.c_void_p]
        self._host_stream_synchronize = synchronize
        self.comm = self.nccl.ncclCommInitRank(
            self.world_size, self.unique_id, self.rank
        )
        # Same warm-up as upstream: one float32 zero, all-reduced.
        data = torch.zeros(1, device=self.tensor_device)
        self.all_reduce(data)
        del data

    # -- MPS <-> host memory -------------------------------------------------

    def _wait_nccl(self) -> None:
        result = self._host_stream_synchronize(None)
        if result != 0:
            raise RuntimeError(f"ncclHostStreamSynchronize failed: {result}")

    def _check(self, tensor: torch.Tensor) -> None:
        assert tensor.device.type == "mps", (
            f"this nccl communicator works on {self.tensor_device}, "
            f"but the tensor is on {tensor.device}"
        )

    def _host_alias(self, tensor: torch.Tensor) -> torch.Tensor:
        """The tensor's own memory as a CPU tensor (no copy)."""
        storage = torch.mps._host_alias_storage(tensor.untyped_storage())
        return torch.empty(0, dtype=tensor.dtype).set_(
            storage, tensor.storage_offset(), tensor.shape, tensor.stride()
        )

    def _run(self, name, call, inputs, outputs):
        """Run ``call(host_inputs, host_outputs)`` between the GPU and NCCL.

        ``inputs`` are read by NCCL, ``outputs`` written. pynccl passes
        ``data_ptr()`` and ``numel()``, so a tensor must be contiguous to be
        used in place; anything else is staged through a contiguous copy.
        """
        start = time.perf_counter()
        timing = _PHASE_TIMING
        if timing:
            gap = start - PHASES.last_end
            if gap < PHASES.step_gap:
                PHASES.t["between"] += gap
            elif gap < PHASES.gap_limit:
                PHASES.t["step_gap"] += gap
                PHASES.steps += 1
        for tensor in (*inputs, *outputs):
            self._check(tensor)
        zero_copy = self.buffer_mode == "zerocopy"
        fast = _FAST_WAIT
        if fast is not None:
            fast.touch()
        if zero_copy:
            # Inputs complete, and nothing in flight still touches an output.
            if fast is not None and inputs:
                fast.wait(inputs[-1])
            else:
                torch.mps.synchronize()
        if timing:
            t1 = time.perf_counter()
        host: dict[int, torch.Tensor] = {}
        aliased: set[int] = set()
        staged_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        host_inputs = []
        for tensor in inputs:
            if zero_copy and tensor.is_contiguous():
                view = self._host_alias(tensor)
                aliased.add(id(tensor))
            else:
                # Tensor.cpu() waits for the GPU work it depends on.
                view = tensor.contiguous().cpu()
            host[id(tensor)] = view
            host_inputs.append(view)
        host_outputs = []
        for tensor in outputs:
            view = host.get(id(tensor))
            if view is None:
                if zero_copy and tensor.is_contiguous():
                    view = self._host_alias(tensor)
                else:
                    view = torch.empty(tensor.shape, dtype=tensor.dtype)
                    staged_outputs.append((tensor, view))
            elif id(tensor) not in aliased:
                # In place: the staged input copy also receives the result.
                staged_outputs.append((tensor, view))
            host_outputs.append(view)
        if timing:
            t2 = time.perf_counter()
        call(host_inputs, host_outputs)
        if timing:
            t3 = time.perf_counter()
        self._wait_nccl()
        if timing:
            t4 = time.perf_counter()
        for tensor, view in staged_outputs:
            tensor.copy_(view)
        end = time.perf_counter()
        if timing:
            ph = PHASES.t
            ph["gpu_wait"] += t1 - start
            ph["alias"] += t2 - t1
            ph["nccl_call"] += t3 - t2
            ph["nccl_wait"] += t4 - t3
            ph["stage"] += end - t4
            PHASES.calls += 1
            PHASES.last_end = end
            STATS.add(name + " nccl_wait only", t4 - t3, (*inputs, *outputs)[0])
            STATS.add(name + " gpu_wait only", t1 - start, (*inputs, *outputs)[0])
        STATS.add(name, end - start, (*inputs, *outputs)[0])

    # -- collectives (upstream's methods, on host tensors) --------------------

    def all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: torch.Tensor = None,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ) -> torch.Tensor:
        if self.disabled:
            return None
        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)
        parent = super().all_reduce
        self._run(
            "all_reduce",
            lambda i, o: parent(i[0], o[0], op, stream=_DEFAULT_STREAM),
            [in_tensor],
            [out_tensor],
        )
        return out_tensor

    def all_gather(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, stream=None
    ):
        if self.disabled:
            return
        parent = super().all_gather
        self._run(
            "all_gather",
            lambda i, o: parent(o[0], i[0], stream=_DEFAULT_STREAM),
            [input_tensor],
            [output_tensor],
        )

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        parent = super().reduce_scatter
        self._run(
            "reduce_scatter",
            lambda i, o: parent(o[0], i[0], op, stream=_DEFAULT_STREAM),
            [input_tensor],
            [output_tensor],
        )

    def send(self, tensor: torch.Tensor, dst: int, stream=None):
        if self.disabled:
            return
        parent = super().send
        self._run(
            "send", lambda i, o: parent(i[0], dst, stream=_DEFAULT_STREAM), [tensor], []
        )

    def recv(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        parent = super().recv
        self._run(
            "recv", lambda i, o: parent(o[0], src, stream=_DEFAULT_STREAM), [], [tensor]
        )

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        parent = super().broadcast
        # The root reads the tensor, every other rank writes it.
        is_root = src == self.rank
        self._run(
            "broadcast",
            lambda i, o: parent((i or o)[0], src, stream=_DEFAULT_STREAM),
            [tensor] if is_root else [],
            [] if is_root else [tensor],
        )

    def _unsupported(self, name: str):
        raise NotImplementedError(
            f"{name} is not wired for Metal tensor parallelism yet "
            "(dense models use all_reduce / all_gather only)."
        )

    def all_gatherv(self, *args, **kwargs):
        self._unsupported("all_gatherv")

    def reduce_scatterv(self, *args, **kwargs):
        self._unsupported("reduce_scatterv")

    def reduce(self, *args, **kwargs):
        self._unsupported("reduce")

    def scatter(self, *args, **kwargs):
        self._unsupported("scatter")

    def all_to_all_single(self, *args, **kwargs):
        self._unsupported("all_to_all_single")

    def bind_stream(self, stream) -> None:
        self._unsupported("bind_stream")

    def destroy(self):
        if self.available and not self.disabled:
            nccl, comm = self.nccl, self.comm

            # Same call as upstream (ncclCommAbort from a daemon thread with a
            # timeout), without its CUDA device binding.
            def _abort():
                nccl.ncclCommAbort(comm)

            abort_thread = threading.Thread(target=_abort, daemon=True)
            abort_thread.start()
            abort_thread.join(timeout=5.0)
            self.available = False
            self.disabled = True


class MetalNcclCommunicator(DeviceCommunicatorBase):
    """Device communicator for MPS ranks: ``CudaCommunicator``'s pynccl paths.

    A CUDA peer must run with its other all-reduce backends off
    (``--disable-custom-all-reduce``, ``VLLM_ALLREDUCE_USE_SYMM_MEM=0``,
    ``VLLM_ALLREDUCE_USE_FLASHINFER=0``,
    ``VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0``): each of them does its own
    collectives at construction that this class does not answer.
    """

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group=None,
        use_all2all: bool = False,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            use_all2all=use_all2all,
        )
        if self.use_all2all:
            raise NotImplementedError(
                "Expert parallelism is not supported with Metal tensor parallelism."
            )
        # The coordinator derives "cpu:<local rank>" from the platform's
        # device name; the tensors are on the one MPS device.
        self.device = MPS_DEVICE
        self.pynccl_comm: MetalPyNcclCommunicator | None = None
        if self.world_size > 1:
            self.pynccl_comm = MetalPyNcclCommunicator(
                group=self.cpu_group if tcp_store_group is None else tcp_store_group,
                device=self.device,
            )
            if self.pynccl_comm.disabled:
                raise RuntimeError(
                    "Metal tensor parallelism needs NCCL: set VLLM_NCCL_SO_PATH "
                    "to the NCCL macOS port's libnccl.2.dylib and leave "
                    "VLLM_DISABLE_PYNCCL unset."
                )
            from vllm_metal import envs

            if envs.VLLM_METAL_TP_STATS:
                global _PHASE_TIMING
                _PHASE_TIMING = envs.VLLM_METAL_TP_PHASES
                STATS.start_reporter()
            global _FAST_WAIT
            if envs.VLLM_METAL_TP_FAST_WAIT and _FAST_WAIT is None:
                _FAST_WAIT = FastGpuWait()
            logger.info(
                "Metal NCCL communicator for group '%s': GPU wait %s",
                self.unique_name or "<unnamed>",
                "marker kernel + keep-alive" if _FAST_WAIT else "synchronize",
            )
            logger.info(
                "Metal NCCL communicator for group '%s': rank %d/%d, nccl %s, "
                "buffers %s",
                self.unique_name or "<unnamed>",
                self.pynccl_comm.rank,
                self.pynccl_comm.world_size,
                self.pynccl_comm.nccl.ncclGetVersion(),
                self.pynccl_comm.buffer_mode,
            )

    @property
    def supports_sharded_sequential_sampling(self) -> bool:
        return self.pynccl_comm is not None and not self.pynccl_comm.disabled

    def _pynccl(self) -> MetalPyNcclCommunicator:
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            raise ValueError("No PyNCCL communicator found")
        return pynccl_comm

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        return self._pynccl().all_reduce(input_)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if dim < 0:
            dim += input_.dim()
        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        self._pynccl().all_gather(output_tensor, input_.contiguous())
        if dim == 0:
            # NCCL writes rank shards in the order needed for a dim-0 gather.
            return output_tensor
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world_size = self.world_size
        if dim < 0:
            dim += input_.dim()
        input_tensor = input_.movedim(0, dim).contiguous()
        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]
        output = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )
        self._pynccl().reduce_scatter(output, input_tensor)
        return output.movedim(0, dim).contiguous()

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        self._pynccl().send(tensor, dst)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        tensor = torch.empty(size, dtype=dtype, device=self.device)
        self._pynccl().recv(tensor, src)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        self._pynccl().broadcast(tensor, src)
        return tensor

    def destroy(self):
        if self.pynccl_comm is not None:
            self.pynccl_comm.destroy()
            self.pynccl_comm = None


def install_token_trace(sampler, path: str) -> None:
    """Debug aid: log the token ids this rank samples at every step.

    Every TP rank samples for itself from the gathered logits and feeds its
    own choice to the next step, so a rank that picks another token than rank 0
    silently leaves the group. The trace lets a test compare ranks.
    """
    inner = sampler.sample
    out = open(path, "a", buffering=1)  # noqa: SIM115 - lives with the worker
    # With VLLM_METAL_TP_TOKEN_TRACE_DETAIL=1 also log what this rank sampled from.
    detail = None
    if os.environ.get("VLLM_METAL_TP_TOKEN_TRACE_DETAIL") == "1":
        import json

        detail = open(path + ".detail", "a", buffering=1)  # noqa: SIM115

    def traced(*args, **kwargs):
        sampled, processed = inner(*args, **kwargs)
        out.write(" ".join(str(t) for t in sampled.flatten().tolist()) + "\n")
        if detail is not None:
            raw = args[0].float()
            top = raw.topk(5, dim=-1)
            lp = raw.log_softmax(-1).gather(-1, top.indices)
            kept = torch.isfinite(processed.float()).sum(-1)
            detail.write(
                json.dumps(
                    {
                        "sampled": sampled.flatten().tolist(),
                        "top": top.indices.tolist(),
                        "logprob": [[round(v, 4) for v in r] for r in lp.tolist()],
                        "kept": kept.tolist(),
                        "sum": raw.cpu().double().sum(-1).tolist(),
                    }
                )
                + "\n"
            )
        return sampled, processed

    sampler.sample = traced
