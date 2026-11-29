"""Reusable storage for immutable packed groups.

Pages keep references to packed group lanes. A group owns one lease across
all of its pages and any in-flight cache transactions.
"""
from dataclasses import dataclass, field, replace
from math import prod
from threading import RLock

import torch

from thinkv.algorithm.policy import Format, Thought
from thinkv.algorithm.quantization import PackedTensor


class ArenaCapacityError(RuntimeError):
    """A packed group could not fit in the worker's configured arena reserve."""


@dataclass(frozen=True)
class ArenaUsage:
    """Pool-wide packed reserve and occupied cell counts, including staged groups."""

    reserved_bytes: int
    leased_bytes: int
    capacity_cells: int
    leased_cells: int
    reuses: int


@dataclass
class _Slab:
    tensors: tuple[torch.Tensor, ...]
    free: list[int]
    cell_bytes: int
    cell_count: int
    previous: set[int] = field(default_factory=set)


class _Lease:
    """Keep one slab cell exclusive until its packed block goes out of scope."""

    def __init__(self, slab: _Slab, index: int, lock):
        self.slab = slab
        self.index = index
        self.lock = lock

    def __del__(self):
        with self.lock:
            self.slab.free.append(self.index)


class _PackedArena:
    """Storage shared by the session-local and worker-wide arena paths."""

    def __init__(self, chunk_groups: int, max_bytes: int | None = None):
        if type(chunk_groups) is not int or chunk_groups < 1:
            raise ValueError("chunk_groups must be a positive integer")
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
            raise ValueError("max_bytes must be a positive integer")
        self._chunk_groups = chunk_groups
        self._max_bytes = max_bytes
        self._lock = RLock()
        self._buckets: dict[tuple, list[_Slab]] = {}
        self._reserved = 0
        self._reuses = 0

    @property
    def chunk_groups(self) -> int:
        return self._chunk_groups

    @property
    def max_bytes(self) -> int | None:
        return self._max_bytes

    def usage(self) -> ArenaUsage:
        with self._lock:
            leased_bytes = cells = leased_cells = 0
            for bucket in self._buckets.values():
                for slab in bucket:
                    used = slab.cell_count - len(slab.free)
                    cells += slab.cell_count
                    leased_cells += used
                    leased_bytes += used * slab.cell_bytes
            return ArenaUsage(self._reserved, leased_bytes, cells, leased_cells, self._reuses)

    @property
    def reserved(self) -> int:
        with self._lock:
            return self._reserved

    @property
    def reuses(self) -> int:
        with self._lock:
            return self._reuses

    def trim(self) -> int:
        """Drop wholly idle slabs and return the bytes removed from the reserve."""
        with self._lock:
            before = self._reserved
            for layout, bucket in tuple(self._buckets.items()):
                live = [slab for slab in bucket if len(slab.free) != slab.cell_count]
                if live:
                    self._buckets[layout] = live
                else:
                    del self._buckets[layout]
                self._reserved -= sum(slab.cell_count * slab.cell_bytes for slab in bucket
                                      if len(slab.free) == slab.cell_count)
            return before - self._reserved

    def _take(self, layout: tuple, source: tuple[torch.Tensor, ...], sizes: tuple) -> _Lease:
        with self._lock:
            slab = next((item for item in self._buckets.get(layout, ()) if item.free), None)
            if slab is None:
                group_bytes = sum(prod(size) * tensor.element_size() for size, tensor in zip(sizes, source))
                count = self.chunk_groups
                if self.max_bytes is not None:
                    if group_bytes > self.max_bytes - self._reserved:
                        self.trim()
                    count = min(count, (self.max_bytes - self._reserved) // group_bytes)
                    if not count:
                        raise ArenaCapacityError(
                            f"packed group needs {group_bytes} bytes with {self._reserved} of "
                            f"{self.max_bytes} arena bytes reserved"
                        )
                # Adapters stage in inference mode; model-independent users can
                # reuse their cells from ordinary no-grad code.
                with torch.inference_mode(False):
                    tensors = tuple(t.new_empty((count, *size)) for t, size in zip(source, sizes))
                slab = _Slab(tensors, list(reversed(range(count))), group_bytes, count)
                self._buckets.setdefault(layout, []).append(slab)
                self._reserved += group_bytes * count
            index = slab.free.pop()
            self._reuses += int(index in slab.previous)
            slab.previous.add(index)
            return _Lease(slab, index, self._lock)

    @torch.no_grad()
    def _store(self, key: PackedTensor, value: PackedTensor, group_size: int,
              thought: Thought = Thought.REASONING) -> tuple[PackedTensor, PackedTensor, _Lease]:
        source = (key.data, key.scale, value.data, value.scale)
        shapes = [list(t.shape) for t in source]
        if key.format in (Format.FP8, Format.FULL):
            shapes[0][2] = group_size  # One element per token and channel.
        shapes[2][1] = group_size
        if value.format not in (Format.FP8, Format.FULL):
            shapes[3][1] = group_size
        sizes = tuple(map(tuple, shapes))
        layout = (thought, key.format, key.data.device, tuple(t.dtype for t in source), sizes)
        lease = self._take(layout, source, sizes)
        packed = []
        try:
            for raw, cells in zip(source, lease.slab.tensors):
                view = cells[(lease.index, *(slice(0, size) for size in raw.shape))]
                view.copy_(raw)
                packed.append(view)
        except BaseException:
            del lease
            raise
        return replace(key, data=packed[0], scale=packed[1]), replace(value, data=packed[2], scale=packed[3]), lease


class PackedArena(_PackedArena):
    """Worker-wide packed storage for independent paged sessions on one device.

    CUDA workers construct and use the arena on one stream. Host callers
    serialize operations within each session, including step and prefill.
    """

    def __init__(self, device: str | torch.device = "cpu", *, chunk_groups: int = 8,
                 max_bytes: int | None = None):
        super().__init__(chunk_groups, max_bytes)
        device = torch.device(device)
        if device.type == "cuda":
            self._stream = torch.cuda.current_stream(device)
            self._device = self._stream.device
        elif device.type == "cpu":
            self._stream = None
            self._device = torch.device("cpu")
        else:
            raise ValueError("PackedArena requires a CPU or CUDA device")

    @property
    def device(self) -> torch.device:
        return self._device

    def _check_access(self, device: torch.device) -> None:
        if device != self.device:
            raise ValueError(f"packed arena belongs to {self.device}, got {device}")
        if self._stream is not None and torch.cuda.current_stream(device) != self._stream:
            raise RuntimeError("use the shared packed arena on its owning CUDA stream")

    def _store(self, key: PackedTensor, value: PackedTensor, group_size: int,
              thought: Thought = Thought.REASONING) -> tuple[PackedTensor, PackedTensor, _Lease]:
        self._check_access(key.data.device)
        return super()._store(key, value, group_size, thought)
