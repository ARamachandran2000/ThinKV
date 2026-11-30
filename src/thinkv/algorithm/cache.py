"""Model-independent implementation of the ThinKV decode state machine."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from statistics import median

import torch

from thinkv.storage.arena import PackedArena, _Lease, _PackedArena
from thinkv.storage.device_paging import _DevicePagedLayer
from thinkv.algorithm.eviction import cluster_keys
from thinkv.storage.paging import PageInfo, _PagedLayer
from thinkv.algorithm.policy import Components, EvictionPolicy, Format, ThinKVConfig, Thought, decode_sparsity
from thinkv.algorithm.quantization import PackedTensor, _quantize_block_pair


@dataclass(frozen=True)
class LayerKV:
    """Retained keys, values and source positions, each ordered within its head."""

    keys: torch.Tensor
    values: torch.Tensor
    positions: torch.Tensor


def _join(parts: Sequence[LayerKV]) -> LayerKV:
    return LayerKV(
        torch.cat([p.keys for p in parts], dim=1),
        torch.cat([p.values for p in parts], dim=1),
        torch.cat([p.positions for p in parts], dim=1),
    )


def _slice(data: LayerKV, start: int, end: int | None = None) -> LayerKV:
    # Own the slices so a small residue cannot keep a full prefill allocation alive.
    return LayerKV(data.keys[:, start:end].clone(), data.values[:, start:end].clone(),
                   data.positions[:, start:end].clone())


@dataclass(frozen=True)
class _Block:
    keys: PackedTensor
    values: PackedTensor
    positions: torch.Tensor
    lease: _Lease | None = field(default=None, repr=False, compare=False)

    @classmethod
    def encode(cls, data: LayerKV, format: Format, group: int):
        keys, values = _quantize_block_pair(data.keys, data.values, format, group)
        return cls(keys, values, data.positions)

    def in_arena(self, arena: _PackedArena, group: int, thought: Thought = Thought.REASONING) -> "_Block":
        if self.lease is not None:
            return self
        keys, values, lease = arena._store(self.keys, self.values, group, thought)
        return _Block(keys, values, self.positions, lease)

    def decode(self) -> LayerKV:
        return LayerKV(self.keys.dequantize(), self.values.dequantize(), self.positions)

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes


@dataclass(frozen=True)
class _Buffer:
    blocks: tuple[_Block, ...] = ()
    tail: LayerKV | None = None

    def append(self, data: LayerKV, format: Format, group: int, recent: int = 0) -> "_Buffer":
        if self.tail is not None:
            data = _join((self.tail, data))
        elif data.keys.shape[1] - recent < group:
            # Own an unpacked first append, which might alias the caller's tensor.
            data = _slice(data, 0)
        return _Buffer(self.blocks, data).pack_older(format, group, recent)

    def pack_older(self, format: Format, group: int, recent: int, *, seal: bool = False) -> "_Buffer":
        if self.tail is None:
            return self
        data = self.tail
        length = data.keys.shape[1]
        eligible = length - recent
        packed_length = eligible if seal else eligible - eligible % group
        if not packed_length:
            return self
        packed = tuple(_Block.encode(_slice(data, start, min(start + group, packed_length)), format, group)
                       for start in range(0, packed_length, group))
        tail = _slice(data, packed_length) if packed_length < length else None
        return _Buffer(self.blocks + packed, tail)

    def seal(self, format: Format, group: int, recent: int = 0) -> "_Buffer":
        return self.pack_older(format, group, recent, seal=True)

    def in_arena(self, arena: _PackedArena, group: int, thought: Thought) -> "_Buffer":
        if all(block.lease is not None for block in self.blocks):
            return self
        return _Buffer(tuple(block.in_arena(arena, group, thought) for block in self.blocks), self.tail)

    def read(self) -> LayerKV:
        parts = [block.decode() for block in self.blocks]
        if self.tail is not None:
            parts.append(self.tail)
        return _join(parts)

    @property
    def nbytes(self) -> int:
        tail = 0 if self.tail is None else sum(t.numel() * t.element_size()
                                              for t in (self.tail.keys, self.tail.values))
        return tail + sum(block.nbytes for block in self.blocks)


@dataclass(frozen=True)
class SegmentInfo:
    start: int
    thought: Thought
    length: int
    eviction_count: int
    format: Format
    recent_tokens: int = 0

    @property
    def history_tokens(self) -> int:
        return self.length - self.recent_tokens


@dataclass(frozen=True)
class CacheUsage:
    retained_tokens: int
    kv_payload_bytes: int
    position_bytes: int
    page_directory_bytes: int
    head_local_slot_reuses: int | None
    kv_arena_reserved_bytes: int | None = 0
    kv_arena_reuses: int | None = None
    page_placement_bytes: int = 0
    recent_tokens: int = 0


@dataclass(frozen=True)
class _Segment:
    info: SegmentInfo
    buffers: tuple[_Buffer, ...]

@dataclass(frozen=True)
class _Shrink:
    count: int
    protect_newest: bool
    recent_tokens: int


def _positions(key: torch.Tensor, start: int) -> torch.Tensor:
    return torch.arange(start, start + key.shape[1], device=key.device).expand(key.shape[0], -1)


def _shrink_buffer(buffer: _Buffer, operation: _Shrink, info: SegmentInfo, config: ThinKVConfig) -> _Buffer:
    kv = buffer.read()
    protected = operation.recent_tokens or int(operation.protect_newest)
    tail = _slice(kv, -protected) if protected else None
    targets = operation.count - protected
    packed = _Buffer()
    if targets:
        source = _slice(kv, 0, -protected) if protected else kv
        clusters = cluster_keys(source.keys, targets, config.kmeans_iterations)
        indices = clusters.representatives
        values = source.values.gather(1, indices[..., None].expand(-1, -1, source.values.shape[-1]))
        retained = LayerKV(clusters.keys, values, source.positions.gather(1, indices))
        packed = packed.append(retained, info.format, config.group_size).seal(info.format, config.group_size)
    if not operation.recent_tokens and tail is not None:
        return packed.append(tail, info.format, config.group_size)
    return replace(packed, tail=tail)


@dataclass
class _Route:
    """Tensor-independent operations for one segment in a token transaction."""

    info: SegmentInfo
    source: _Segment | None
    operations: list[str | _Shrink] = field(default_factory=list)

    def shrink(self, count: int, eviction_count: int, *, protect_newest=False) -> None:
        if count < self.info.length:
            self.operations.append(_Shrink(count, protect_newest, self.info.recent_tokens))
        self.info = replace(self.info, length=count, eviction_count=eviction_count)

    def apply(self, index: int, incoming: LayerKV | None, config: ThinKVConfig) -> _Buffer:
        buffer = self.source.buffers[index] if self.source is not None else _Buffer()
        for operation in self.operations:
            if operation == "seal":
                buffer = buffer.seal(self.info.format, config.group_size, self.info.recent_tokens)
            elif operation == "age":
                buffer = buffer.pack_older(self.info.format, config.group_size, self.info.recent_tokens,
                                           seal=not self.info.recent_tokens)
            elif operation == "append":
                assert incoming is not None
                buffer = buffer.append(incoming, self.info.format, config.group_size, self.info.recent_tokens)
            else:
                buffer = _shrink_buffer(buffer, operation, self.info, config)
        return buffer


class ThinKVCache:
    """One sequence's cache, including thought classification, TBQ and TBE.

    A caller supplies model-projected, post-RoPE keys and values for each layer.
    The model supplies all selected-layer probes on each refresh. Mutation is
    committed only after the entire token has been processed successfully.
    """

    def __init__(self, config: ThinKVConfig, num_layers: int, *, page_size: int | None = None,
                 arena_chunk_groups: int | None = None, packed_arena: PackedArena | None = None,
                 device_placement: bool = False):
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if max(config.thought_policy.layers) >= num_layers:
            raise ValueError("calibrated layers must be within the cache layer count")
        if page_size is not None and (type(page_size) is not int or page_size < 1):
            raise ValueError("page_size must be a positive integer")
        if type(device_placement) is not bool or (device_placement and page_size is None):
            raise ValueError("device_placement requires paging")
        if arena_chunk_groups is not None and (type(arena_chunk_groups) is not int or arena_chunk_groups < 1
                                                or page_size is None):
            raise ValueError("arena_chunk_groups must be positive and requires paging")
        if packed_arena is not None and (not isinstance(packed_arena, PackedArena)
                                        or page_size is None or arena_chunk_groups is not None):
            raise ValueError("packed_arena requires paging and replaces arena_chunk_groups")
        self._shared_arena = packed_arena
        self._arena = (_PackedArena(arena_chunk_groups) if arena_chunk_groups is not None else packed_arena)
        self._closed = False
        self.config = config
        self._history_budget = config.budget
        layer_type = _DevicePagedLayer if device_placement else _PagedLayer
        self._pages = (tuple(layer_type(page_size, group_size=config.group_size) for _ in range(num_layers))
                       if page_size else None)
        self.num_layers = num_layers
        self._segments: tuple[_Segment, ...] = ()
        self._prefill_tokens = 0
        self._decode_tokens = 0
        self._thought_tokens = {thought: 0 for thought in Thought}
        self._layer_specs: tuple | None = None

    @property
    def next_position(self) -> int:
        return self._prefill_tokens + self._decode_tokens

    @property
    def needs_refresh(self) -> bool:
        return self._decode_tokens % self.config.refresh_period == 0

    @property
    def history_budget(self) -> int:
        """Committed history limit for this request, excluding the recent window."""
        return self._history_budget

    @property
    def needs_budget_probe(self) -> bool:
        """Check whether history could reach the limit by the next refresh."""
        ceiling = self.config.adaptive_max_budget
        return (ceiling is not None and self._history_budget < ceiling and self.needs_refresh
                and sum(s.info.history_tokens for s in self._segments) + self.config.refresh_period
                > self._history_budget)

    def _admission_budget(self, tokens: int) -> int:
        budget = self._history_budget
        ceiling = self.config.adaptive_max_budget
        if ceiling is not None:
            required = max(0, tokens + self.config.refresh_period - self.config.recent_window)
            while budget < min(ceiling, required):
                budget = min(ceiling, 2 * budget)
        return budget

    def _next_budget(self, sparsities: Mapping[int, float], thought: Thought,
                     history_attention: Mapping[int, float] | None) -> int:
        budget = self._history_budget
        ceiling = self.config.adaptive_max_budget
        if ceiling is None or not self.needs_budget_probe:
            return budget
        layers = self.config.thought_policy.layers
        if history_attention is None:
            # Cache-only callers can use breadth from their existing sparsity probe.
            needs_history = median(sparsities[index] for index in layers) <= self.config.thought_policy.low
        else:
            if any(index not in history_attention or not 0 <= history_attention[index] <= 1 for index in layers):
                raise ValueError("history attention needs a finite fraction for each calibrated layer")
            # Carry more context across a change of thought when the query still attends to old history.
            boundary = self._decode_tokens and thought is not self._segments[-1].info.thought
            needs_history = median(history_attention[index] for index in layers) >= (0.125 if boundary else 0.25)
        return min(ceiling, 2 * budget) if needs_history else budget

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("cache is closed")

    def _check_arena_device(self, device: torch.device) -> None:
        if self._shared_arena is not None:
            self._shared_arena._check_access(device)

    def _check_placement_stream(self, page: _PagedLayer | _DevicePagedLayer) -> None:
        if isinstance(page, _DevicePagedLayer) and page.slots is not None:
            self._check_arena_device(page.slots.device)

    def _release_failed_frames(self, error: BaseException) -> None:
        if self._shared_arena is None:
            return
        # A request future may retain its exception. Keep the traceback, but
        # release cache-owned objects in unwound library frames.
        pending, visited = [error], set()
        while pending:
            exception = pending.pop()
            if id(exception) in visited:
                continue
            visited.add(id(exception))
            pending.extend(link for link in (exception.__cause__, exception.__context__) if link is not None)
            trace = exception.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                if frame.f_globals.get("__name__", "").startswith("thinkv."):
                    try:
                        frame.clear()
                    except RuntimeError:
                        pass  # The frame is still running its rollback handler.
                trace = trace.tb_next

    def close(self) -> None:
        """End this request and release committed slots for reuse."""
        self._closed = True
        self._segments = ()
        self._pages = None
        self._layer_specs = None
        if self._arena is not None and self._shared_arena is None:
            self._arena.trim()

    @property
    def segments(self) -> tuple[SegmentInfo, ...]:
        return tuple(seg.info for seg in self._segments)

    @property
    def thought_tokens(self) -> dict[Thought, int]:
        """Committed decode-token counts by thought, including evicted tokens."""
        return self._thought_tokens.copy()

    def __len__(self) -> int:
        return sum(seg.info.length for seg in self._segments)

    @property
    def payload_bytes(self) -> int:
        """Actual K/V, quantization scale and tail bytes, excluding position metadata."""
        return sum(buffer.nbytes for segment in self._segments for buffer in segment.buffers)

    def usage(self) -> CacheUsage:
        """Size of resident tensors, plus cumulative overwrites of evicted slots."""
        positions = [block.positions for segment in self._segments for buffer in segment.buffers
                     for block in buffer.blocks]
        positions.extend(buffer.tail.positions for segment in self._segments for buffer in segment.buffers
                         if buffer.tail is not None)
        stores = {}
        for tensor in positions:
            storage = tensor.untyped_storage()
            stores[tensor.device, storage.data_ptr()] = storage.nbytes()
        pages = self._pages or ()
        for page in pages:
            self._check_placement_stream(page)
        tables = [page.kernel_cache[key] for page in pages for key in ("table", "span") if key in page.kernel_cache]
        local = self._arena if self._shared_arena is None else None
        reserved = None
        if self._shared_arena is None:
            reserved = local.reserved if local is not None else 0
        return CacheUsage(len(self), self.payload_bytes, sum(stores.values()),
                          sum(t.numel() * t.element_size() for t in tables),
                          sum(page.slots_reused for page in pages) if self._pages is not None else None,
                          reserved, local.reuses if local is not None else None,
                          sum(page.placement_bytes for page in pages),
                          sum(segment.info.recent_tokens for segment in self._segments))

    def page_table(self, index: int) -> tuple[PageInfo, ...]:
        """Inspect a paged layer's physical block, segment and eviction masks."""
        self._check_layer_index(index)
        if self._pages is None:
            raise ValueError("construct the cache with page_size to enable paging")
        self._check_placement_stream(self._pages[index])
        return self._pages[index].table

    def page_reuses(self, index: int) -> int:
        """Count evicted head-local slots overwritten by a same-thought group."""
        self._check_layer_index(index)
        if self._pages is None:
            raise ValueError("construct the cache with page_size to enable paging")
        self._check_placement_stream(self._pages[index])
        return self._pages[index].slots_reused

    def _validate_pair(self, index: int, key: torch.Tensor, value: torch.Tensor, *,
                       decode: bool, check_finite: bool = True) -> tuple:
        self._check_arena_device(key.device)
        if (key.ndim != 3 or value.ndim != 3 or key.shape[:2] != value.shape[:2]
                or not key.numel() or not value.numel()):
            raise ValueError("each pair must be [kv_heads, tokens, dim] with matching heads and tokens")
        if decode and key.shape[1] != 1:
            raise ValueError("decode requires exactly one token")
        for tensor in (key, value):
            if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError("KV tensors require FP16, BF16 or FP32")
            if check_finite and not torch.isfinite(tensor).all():
                raise ValueError("KV tensors must be finite")
        if key.device != value.device:
            raise ValueError("key and value must be on the same device")
        spec = (key.shape[0], key.shape[2], value.shape[2], key.dtype, value.dtype, key.device)
        if self._layer_specs is not None and spec != self._layer_specs[index]:
            raise ValueError("KV heads, dimensions, dtypes and devices must stay fixed per layer")
        return spec

    def _require_layer_count(self, layers) -> None:
        if len(layers) != self.num_layers:
            raise ValueError(f"expected exactly {self.num_layers} key/value pairs")

    def _check_layer_index(self, index: int) -> None:
        if type(index) is not int or not 0 <= index < self.num_layers:
            raise IndexError("layer index out of range")

    def _segment_info(self, thought: Thought, start: int, length: int) -> SegmentInfo:
        return SegmentInfo(start, thought, length, 0, self.config.format_for(thought))

    def _anneal(self, segment: _Route) -> None:
        if self.config.prefill_last_resort and segment.info.start < self._prefill_tokens:
            return
        stage = segment.info.eviction_count
        if segment.info.history_tokens and stage < len(self.config.retention):
            target = segment.info.recent_tokens + min(segment.info.history_tokens, self.config.retention[stage])
            segment.shrink(target, stage + 1)

    def _enforce_budget(self, segments: list[_Route], *, active: bool, budget: int) -> None:
        if self.config.components is Components.TBQ:
            return
        protected_prefix = self._prefill_tokens if self.config.prefill_last_resort else 0
        size = sum(seg.info.history_tokens for seg in segments)
        while size > budget:
            eligible = []
            for index, segment in enumerate(segments):
                info = segment.info
                # A segment can regrow after reaching its floor and then close.
                # Reapply that floor before dropping another segment below it.
                start = min(info.eviction_count, len(self.config.retention) - 1)
                for stage in range(start, len(self.config.retention)):
                    if self.config.retention[stage] < info.history_tokens:
                        eligible.append((info.start < protected_prefix, info.thought, info.start, index, stage))
                        break
            if eligible:
                _, _, _, index, stage = min(eligible)
                route = segments[index]
                protected = active and index == len(segments) - 1 and not route.info.recent_tokens
                target = self.config.retention[stage] + route.info.recent_tokens
                size -= route.info.length - target
                route.shrink(target, stage + 1, protect_newest=protected)
                continue
            if not self.config.hard_budget:
                return
            closed = [index for index in range(len(segments) - int(active)) if segments[index].info.history_tokens]
            if closed:
                index = min(closed, key=lambda j: (segments[j].info.start < protected_prefix,
                                                   segments[j].info.thought, segments[j].info.start))
                old = segments[index]
                removed = min(size - budget, old.info.history_tokens)
                if removed == old.info.length:
                    segments.pop(index)
                else:
                    newest = index == len(segments) - 1
                    old.shrink(old.info.length - removed, old.info.eviction_count, protect_newest=newest)
                    old.operations.append("seal")
                size -= removed
            else:
                # A configured budget can be smaller than a single retention floor.
                segment = segments[0]
                recent = segment.info.recent_tokens
                segment.shrink(budget + recent, segment.info.eviction_count, protect_newest=not recent)
                size = budget

    def _apply(self, route: _Route, index: int, data: LayerKV | None) -> _Buffer:
        buffer = route.apply(index, data, self.config)
        if self._arena is not None:
            return buffer.in_arena(self._arena, self.config.group_size, route.info.thought)
        return buffer

    @torch.no_grad()
    def prefill(self, layers: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Store a completed prompt as reasoning in refresh-period segments."""
        try:
            self._prefill(layers)
        except BaseException as error:
            self._release_failed_frames(error)
            raise

    def _prefill(self, layers: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self._require_open()
        if self.next_position:
            raise ValueError("prefill can only be loaded into an empty cache")
        self._require_layer_count(layers)
        specs = tuple(self._validate_pair(i, k, v, decode=False) for i, (k, v) in enumerate(layers))
        tokens = layers[0][0].shape[1]
        if any(key.shape[1] != tokens for key, _ in layers):
            raise ValueError("layers must share token count")
        routes = []
        group = self.config.group_size
        for start in range(0, tokens, self.config.refresh_period):
            stop = min(start + self.config.refresh_period, tokens)
            recent = max(0, stop - max(start, tokens - self.config.recent_window))
            info = replace(self._segment_info(Thought.REASONING, start, stop - start), recent_tokens=recent)
            if self.config.prefill_full_precision:
                info = replace(info, format=Format.FULL)
            buffers = []
            for key, value in layers:
                partial = LayerKV(key[:, start:stop], value[:, start:stop], _positions(key[:, start:stop], start))
                buffers.append(_Buffer().append(partial, info.format, group, recent).seal(info.format, group, recent))
            routes.append(_Route(info, _Segment(info, tuple(buffers))))
        budget = self._admission_budget(tokens)
        self._enforce_budget(routes, active=False, budget=budget)
        segments = tuple(
            _Segment(route.info, tuple(self._apply(route, i, None) for i in range(self.num_layers)))
            for route in routes
        )
        if self._pages is not None:
            try:
                self._pages = tuple(
                    page.reconcile([(seg.info, seg.buffers[i]) for seg in segments], specs[i][0])
                    for i, page in enumerate(self._pages)
                )
            except BaseException:
                # The generator closes over the staged segments.
                segments = ()
                raise
        self._segments = segments
        self._prefill_tokens = tokens
        self._layer_specs = specs
        self._history_budget = budget

    def begin_step(self, sparsities: Mapping[int, float] | None = None, *,
                   history_attention: Mapping[int, float] | None = None) -> "DecodeStep":
        """Plan one decode token for layerwise execution with an atomic commit."""
        self._require_open()
        thought, routes, budget = self._plan_step(self._segments, self._decode_tokens, sparsities,
                                                history_attention=history_attention)
        return DecodeStep(self, thought, routes, budget=budget)

    def _plan_step(self, segments: tuple[_Segment, ...], decode_tokens: int,
                   sparsities: Mapping[int, float] | None, *, history_attention: Mapping[int, float] | None = None
                   ) -> tuple[Thought, list[_Route], int]:
        routes = [_Route(segment.info, segment) for segment in segments]
        window = self.config.recent_window
        position = self._prefill_tokens + decode_tokens
        ended_transition = False
        if decode_tokens % self.config.refresh_period == 0:
            if sparsities is None:
                raise ValueError("refresh requires sparsities for all calibrated layers")
            thought = self.config.thought_policy.classify(sparsities)
            if self.config.initial_reasoning and not decode_tokens:
                thought = Thought.REASONING
            if decode_tokens:
                previous = routes[-1]
                if not previous.info.recent_tokens:
                    previous.operations.append("seal")
                ended_transition = (self.config.components is not Components.TBQ
                                    and previous.info.thought is Thought.TRANSITION)
            routes.append(_Route(self._segment_info(thought, position, 0), None))
        else:
            if sparsities is not None:
                raise ValueError("sparsities are only accepted at a refresh")
            thought = routes[-1].info.thought
        active = routes[-1]
        if window and position >= window:
            oldest = next(route for route in routes if route.info.recent_tokens)
            oldest.info = replace(oldest.info, recent_tokens=oldest.info.recent_tokens - 1)
            if oldest is not active:
                oldest.operations.append("age")
        if ended_transition and self.config.eviction_policy is EvictionPolicy.TRANSITION:
            for route in routes[:-2]:
                self._anneal(route)
        active.operations.append("append")
        active.info = replace(active.info, length=active.info.length + 1,
                              recent_tokens=active.info.recent_tokens + int(window > 0))
        # Controller shadow steps never cross a refresh, so their committed budget remains valid.
        budget = self._history_budget
        if sparsities is not None:
            budget = self._next_budget(sparsities, thought, history_attention)
        self._enforce_budget(routes, active=True, budget=budget)
        return thought, routes, budget

    @torch.no_grad()
    def step(
        self,
        layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
        sparsities: Mapping[int, float] | None = None,
        *, history_attention: Mapping[int, float] | None = None,
    ) -> Thought:
        """Append one decode token across layers, returning its assigned thought."""
        self._require_layer_count(layers)
        with self.begin_step(sparsities, history_attention=history_attention) as transaction:
            for index, (key, value) in enumerate(layers):
                transaction._stage(index, key, value)
            return transaction.commit()

    @torch.no_grad()
    def layer(self, index: int) -> LayerKV:
        """Materialize a layer for reference attention, including original positions."""
        self._require_open()
        self._check_layer_index(index)
        if not self._segments:
            raise ValueError("cache is empty")
        self._check_arena_device(self._layer_specs[index][-1])
        try:
            if self._pages is not None:
                return self._pages[index].materialize()
            return _join([segment.buffers[index].read() for segment in self._segments])
        except BaseException as error:
            self._release_failed_frames(error)
            raise

    @torch.no_grad()
    def probe(self, index: int, query: torch.Tensor, new_key: torch.Tensor) -> float:
        """Measure a refresh probe over retained keys plus the uncommitted token."""
        self._require_open()
        self._check_arena_device(new_key.device)
        self._check_layer_index(index)
        if new_key.ndim != 3 or new_key.shape[1] != 1:
            raise ValueError("new_key must have one token")
        if not self._segments:
            return decode_sparsity(query, new_key)
        cached = self.layer(index)
        key = torch.cat((cached.keys, new_key), dim=1)
        positions = torch.cat((cached.positions, _positions(new_key, self.next_position)), dim=1)
        return decode_sparsity(query, key, positions)


class DecodeStep:
    """Stage a layer's new KV, attend to its updated cache, then commit all layers."""

    def __init__(self, cache: ThinKVCache, thought: Thought, routes: list[_Route], *, budget: int | None = None):
        self._cache = cache
        self.thought = thought
        self.position = cache.next_position
        self._budget = cache.history_budget if budget is None else budget
        self._routes = routes
        self._can_stage_tail = (bool(routes) and len(routes) == len(cache._segments)
                                and routes[-1].source is cache._segments[-1]
                                and routes[-1].operations == ["append"]
                                and all(not route.operations or route.operations == ["age"] for route in routes[:-1]))
        self._aging = (next((index for index, route in enumerate(routes[:-1]) if route.operations), None)
                       if self._can_stage_tail else None)
        self._layers: dict[int, tuple[_Buffer, ...]] = {}
        self._specs: dict[int, tuple] = {}
        self._pages: dict[int, _PagedLayer | _DevicePagedLayer] = {}
        self._closed = False

    def _require_current(self) -> None:
        self._cache._require_open()
        if self._closed or self.position != self._cache.next_position:
            raise RuntimeError("decode step is stale")

    def __enter__(self) -> "DecodeStep":
        self._require_current()
        return self

    def __exit__(self, exc_type, error, traceback) -> None:
        self.abort()
        if error is not None:
            self._cache._release_failed_frames(error)

    def abort(self) -> None:
        """Release staged cells and mark this transaction unusable."""
        self._closed = True
        self._routes.clear()
        self._layers.clear()
        self._specs.clear()
        self._pages.clear()

    def _stage_tail(self, index: int, data: LayerKV) -> tuple[_Buffer, ...] | None:
        if not self._can_stage_tail:
            return None
        segments = self._cache._segments
        previous = segments[-1].buffers[index]
        length = previous.tail.keys.shape[1] if previous.tail is not None else 0
        group = self._cache.config.group_size
        recent = self._routes[-1].info.recent_tokens
        if length + 1 - recent >= group:
            return None
        if self._aging is not None:
            aged = segments[self._aging].buffers[index].tail
            protected = self._routes[self._aging].info.recent_tokens
            # Aging alone leaves the tail tensor intact until a group can be packed.
            if not protected or aged.keys.shape[1] - protected >= group:
                return None
        active = previous.append(data, self._routes[-1].info.format, group, recent)
        return tuple(segment.buffers[index] for segment in segments[:-1]) + (active,)

    @torch.no_grad()
    def _stage(self, index: int, key: torch.Tensor, value: torch.Tensor, *,
               check_finite: bool = True) -> tuple[_Buffer, ...]:
        self._require_current()
        self._cache._check_layer_index(index)
        if index in self._layers:
            raise ValueError(f"layer {index} was already staged")
        spec = self._cache._validate_pair(index, key, value, decode=True, check_finite=check_finite)
        data = LayerKV(key, value, _positions(key, self.position))
        try:
            tail_only = self._stage_tail(index, data)
            if tail_only is not None:
                self._layers[index] = tail_only
                if self._cache._pages is not None:
                    tails = tuple(buffer.tail for buffer in tail_only if buffer.tail is not None)
                    self._pages[index] = replace(self._cache._pages[index], tails=tails)
            else:
                self._layers[index] = tuple(self._cache._apply(route, index, data) for route in self._routes)
            if self._cache._pages is not None and tail_only is None:
                segments = [(route.info, buffer) for route, buffer in zip(self._routes, self._layers[index])]
                try:
                    self._pages[index] = self._cache._pages[index].reconcile(segments, spec[0])
                finally:
                    segments.clear()
        except BaseException as error:
            self._unstage(index)
            self._cache._release_failed_frames(error)
            raise
        self._specs[index] = spec
        return self._layers[index]

    def _unstage(self, index: int) -> None:
        self._layers.pop(index, None)
        self._specs.pop(index, None)
        self._pages.pop(index, None)

    @torch.no_grad()
    def update_layer(self, index: int, key: torch.Tensor, value: torch.Tensor) -> LayerKV:
        """Stage one projected token and return this layer's post-compression KV."""
        self._stage(index, key, value)
        try:
            return _join([buffer.read() for buffer in self._layers[index]])
        except BaseException as error:
            self._unstage(index)
            self._cache._release_failed_frames(error)
            raise

    @torch.no_grad()
    def attend_layer(self, index: int, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                     *, scale: float | None = None, backend: str = "torch") -> torch.Tensor:
        """Stage one layer and attend directly over its staged physical pages."""
        self._cache._check_arena_device(key.device)
        if self._cache._pages is None:
            raise ValueError("construct the cache with page_size to enable paging")
        if backend not in ("torch", "triton"):
            raise ValueError("paged attention backend must be torch or triton")
        if (key.ndim != 3 or not key.shape[0] or query.ndim != 2 or not query.shape[0]
                or query.shape[-1] != key.shape[-1] or query.shape[0] % key.shape[0]
                or query.device != key.device or not query.is_floating_point()
                or (scale is not None and not math.isfinite(scale)) or not torch.isfinite(query).all()):
            raise ValueError("query and scale must be finite, with valid query heads, width and device")
        self._stage(index, key, value)
        try:
            if backend == "triton":
                try:
                    from thinkv.kernels.attention import attend
                except ModuleNotFoundError as exc:
                    if exc.name == "triton":
                        raise ImportError("install thinkv[triton] for fused CUDA attention") from exc
                    raise
                return attend(self._pages[index], query, scale=scale)
            return self._pages[index].attend(query, scale=scale)
        except BaseException as error:
            self._unstage(index)
            self._cache._release_failed_frames(error)
            raise

    def _prepare_commit(self) -> "_PreparedCommit":
        self._require_current()
        cache = self._cache
        if len(self._layers) != cache.num_layers:
            raise ValueError("must stage every layer before committing")
        indices = range(cache.num_layers)
        segments = tuple(
            _Segment(route.info, tuple(self._layers[i][segment] for i in indices))
            for segment, route in enumerate(self._routes)
        )
        specs = tuple(self._specs[i] for i in indices)
        pages = tuple(self._pages[i] for i in indices) if cache._pages is not None else None
        thought_tokens = cache._thought_tokens.copy()
        thought_tokens[self.thought] += 1
        return _PreparedCommit(segments, specs, pages, cache._decode_tokens + 1, thought_tokens)

    def _publish(self, prepared: "_PreparedCommit") -> Thought:
        cache = self._cache
        cache._segments = prepared.segments
        cache._layer_specs = prepared.specs
        cache._pages = prepared.pages
        cache._decode_tokens = prepared.decode_tokens
        cache._thought_tokens = prepared.thought_tokens
        cache._history_budget = self._budget
        self.abort()
        return self.thought

    def commit(self) -> Thought:
        """Publish a complete token after all layer snapshots are ready."""
        return self._publish(self._prepare_commit())


@dataclass(frozen=True)
class _PreparedCommit:
    segments: tuple[_Segment, ...]
    specs: tuple
    pages: tuple[_PagedLayer | _DevicePagedLayer, ...] | None
    decode_tokens: int
    thought_tokens: dict[Thought, int]
