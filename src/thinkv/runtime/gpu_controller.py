"""GPU request slots and fused decode replay between cache maintenance steps."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from thinkv.algorithm.cache import LayerKV, _Segment, _positions
from thinkv.algorithm.policy import Components, ThinKVConfig
from thinkv.kernels.attention import _DTYPE, _directory, _paged_attention

if TYPE_CHECKING:
    from thinkv.runtime.cuda_graphs import DecodeGraphs
    from thinkv.transformers import TransformersThinKV


@triton.jit
def _stage_kv(Q, K, V, RawK, RawV, Active, State, Error, HEADS: tl.constexpr,
              Q_WIDTH: tl.constexpr, KV_WIDTH: tl.constexpr, WIDTH: tl.constexpr,
              RING: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Active + row)
    position = tl.load(State + 2 * slot)
    q = tl.load(Q + row * Q_WIDTH + column, column < Q_WIDTH, 0).to(tl.float32)
    k = tl.load(K + row * KV_WIDTH + column, column < KV_WIDTH, 0)
    v = tl.load(V + row * KV_WIDTH + column, column < KV_WIDTH, 0)
    valid = (tl.abs(q) < float("inf")) & (tl.abs(k.to(tl.float32)) < float("inf"))
    valid &= tl.abs(v.to(tl.float32)) < float("inf")
    if tl.min(valid.to(tl.int32)) == 0:
        tl.atomic_or(Error, 1, sem="relaxed")
    offset = ((slot * HEADS + column // WIDTH) * RING + position % RING) * WIDTH + column % WIDTH
    tl.store(RawK + offset, k, column < KV_WIDTH)
    tl.store(RawV + offset, v, column < KV_WIDTH)


@triton.jit
def _advance(Active, State):
    slot = tl.load(Active + tl.program_id(0))
    offsets = 2 * slot + tl.arange(0, 2)
    tl.store(State + offsets, tl.load(State + offsets) + 1)


@dataclass
class _RequestSlot:
    index: int
    session: "TransformersThinKV"
    shadow: tuple[_Segment, ...] | None = None
    pending: int = 0
    directory_width: int = 0

    @property
    def position(self) -> int:
        return self.session.cache.next_position + self.pending

    @property
    def retained(self) -> int:
        segments = self.shadow if self.shadow is not None else self.session.cache._segments
        return sum(segment.info.length for segment in segments)

    def plan(self, ring: int) -> tuple[_Segment, ...] | None:
        cache = self.session.cache
        decode_tokens = cache._decode_tokens + self.pending
        if decode_tokens % cache.config.refresh_period == 0:
            return None
        segments = self.shadow if self.shadow is not None else cache._segments
        _, routes, _ = cache._plan_step(segments, decode_tokens, None)
        if (len(routes) != len(segments) or routes[-1].source is not segments[-1]
                or routes[-1].operations != ["append"]):
            return None
        total = 1 + self.pending
        for index, (segment, route) in enumerate(zip(segments, routes, strict=True)):
            if route.source is not segment:
                return None
            tail = segment.buffers[0].tail
            length = tail.keys.shape[1] if tail is not None else 0
            total += length
            recent = route.info.recent_tokens
            group = cache.config.group_size
            if index == len(routes) - 1:
                if length + self.pending + 1 - recent >= group:
                    return None
            elif route.operations and (route.operations != ["age"] or not recent or length - recent >= group):
                return None
        if total > ring:
            return None
        return tuple(_Segment(route.info, segment.buffers)
                     for segment, route in zip(segments, routes, strict=True))


class GPUDecodeController:
    """Run stable-layout decode in a single graph and checkpoint before maintenance.

    The owning stream serializes input, graph replay, publication, and slot reuse.
    Committed packed pages keep their existing arena leases across fast steps.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device, config: ThinKVConfig, capacity: int,
                 graphs: "DecodeGraphs | None", *, fused_kv_decode: bool | None = None):
        if device.type != "cuda" or capacity < 1 or config.recent_window < 1:
            raise ValueError("the GPU controller requires CUDA, request slots, and a protected recent window")
        if model.model.rotary_emb.rope_type not in ("default", "llama3"):
            raise ValueError("the GPU controller requires static RoPE")
        if graphs is not None and (graphs.model is not model or graphs.device != device):
            raise ValueError("the decode graphs must share the controller's model and device")
        attention = model.model.layers[0].self_attn
        self.model, self.device, self.graphs, self.config = model, device, graphs, config
        self.stream = torch.cuda.current_stream(device)
        self.heads = attention.k_proj.out_features // attention.head_dim
        self.width = attention.head_dim
        self.ring = config.recent_window + config.group_size
        self.group = config.group_size
        self.has_full = config.components is Components.TBE or config.prefill_full_precision
        self.dtype = attention.k_proj.weight.dtype
        if self.dtype not in _DTYPE or self.width > 256:
            raise ValueError("the GPU controller requires Triton-supported attention dimensions and dtype")
        supports_fusion = (self.dtype == torch.bfloat16 and self.width == 128
                           and attention.q_proj.out_features == 4 * self.heads * self.width
                           and torch.cuda.get_device_capability(device) >= (8, 9))
        if fused_kv_decode and not supports_fusion:
            raise ValueError("fused KV decode requires BF16, head dimension 128, and four query heads per KV head")
        self.fused_kv_decode = supports_fusion if fused_kv_decode is None else fused_kv_decode
        layers = len(model.model.layers)
        shape = (layers, capacity, self.heads, self.ring, self.width)
        self.keys = torch.empty(shape, dtype=self.dtype, device=device)
        self.values = torch.empty_like(self.keys)
        self.directories = torch.empty((layers, capacity, 6), device=device, dtype=torch.long)
        self.state = torch.empty((capacity, 2), device=device, dtype=torch.long)
        self._available = list(reversed(range(capacity)))
        self._live: dict[int, _RequestSlot] = {}
        self._graph_key = (object(),)
        self.steps = 0
        self.tokens = 0
        self.fused_steps = 0

    def _check_stream(self) -> None:
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("use the GPU controller on its owning CUDA stream")

    def attach(self, session: "TransformersThinKV") -> _RequestSlot:
        self._check_stream()
        if (session.model is not self.model or session.device != self.device
                or session._paged_attention != "triton" or session.cache.config != self.config):
            raise ValueError("request sessions must share the controller's model, device, and cache configuration")
        session._require_decode()
        if any(slot.session.cache is session.cache for slot in self._live.values()):
            raise ValueError("a request cache can only own one controller slot")
        if not self._available:
            raise RuntimeError("vLLM exceeded the GPU controller request capacity")
        slot = _RequestSlot(self._available.pop(), session)
        self._live[slot.index] = slot
        return slot

    def release(self, slot: _RequestSlot) -> None:
        self._check_stream()
        if self._live.get(slot.index) is not slot:
            raise ValueError("request slot is no longer live")
        del self._live[slot.index]
        slot.shadow = None
        slot.pending = 0
        self._available.append(slot.index)

    def _indices(self, position: int, length: int) -> torch.Tensor:
        return torch.arange(position - length, position, device=self.device).remainder_(self.ring)

    def _load(self, slot: _RequestSlot) -> None:
        cache = slot.session.cache
        rows, raw_keys, raw_values = [], [], []
        tail_count = sum(tail.keys.shape[1] for tail in cache._pages[0].tails)
        for page in cache._pages:
            table = _directory(page, self.device)
            rows.append((table.data_ptr(), page.kernel_cache["span"].data_ptr(), table.shape[-1],
                         self.ring * self.width, self.width, 1))
            if len(page.tails) == 1:
                raw_keys.append(page.tails[0].keys)
                raw_values.append(page.tails[0].values)
            elif page.tails:
                raw_keys.append(torch.cat([tail.keys for tail in page.tails], dim=1))
                raw_values.append(torch.cat([tail.values for tail in page.tails], dim=1))
        if tail_count:
            indices = self._indices(slot.position, tail_count)
            self.keys[:, slot.index].index_copy_(2, indices, torch.stack(raw_keys))
            self.values[:, slot.index].index_copy_(2, indices, torch.stack(raw_values))
        self.directories[:, slot.index].copy_(torch.tensor(rows, device=self.device))
        self.state[slot.index].copy_(torch.tensor((slot.position, tail_count), device=self.device))
        slot.directory_width = max(row[2] for row in rows)

    def _forward(self, session: "TransformersThinKV", tokens: torch.Tensor,
                 active: torch.Tensor, fused_width: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        backbone = self.model.model
        vocab = backbone.embed_tokens.num_embeddings
        invalid = (tokens < 0) | (tokens >= vocab)
        error = invalid.any().to(torch.int32) * 2
        hidden = backbone.embed_tokens(tokens.masked_fill(invalid, 0))
        position = self.state[:, 0].index_select(0, active)[:, None]
        rotary = backbone.rotary_emb(hidden, position)
        fused = None
        if fused_width is not None:
            from thinkv.kernels.kv_fusion import FusedKVDecode

        for index, layer in enumerate(backbone.layers):
            query, keys, values = session._paged_qkv(layer, hidden, rotary)
            query = query[:, :, 0].contiguous()
            keys, values = keys.contiguous(), values.contiguous()
            raw_k, raw_v = self.keys[index], self.values[index]
            if fused_width is not None:
                if fused is None:
                    fused = FusedKVDecode(query, fused_width, chunk=64 if tokens.shape[0] <= 2 else 128)
                result = fused(query, keys, values, raw_k, raw_v, active, self.state, self.directories[index],
                               error, group_size=self.group, scale=layer.self_attn.scaling, has_full=self.has_full)
                hidden = session._paged_output(layer, hidden, result)
                continue
            q_heads = query.shape[1]
            _stage_kv[(tokens.shape[0], triton.cdiv(self.width * q_heads, 256))](
                query, keys, values, raw_k, raw_v, active, self.state, error,
                self.heads, self.width * q_heads, self.width * self.heads, self.width, self.ring, 256,
            )
            result = torch.empty_like(query)
            dtype = _DTYPE[self.dtype]
            limit = torch.finfo(self.dtype).max
            _paged_attention[(q_heads, tokens.shape[0])](
                query, None, None, raw_k, raw_v, result, self.directories[index],
                q_heads // self.heads, 0, self.heads, self.width, self.width, self.group, layer.self_attn.scaling,
                0, 0, 0, 0, 0, 0, 0, 16, triton.next_power_of_2(self.width),
                triton.next_power_of_2(self.width), dtype, dtype, limit, limit,
                False, self.has_full, active, self.state, self.ring, num_warps=4,
            )
            hidden = session._paged_output(layer, hidden, result)
        return self.model.lm_head(backbone.norm(hidden)), error

    def decode(self, slots: list[_RequestSlot], tokens: torch.Tensor) -> torch.Tensor | None:
        """Try one uniform cohort, with no visible mutations on failure."""
        self._check_stream()
        if (not slots or len({slot.index for slot in slots}) != len(slots)
                or any(self._live.get(slot.index) is not slot for slot in slots)):
            raise ValueError("decode needs distinct live request slots")
        if tokens.shape != (len(slots), 1) or tokens.dtype != torch.long or tokens.device != self.device:
            raise ValueError("input_ids must be int64 [requests, 1] on the model device")
        plans = [slot.plan(self.ring) for slot in slots]
        if any(plan is None for plan in plans):
            for slot in slots:
                self.flush(slot)
            return None
        for slot in slots:
            if not slot.pending:
                self._load(slot)
        active = torch.tensor([slot.index for slot in slots], device=self.device)
        fused_width = None
        if self.fused_kv_decode:
            width = max(slot.directory_width for slot in slots)
            # Bound split workspace and the number of graphs per batch size.
            if width <= 4096:
                fused_width = max(128, triton.next_power_of_2(width)) if width else 0

        def forward(ids, rows):
            return self._forward(slots[0].session, ids, rows, fused_width)

        if self.graphs is not None and len(slots) <= self.graphs.max_batch_size:
            logits, error = self.graphs.run((*self._graph_key, fused_width), forward, tokens, active)
            logits = logits.clone()
        else:
            logits, error = forward(tokens, active)
        status = error.item()
        if status & 2:
            raise ValueError("batch contains a token ID outside the embedding vocabulary")
        if status & 4:
            raise RuntimeError("fused KV directory exceeded its graph bound")
        if status:
            raise ValueError("paged Q/K/V must be finite")
        _advance[(len(slots),)](active, self.state)
        for slot, plan in zip(slots, plans, strict=True):
            slot.shadow = plan
            slot.pending += 1
        self.steps += 1
        self.tokens += len(slots)
        self.fused_steps += fused_width is not None
        return logits

    def flush(self, slot: _RequestSlot) -> None:
        """Publish the raw ring suffix to the existing cache for maintenance."""
        self._check_stream()
        if self._live.get(slot.index) is not slot:
            raise ValueError("request slot is no longer live")
        if not slot.pending:
            return
        session = slot.session
        cache = session.cache
        active = slot.shadow[-1]
        indices = self._indices(slot.position, slot.pending)
        raw_keys = self.keys[:, slot.index].index_select(2, indices)
        raw_values = self.values[:, slot.index].index_select(2, indices)
        raw_positions = _positions(raw_keys[0], cache.next_position)
        layers, pages, recent = [], [], {}
        for index, page in enumerate(cache._pages):
            keys, values, positions = raw_keys[index], raw_values[index], raw_positions
            buffer = active.buffers[index]
            if buffer.tail is not None:
                keys, values, positions = (torch.cat((previous, current), dim=1) for previous, current in
                                           zip((buffer.tail.keys, buffer.tail.values, buffer.tail.positions),
                                               (keys, values, positions), strict=True))
            tail = LayerKV(keys, values, positions)
            layers.append(replace(buffer, tail=tail))
            tails = tuple(segment.buffers[index].tail for segment in slot.shadow[:-1]
                          if segment.buffers[index].tail is not None)
            pages.append(replace(page, tails=(*tails, tail)))
            if index in session._recent_keys:
                history = torch.cat((session._recent_keys[index], raw_keys[index]), dim=1)
                recent[index] = history[:, 1 - session.sparsity_window:].contiguous()
        cache._segments = (*slot.shadow[:-1], replace(active, buffers=tuple(layers)))
        cache._pages = tuple(pages)
        cache._decode_tokens += slot.pending
        cache._thought_tokens[active.info.thought] += slot.pending
        session._recent_keys = recent
        slot.shadow = None
        slot.pending = 0
