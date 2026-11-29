"""Single-query CUDA attention that reads packed TBQ lanes in physical slot order."""

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from thinkv.algorithm.policy import Format

if TYPE_CHECKING:
    from thinkv.storage.device_paging import _DevicePagedLayer
    from thinkv.storage.paging import _PagedLayer

# Quinary uses a subset of E2M1 codes and the same 4-bit layout as NVFP4.
_FORMAT = {Format.TERNARY: 1, Format.NVFP4: 2, Format.QUINARY: 2, Format.FP8: 3, Format.FULL: 4}
_DTYPE = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


@triton.jit(do_not_specialize=["query_length", "key_length", "value_length"])
def _qkv_finite(Q, K, V, Flags, query_length, key_length, value_length, block: tl.constexpr,
                ACCUMULATE: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    q = tl.load(Q + index, index < query_length, 0).to(tl.float32)
    k = tl.load(K + index, index < key_length, 0).to(tl.float32)
    v = tl.load(V + index, index < value_length, 0).to(tl.float32)
    valid = (tl.abs(q) < float("inf")) & (tl.abs(k) < float("inf")) & (tl.abs(v) < float("inf"))
    finite = tl.min(valid.to(tl.int32)) != 0
    if ACCUMULATE:
        if not finite:
            tl.atomic_or(Flags, 1, sem="relaxed")
    else:
        tl.store(Flags + tl.program_id(0), finite)


def qkv_isfinite(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                 *, invalid: torch.Tensor | None = None) -> bool | None:
    """Read the result immediately or record a failure in the decode-step flag."""
    tensors = (query, key, value)
    if not query.is_cuda or not all(t.device == query.device and t.dtype in _DTYPE and t.numel() and t.is_contiguous()
                                    for t in tensors):
        finite = torch.stack([t.isfinite().all() for t in tensors]).all()
        if invalid is not None:
            invalid.bitwise_or_(~finite)
            return None
        return bool(finite)
    block = 1024
    lengths = tuple(t.numel() for t in tensors)
    blocks = triton.cdiv(max(lengths), block)
    with torch.cuda.device(query.device):
        flags = invalid if invalid is not None else torch.empty(blocks, device=query.device, dtype=torch.bool)
        _qkv_finite[(blocks,)](query, key, value, flags, *lengths, block, invalid is not None, num_warps=4)
        return bool(flags.all()) if invalid is None else None


@triton.jit
def _e4m3(code):
    exponent = ((code >> 3) & 15).to(tl.float32)
    mantissa = (code & 7).to(tl.float32)
    magnitude = tl.where(exponent == 0, mantissa * (1 / 512), (1 + mantissa * .125) * tl.exp2(exponent - 7))
    return tl.where((code & 128) != 0, -magnitude, magnitude)


@triton.jit
def _unquantize(code, fmt):
    fp4_code = code & 7
    fp4_abs = tl.where(fp4_code < 5, fp4_code * .5, tl.where(fp4_code < 7, fp4_code - 2, 6))
    fp4 = tl.where((code & 8) != 0, -fp4_abs, fp4_abs)
    ternary = (code == 1).to(tl.float32) - (code == 2).to(tl.float32)
    return tl.where(fmt == 3, _e4m3(code), tl.where(fmt == 2, fp4, ternary))


@triton.jit
def _fp8_scale(address, column, fmt, valid):
    byte = tl.load((address + column).to(tl.pointer_type(tl.uint8)), valid & (fmt < 3), 0)
    scalar = tl.load(address.to(tl.pointer_type(tl.float32)) + tl.zeros(column.shape, tl.int32),
                     valid & (fmt == 3), 0)
    return tl.where(fmt == 3, scalar, _e4m3(byte))


@triton.jit
def _read_packed(
    Table, head, slots, index, k_range, v_range,
    heads: tl.constexpr, key_dim: tl.constexpr, value_dim: tl.constexpr, group: tl.constexpr,
    K_DTYPE: tl.constexpr, V_DTYPE: tl.constexpr, K_MAX: tl.constexpr, V_MAX: tl.constexpr,
    HAS_FULL: tl.constexpr,
):
    base = Table + head * slots + index
    plane = heads * slots
    encoded = tl.load(base, index < slots, 0)
    fmt = (encoded & 255).to(tl.int32)
    lane = (encoded >> 8).to(tl.int32)
    live = fmt != 0
    key_addr = tl.load(base + plane, live, 0)
    key_stride = tl.load(base + 2 * plane, live, 0)
    value_addr = tl.load(base + 3 * plane, live, 0)
    key_scale = tl.load(base + 4 * plane, live, 0)
    value_scale = tl.load(base + 5 * plane, live, 0)
    per_byte = tl.where(fmt == 1, 4, tl.where(fmt == 2, 2, 1))
    bits = tl.where(fmt == 1, 2, tl.where(fmt == 2, 4, 8))
    mask = (1 << bits) - 1

    k_valid = live[:, None] & (k_range[None, :] < key_dim)
    v_valid = live[:, None] & (v_range[None, :] < value_dim)
    k_packed, v_packed = k_valid, v_valid
    if HAS_FULL:
        full = (fmt == 4)[:, None]
        k_packed = k_valid & ~full
        v_packed = v_valid & ~full
    k_addr = key_addr[:, None] + key_stride[:, None] * k_range[None, :] + (lane // per_byte)[:, None]
    k_byte = tl.load(k_addr.to(tl.pointer_type(tl.uint8)), k_packed, 0).to(tl.int32)
    k_code = (k_byte >> ((lane % per_byte) * bits)[:, None]) & mask[:, None]
    k_scale = _fp8_scale(key_scale[:, None], k_range[None, :], fmt[:, None], k_packed)
    k = _unquantize(k_code, fmt[:, None]) * k_scale
    k = tl.clamp(k, -K_MAX, K_MAX).to(K_DTYPE).to(tl.float32)

    v_index = v_range[None, :] // per_byte[:, None]
    v_byte = tl.load((value_addr[:, None] + v_index).to(tl.pointer_type(tl.uint8)), v_packed, 0).to(tl.int32)
    v_shift = (v_range[None, :] % per_byte[:, None]) * bits[:, None]
    v_code = (v_byte >> v_shift) & mask[:, None]
    v_scale = _fp8_scale(value_scale[:, None], v_range[None, :] // group, fmt[:, None], v_packed)
    v = _unquantize(v_code, fmt[:, None]) * v_scale
    v = tl.clamp(v, -V_MAX, V_MAX).to(V_DTYPE).to(tl.float32)
    if HAS_FULL:
        k_column = (key_addr[:, None] + key_stride[:, None] * k_range[None, :]).to(tl.pointer_type(K_DTYPE))
        v_row = value_addr[:, None].to(tl.pointer_type(V_DTYPE))
        full_k = tl.load(k_column + lane[:, None], k_valid & full, 0)
        full_v = tl.load(v_row + v_range[None, :], v_valid & full, 0)
        k = tl.where(full, full_k.to(tl.float32), k)
        v = tl.where(full, full_v.to(tl.float32), v)
    return k, v, live


@triton.jit
def _accumulate(logits, values, valid, maximum, denom, accumulator):
    logits = tl.where(valid, logits, -float("inf"))
    new_max = tl.maximum(maximum, tl.max(logits))
    finite_max = tl.where(new_max == -float("inf"), 0., new_max)
    correction = tl.exp(maximum - finite_max)
    weights = tl.exp(logits - finite_max)
    accumulator = accumulator * correction + tl.sum(weights[:, None] * values, axis=0)
    return new_max, denom * correction + tl.sum(weights), accumulator


@triton.jit(do_not_specialize=["slots", "tail", "tk_h", "tk_t", "tk_d", "tv_h", "tv_t", "tv_d"])
def _paged_attention(
    Q, Table, Span, TailK, TailV, Output, Requests,
    head_groups: tl.constexpr, slots, heads: tl.constexpr,
    key_dim: tl.constexpr, value_dim: tl.constexpr, group: tl.constexpr, scale: tl.constexpr,
    tail, tk_h, tk_t, tk_d, tv_h, tv_t, tv_d,
    block_slots: tl.constexpr, block_k: tl.constexpr, block_v: tl.constexpr,
    K_DTYPE: tl.constexpr, V_DTYPE: tl.constexpr, K_MAX: tl.constexpr, V_MAX: tl.constexpr,
    BATCHED: tl.constexpr, HAS_FULL: tl.constexpr,
    Active=None, State=None, RING: tl.constexpr = 0,
):
    q_id = tl.program_id(0)
    request = tl.program_id(1)
    if RING:
        slot = tl.load(Active + request)
        row = Requests + 6 * slot
        Table = tl.load(row).to(tl.pointer_type(tl.int64))
        Span = tl.load(row + 1).to(tl.pointer_type(tl.int32))
        slots = tl.load(row + 2)
        position = tl.load(State + 2 * slot)
        tail = tl.load(State + 2 * slot + 1) + 1
        tail_start = (position + 1 - tail) % RING
        TailK += slot * heads * RING * key_dim
        TailV += slot * heads * RING * value_dim
        tk_h, tk_t, tk_d = tl.load(row + 3), tl.load(row + 4), tl.load(row + 5)
        tv_h, tv_t, tv_d = tk_h, tk_t, tk_d
    elif BATCHED:
        row = Requests + 12 * request
        Table = tl.load(row).to(tl.pointer_type(tl.int64))
        TailK = tl.load(row + 1).to(tl.pointer_type(K_DTYPE))
        TailV = tl.load(row + 2).to(tl.pointer_type(V_DTYPE))
        slots = tl.load(row + 3)
        tail = tl.load(row + 4)
        tk_h, tk_t, tk_d = tl.load(row + 5), tl.load(row + 6), tl.load(row + 7)
        tv_h, tv_t, tv_d = tl.load(row + 8), tl.load(row + 9), tl.load(row + 10)
        Span = tl.load(row + 11).to(tl.pointer_type(tl.int32))
    head = q_id // head_groups
    output_head = request * tl.num_programs(0) + q_id
    k_range = tl.arange(0, block_k)
    v_range = tl.arange(0, block_v)
    q = tl.load(Q + output_head * key_dim + k_range, k_range < key_dim, 0).to(tl.float32)
    m = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0., tl.float32)
    acc = tl.full((block_v,), 0., tl.float32)
    last_live = tl.load(Span + head)
    for start in range(0, last_live, block_slots):
        index = start + tl.arange(0, block_slots)
        k, v, live = _read_packed(
            Table, head, slots, index, k_range, v_range, heads, key_dim, value_dim,
            group, K_DTYPE, V_DTYPE, K_MAX, V_MAX, HAS_FULL,
        )
        logits = tl.sum(k * q[None, :], axis=1) * scale
        m, denom, acc = _accumulate(logits, v, live, m, denom, acc)

    for start in range(0, tail, block_slots):
        index = start + tl.arange(0, block_slots)
        valid = index < tail
        if RING:
            index = (index + tail_start) % RING
        k = tl.load(TailK + head * tk_h + index[:, None] * tk_t + k_range[None, :] * tk_d,
                    valid[:, None] & (k_range[None, :] < key_dim), 0).to(tl.float32)
        v = tl.load(TailV + head * tv_h + index[:, None] * tv_t + v_range[None, :] * tv_d,
                    valid[:, None] & (v_range[None, :] < value_dim), 0).to(tl.float32)
        logits = tl.sum(k * q[None, :], axis=1) * scale
        m, denom, acc = _accumulate(logits, v, valid, m, denom, acc)
    tl.store(Output + output_head * value_dim + v_range, acc / denom, v_range < value_dim)


@triton.jit(do_not_specialize=["width", "length"])
def _assemble_directory(Order, Groups, Table, Span, width, length, group_size: tl.constexpr,
                        block_size: tl.constexpr):
    head = tl.program_id(1)
    local = tl.program_id(0) * block_size + tl.arange(0, block_size)
    slot = head * width + local
    valid = local < width
    entry = tl.load(Order + slot, valid, 0)
    live = entry != 0
    lane = entry % group_size
    base = Groups + (entry // group_size - 1) * 12
    fmt = tl.load(base, live, 0)
    k_addr = tl.load(base + 1, live, 0) + head * tl.load(base + 2, live, 0)
    k_stride = tl.load(base + 3, live, 0)
    v_addr = tl.load(base + 4, live, 0) + head * tl.load(base + 5, live, 0) + lane * tl.load(base + 6, live, 0)
    ks_addr = tl.load(base + 7, live, 0) + head * tl.load(base + 8, live, 0)
    vs_addr = tl.load(base + 9, live, 0) + head * tl.load(base + 10, live, 0) + lane * tl.load(base + 11, live, 0)
    tl.store(Table + slot, fmt | lane.to(tl.int64) << 8, valid)
    tl.store(Table + length + slot, k_addr, valid)
    tl.store(Table + 2 * length + slot, k_stride, valid)
    tl.store(Table + 3 * length + slot, v_addr, valid)
    tl.store(Table + 4 * length + slot, ks_addr, valid)
    tl.store(Table + 5 * length + slot, vs_addr, valid)
    tl.atomic_max(Span + head, tl.max(tl.where(live, local + 1, 0)), sem="relaxed")


def _group_addresses(block):
    key, value = block.keys, block.values
    if key.format in (Format.FP8, Format.FULL):
        key_head_scale_stride = value_head_scale_stride = 0
        value_scale_stride = 0
    else:
        key_head_scale_stride = key.scale.stride(0)
        value_head_scale_stride = value.scale.stride(0)
        value_scale_stride = value.scale.stride(1)
    key_head, key_column = key.data.stride()[:2]
    value_head, value_row = value.data.stride()[:2]
    if key.format is Format.FULL:
        # The slot table uses byte offsets for both encoded and source-dtype payloads.
        key_bytes, value_bytes = key.data.element_size(), value.data.element_size()
        key_head, key_column = key_head * key_bytes, key_column * key_bytes
        value_head, value_row = value_head * value_bytes, value_row * value_bytes
    return (_FORMAT[key.format], key.data.data_ptr(), key_head, key_column,
            value.data.data_ptr(), value_head, value_row, key.scale.data_ptr(), key_head_scale_stride,
            value.scale.data_ptr(), value_head_scale_stride, value_scale_stride)


def _directory(layer: "_PagedLayer | _DevicePagedLayer", device: torch.device):
    # Retain physical slot order, including dead slots. Trailing unused capacity
    # is trimmed per context so one head doesn't force another to read empty pages.
    if "table" not in layer.kernel_cache:
        order = layer.slot_order(device)
        heads, width = order.shape
        table = torch.empty((6, heads, width), dtype=torch.int64, device=device)
        span = torch.zeros(heads, dtype=torch.int32, device=device)
        if width:
            groups = torch.tensor([_group_addresses(group.block) for group in layer.groups.values()],
                                  dtype=torch.int64, device=device)
            _assemble_directory[(triton.cdiv(width, 128), heads)](
                order, groups, table, span, width, order.numel(), layer.group_size, 128,
            )
        # Arena groups share backing allocations. One view per storage is
        # sufficient to keep its allocator record alive for pointer reads.
        owners = {}
        has_full = False
        for group in layer.groups.values():
            has_full |= group.block.keys.format is Format.FULL
            for payload in (group.block.keys, group.block.values):
                for tensor in (payload.data, payload.scale):
                    if tensor.numel():
                        owners.setdefault(tensor.untyped_storage().data_ptr(), tensor)
        layer.kernel_cache["pointer_owners"] = owners
        layer.kernel_cache["has_full"] = has_full
        layer.kernel_cache["span"] = span
        layer.kernel_cache["table"] = table
    return layer.kernel_cache["table"]


def _attention_spec(layer: "_PagedLayer | _DevicePagedLayer") -> tuple:
    first_group = next(iter(layer.groups.values()), None)
    if first_group is not None:
        block = first_group.block
        key_dim = block.keys.data.shape[1]
        value_dim = block.values.axis_length
        key_dtype, value_dtype = block.keys.dtype, block.values.dtype
    else:
        if not layer.tails:
            raise ValueError("Triton attention requires a nonempty context")
        tail = layer.tails[0]
        key_dim, value_dim = tail.keys.shape[-1], tail.values.shape[-1]
        key_dtype, value_dtype = tail.keys.dtype, tail.values.dtype
    return layer.heads, layer.group_size, key_dim, value_dim, key_dtype, value_dtype


def _tail(layer: "_PagedLayer", query: torch.Tensor,
          candidate: tuple[torch.Tensor, torch.Tensor] | None) -> tuple:
    parts = [(tail.keys, tail.values) for tail in layer.tails]
    if candidate is not None:
        parts.append(candidate)
    if not parts:
        return query, query, 0, (0,) * 6  # Pointers are unused when tail size is zero.
    if len(parts) == 1:
        key, value = parts[0]
    else:
        key, value = (torch.cat(items, dim=1) for items in zip(*parts, strict=True))
    return key, value, key.shape[1], (*key.stride(), *value.stride())


def _launch(layers: tuple["_PagedLayer", ...], query: torch.Tensor, scale: float | None,
            candidate: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
    heads, group_size, key_dim, value_dim, key_dtype, value_dtype = spec = _attention_spec(layers[0])
    if not heads or not query.shape[1] or query.shape[1] % heads:
        raise ValueError("query heads must be grouped over the KV heads")
    if query.shape[2] != key_dim or max(key_dim, value_dim) > 256:
        raise ValueError("Triton attention requires matching K/Q width and K/V dimensions <= 256")
    if any(_attention_spec(layer) != spec for layer in layers[1:]):
        raise ValueError("batched Triton requests must share KV head count, group size, widths and dtypes")
    if candidate is not None:
        keys, values = candidate
        prefix = (len(layers), heads, 1)
        if (keys.shape != (*prefix, key_dim) or values.shape != (*prefix, value_dim)
                or keys.device != query.device or values.device != query.device
                or keys.dtype != key_dtype or values.dtype != value_dtype):
            raise ValueError("candidate K/V must match the retained contexts and contain one token per row")
    query = query.contiguous()
    with torch.cuda.device(query.device):
        stream = torch.cuda.current_stream(query.device)
        query.record_stream(stream)
        batched = len(layers) > 1
        has_full = False
        rows = []
        owners = {}
        # Candidate concatenation can allocate new tensors. Keep every tail
        # alive until the kernel using their integer addresses is enqueued.
        tails = [_tail(layer, query, None if candidate is None else (keys[row], values[row]))
                 for row, layer in enumerate(layers)]
        for layer, (tail_key, tail_value, tail_size, tail_strides) in zip(layers, tails):
            table = _directory(layer, query.device)
            has_full |= layer.kernel_cache["has_full"]
            span = layer.kernel_cache["span"]
            table.record_stream(stream)
            span.record_stream(stream)
            if tail_size:
                tail_key.record_stream(stream)
                tail_value.record_stream(stream)
            owners.update(layer.kernel_cache["pointer_owners"])
            if batched:
                rows.append((table.data_ptr(), tail_key.data_ptr(), tail_value.data_ptr(),
                             table.shape[-1], tail_size, *tail_strides, span.data_ptr()))
        # Integer addresses hide these backing allocations from the allocator.
        for owner in owners.values():
            owner.record_stream(stream)
        requests = torch.tensor(rows, dtype=torch.int64, device=query.device) if batched else query
        result = torch.empty((*query.shape[:2], value_dim), dtype=query.dtype, device=query.device)
        _paged_attention[(query.shape[1], len(layers))](
            query, table, span, tail_key, tail_value, result, requests,
            query.shape[1] // heads, table.shape[-1], heads, key_dim, value_dim,
            group_size, key_dim ** -0.5 if scale is None else scale, tail_size, *tail_strides,
            16, triton.next_power_of_2(key_dim), triton.next_power_of_2(value_dim),
            _DTYPE[key_dtype], _DTYPE[value_dtype],
            torch.finfo(key_dtype).max, torch.finfo(value_dtype).max, batched, has_full, num_warps=4,
        )
    return result


def attend_batch(layers: tuple["_PagedLayer", ...], query: torch.Tensor, *,
                 scale: float | None = None,
                 candidate: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """Read packed contexts and optional uncommitted K/V in a single launch."""
    if query.device.type != "cuda" or query.dtype not in _DTYPE:
        raise ValueError("Triton attention requires a CUDA FP16, BF16 or FP32 query")
    if query.ndim != 3 or not layers or len(layers) != query.shape[0]:
        raise ValueError("query must be [requests, query_heads, key_dim] with one context per request")
    return _launch(layers, query, scale, candidate)


def attend(layer: "_PagedLayer", query: torch.Tensor, *, scale: float | None = None) -> torch.Tensor:
    """Read one packed context with fused dequantization and online softmax."""
    if query.ndim != 2:
        raise ValueError("query must be [query_heads, key_dim]")
    return attend_batch((layer,), query.unsqueeze(0), scale=scale)[0]
