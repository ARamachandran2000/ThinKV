"""Experimental CUDA-graph-friendly KV append and split grouped-query attention."""

import torch
import triton
import triton.language as tl

from thinkv.algorithm.policy import Format
from .attention import _read_packed, _unquantize
from .quantization import _encode_rows


@triton.jit
def _attention_tile(q, k, v, live, maximum, total, acc, SCALE: tl.constexpr):
    scores = tl.dot(q, tl.trans(k)) * SCALE
    scores = tl.where(live[None, :], scores, -float("inf"))
    next_max = tl.maximum(maximum, tl.max(scores, axis=1))
    center = tl.where(next_max == -float("inf"), 0., next_max)
    weights = tl.exp(scores - center[:, None])
    carry = tl.exp(maximum - center)
    # Keep the FP32 softmax weights to approximately two BF16 mantissas.
    hi = weights.to(tl.bfloat16)
    lo = (weights - hi.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(hi, v, acc * carry[:, None])
    acc = tl.dot(lo, v, acc)
    return next_max, total * carry + tl.sum(weights, axis=1), acc


@triton.jit
def _pack_rows(codes, BITS: tl.constexpr):
    row_count: tl.constexpr = codes.shape[0]
    lanes: tl.constexpr = 8 // BITS
    byte_count: tl.constexpr = 16 // lanes
    shifted = codes << (tl.arange(0, 16) % lanes * BITS)[None, :]
    return tl.sum(tl.reshape(shifted, (row_count, byte_count, lanes)), 2).to(tl.uint8)


@triton.jit
def _age_group(RawK, RawV, KeyCodes, KeyScales, ValueCodes, ValueScales, Error, offset, ring_base,
               start, RING: tl.constexpr, BITS: tl.constexpr, QUINARY: tl.constexpr, WRITE: tl.constexpr):
    token = tl.arange(0, 16)
    dim = tl.arange(0, 128)
    bytes_per_group: tl.constexpr = 16 * BITS // 8
    byte = tl.arange(0, bytes_per_group)
    address = offset * 128 * bytes_per_group + dim[:, None] * bytes_per_group + byte[None, :]
    scale_address = offset * 128 + dim
    if WRITE:
        ring = (start + token) % RING
        k = tl.load(RawK + ring_base + dim[:, None] + ring[None, :] * 128).to(tl.float32)
        v = tl.load(RawV + ring_base + ring[:, None] * 128 + dim[None, :]).to(tl.float32)
        v = tl.reshape(v, (128, 16))
        k_ok = tl.abs(k) < float("inf")
        v_ok = tl.abs(v) < float("inf")
        if tl.min(tl.min((k_ok & v_ok).to(tl.int32), 1), 0) == 0:
            tl.atomic_or(Error, 1, sem="relaxed")
        k_code, k_scale = _encode_rows(tl.where(k_ok, k, 0.), BITS, QUINARY)
        v_code, v_scale = _encode_rows(tl.where(v_ok, v, 0.), BITS, QUINARY)
        tl.store(KeyCodes + address, _pack_rows(k_code, BITS))
        tl.store(ValueCodes + address, _pack_rows(v_code, BITS))
        tl.store(KeyScales + scale_address, k_scale)
        tl.store(ValueScales + scale_address, v_scale)
    else:
        lanes: tl.constexpr = 8 // BITS
        packed = offset * 128 * bytes_per_group + dim[:, None] * bytes_per_group + (token // lanes)[None, :]
        shift = ((token % lanes) * BITS)[None, :]
        k_code = (tl.load(KeyCodes + packed).to(tl.int32) >> shift) & ((1 << BITS) - 1)
        v_code = (tl.load(ValueCodes + packed).to(tl.int32) >> shift) & ((1 << BITS) - 1)
        k_scale = tl.load(KeyScales + scale_address)
        v_scale = tl.load(ValueScales + scale_address)
    tag: tl.constexpr = 1 if BITS == 2 else 2
    limit: tl.constexpr = 3.3895313892515355e38
    k = _unquantize(k_code, tag) * k_scale[:, None].to(tl.float32)
    v = _unquantize(v_code, tag) * v_scale[:, None].to(tl.float32)
    return (tl.trans(tl.clamp(k, -limit, limit).to(tl.bfloat16)),
            tl.reshape(tl.clamp(v, -limit, limit).to(tl.bfloat16), (16, 128)))


@triton.jit
def _pack_aged_group(RawK, RawV, Active, State, KeyCodes, KeyScales, ValueCodes, ValueScales, Error,
                     HEADS: tl.constexpr, RING: tl.constexpr, BITS: tl.constexpr, QUINARY: tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1)
    slot = tl.load(Active + row)
    position = tl.load(State + slot * 2)
    older = tl.load(State + slot * 2 + 1)
    if older >= 16:
        _age_group(RawK, RawV, KeyCodes, KeyScales, ValueCodes, ValueScales, Error, row * HEADS + head,
                   (slot * HEADS + head) * RING * 128, (position - older) % RING, RING, BITS, QUINARY, True)
    else:
        tl.atomic_or(Error, 8, sem="relaxed")


@triton.jit
def _cache_tiles(
    Q, K, V, RawK, RawV, Active, State, Descriptors, Error, Output, Partial, Stats,
    KeyCodes, KeyScales, ValueCodes, ValueScales,
    BATCH: tl.constexpr, HEADS: tl.constexpr, SCALE: tl.constexpr, GROUP: tl.constexpr,
    WIDTH: tl.constexpr, RING: tl.constexpr, CHUNK: tl.constexpr, TILE: tl.constexpr, MAX_SLOTS: tl.constexpr,
    HAS_FULL: tl.constexpr, LIMIT: tl.constexpr, FUSE_APPEND: tl.constexpr, SINGLE_PART: tl.constexpr,
    AGE_BITS: tl.constexpr, QUINARY: tl.constexpr, FUSE_AGE: tl.constexpr,
):
    head = tl.program_id(0)
    row = tl.program_id(1)
    part = tl.program_id(2)
    slot = tl.load(Active + row)
    descriptor = Descriptors + slot * 6
    q_lane = tl.arange(0, 16)
    dim = tl.arange(0, WIDTH)
    q_row = (row * HEADS + head) * 4 + q_lane
    q = tl.load(Q + q_row[:, None] * WIDTH + dim[None, :], q_lane[:, None] < 4, 0)
    span = tl.load(descriptor + 1).to(tl.pointer_type(tl.int32))
    last_live = tl.load(span + head)
    maximum = tl.full((16,), -float("inf"), tl.float32)
    total = tl.full((16,), 0., tl.float32)
    acc = tl.full((16, WIDTH), 0., tl.float32)

    if SINGLE_PART or part == 0:
        if last_live > MAX_SLOTS:
            tl.atomic_or(Error, 4, sem="relaxed")
        position = tl.load(State + slot * 2)
        older = tl.load(State + slot * 2 + 1)
        start = (position - older) % RING
        ring_base = (slot * HEADS + head) * RING * WIDTH
        if FUSE_APPEND:
            candidate = (row * HEADS + head) * WIDTH + dim
            key = tl.load(K + candidate)
            value = tl.load(V + candidate)
            q_ok = tl.min(tl.min((tl.abs(q.to(tl.float32)) < float("inf")).to(tl.int32), 1), 0)
            kv_ok = tl.min(((tl.abs(key.to(tl.float32)) < float("inf")) &
                            (tl.abs(value.to(tl.float32)) < float("inf"))).to(tl.int32), 0)
            if (q_ok & kv_ok) == 0:
                tl.atomic_or(Error, 1, sem="relaxed")
            # Each head has one append owner. This CTA uses the candidate
            # directly and never reloads the location it just wrote.
            tl.store(RawK + ring_base + position % RING * WIDTH + dim, key)
            tl.store(RawV + ring_base + position % RING * WIDTH + dim, value)
        first_raw: tl.constexpr = 16 if AGE_BITS else 0
        for raw_offset in range(first_raw, older + 1, TILE):
            raw_index = raw_offset + tl.arange(0, TILE)
            addr = ring_base + ((raw_index + start) % RING)[:, None] * WIDTH + dim[None, :]
            in_ring = raw_index < older if FUSE_APPEND else raw_index <= older
            raw_key = tl.load(RawK + addr, in_ring[:, None], 0)
            raw_value = tl.load(RawV + addr, in_ring[:, None], 0)
            if FUSE_APPEND:
                raw_key = tl.where(raw_index[:, None] == older, key[None, :], raw_key)
                raw_value = tl.where(raw_index[:, None] == older, value[None, :], raw_value)
            maximum, total, acc = _attention_tile(q, raw_key, raw_value, raw_index <= older,
                                                  maximum, total, acc, SCALE)
    elif AGE_BITS and part == 1:
        position = tl.load(State + slot * 2)
        older = tl.load(State + slot * 2 + 1)
        if older >= 16:
            aged_key, aged_value = _age_group(
                RawK, RawV, KeyCodes, KeyScales, ValueCodes, ValueScales, Error, row * HEADS + head,
                (slot * HEADS + head) * RING * WIDTH, (position - older) % RING,
                RING, AGE_BITS, QUINARY, FUSE_AGE,
            )
            all_live = tl.full((16,), True, tl.int1)
            maximum, total, acc = _attention_tile(q, aged_key, aged_value, all_live, maximum, total, acc, SCALE)
        else:
            tl.atomic_or(Error, 8, sem="relaxed")
    else:
        table = tl.load(descriptor).to(tl.pointer_type(tl.int64))
        slots = tl.load(descriptor + 2)
        prior_parts: tl.constexpr = 2 if AGE_BITS else 1
        begin = (part - prior_parts) * CHUNK
        end = tl.minimum(begin + CHUNK, last_live)
        for offset in range(begin, end, TILE):
            index = offset + tl.arange(0, TILE)
            k, v, live = _read_packed(
                table, head, slots, index, dim, dim, HEADS, WIDTH, WIDTH, GROUP,
                tl.bfloat16, tl.bfloat16, LIMIT, LIMIT, HAS_FULL,
            )
            maximum, total, acc = _attention_tile(q, k.to(tl.bfloat16), v.to(tl.bfloat16),
                                                  live, maximum, total, acc, SCALE)

    if SINGLE_PART:
        tl.store(Output + q_row[:, None] * WIDTH + dim[None, :], acc / total[:, None], q_lane[:, None] < 4)
    else:
        output = part * BATCH * HEADS * 4 + q_row
        tl.store(Partial + output[:, None] * WIDTH + dim[None, :], acc, q_lane[:, None] < 4)
        tl.store(Stats + output * 2, maximum, q_lane < 4)
        tl.store(Stats + output * 2 + 1, total, q_lane < 4)


@triton.jit
def _merge_tiles(
    Partial, Stats, Output, ROWS: tl.constexpr, WIDTH: tl.constexpr,
    PARTS: tl.constexpr, BLOCK_PARTS: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK_PARTS)
    dim = tl.arange(0, WIDTH)
    offset = part * ROWS + row
    maximum = tl.load(Stats + offset * 2, part < PARTS, -float("inf"))
    total = tl.load(Stats + offset * 2 + 1, part < PARTS, 0.)
    weights = tl.exp(maximum - tl.max(maximum, 0))
    acc = tl.load(Partial + offset[:, None] * WIDTH + dim[None, :], part[:, None] < PARTS, 0.)
    result = tl.sum(acc * weights[:, None], 0) / tl.sum(total * weights, 0)
    tl.store(Output + row * WIDTH + dim, result)


class FusedKVDecode:
    """Fixed-shape experiment for BF16, four query heads per KV head, and width 128.

    The caller owns the packed allocations and provides contiguous tensors and
    distinct active slots. Each descriptor's live span must fit in max_slots,
    including on replay. The ring must have room for the candidate. Error bit 1
    signals nonfinite input and bit 4 signals a live span that exceeds max_slots.
    Publish the cursor only after checking the flag. Output and workspace are
    reused on the owning stream. In the separate-append ablation, the caller
    stages and validates Q/K/V before launching this operator.

    The aging experiment stages one group of 16 old ring entries per request
    into `aged` using the requested format and excludes those entries from the
    raw attention partition. Bit 8 signals an incomplete aged group. The
    caller owns format selection, placement, and publication of staged bytes.
    """

    def __init__(self, query: torch.Tensor, max_slots: int, *, chunk: int = 128,
                 age_format: Format | str | None = None):
        batch, q_heads, width = query.shape
        if (not query.is_cuda or not query.is_contiguous() or query.dtype != torch.bfloat16
                or width != 128 or q_heads % 4
                or not batch or not q_heads or max_slots < 0 or chunk < 32 or chunk % 32):
            raise ValueError("expected CUDA BF16 GQA4 width 128 and a chunk divisible by 32")
        self.batch, self.heads, self.width = batch, q_heads // 4, width
        self.chunk = chunk
        self.max_slots = max_slots
        if age_format is not None:
            age_format = Format(age_format)
        allowed_formats = (None, Format.NVFP4, Format.QUINARY, Format.TERNARY)
        if age_format not in allowed_formats:
            raise ValueError("aging requires NVFP4, quinary or ternary storage")
        self.age_bits = 2 if age_format is Format.TERNARY else 4 if age_format is not None else 0
        self.quinary = age_format is Format.QUINARY
        self.parts = 1 + triton.cdiv(max_slots, chunk) + bool(self.age_bits)
        self.partial = self.stats = None
        if self.parts > 1:
            self.partial = torch.empty((self.parts, batch, q_heads, width), dtype=torch.float32, device=query.device)
            self.stats = torch.empty((self.parts, batch, q_heads, 2), dtype=torch.float32, device=query.device)
        self.output = torch.empty_like(query)
        self.aged = (None,) * 4
        if self.age_bits:
            # Staged output in the same physical layout as the ordinary codec.
            prefix = (batch * self.heads,)
            bytes_per_group = 16 * self.age_bits // 8
            self.aged = (
                torch.empty((*prefix, 128, bytes_per_group), dtype=torch.uint8, device=query.device),
                torch.empty((*prefix, 128, 1), dtype=torch.float8_e4m3fn, device=query.device),
                torch.empty((*prefix, 16, 8 * bytes_per_group), dtype=torch.uint8, device=query.device),
                torch.empty((*prefix, 16, 8), dtype=torch.float8_e4m3fn, device=query.device),
            )

    def pack_aged_group(self, raw_keys, raw_values, active, state, error):
        """Separate packing pass for the aging ablation."""
        if not self.age_bits:
            raise ValueError("the operator has no aging group")
        _pack_aged_group[(self.heads, self.batch)](
            raw_keys, raw_values, active, state, *self.aged, error,
            self.heads, raw_keys.shape[2], self.age_bits, self.quinary,
            num_warps=4, enable_fp_fusion=False,
        )

    def __call__(self, query, keys, values, raw_keys, raw_values, active, state, descriptors, error,
                 *, group_size: int, scale: float, has_full: bool = False, fuse_append: bool = True,
                 fuse_age: bool = True):
        if self.age_bits and group_size != 16:
            raise ValueError("aging expects one group of 16 entries")
        _cache_tiles[(self.heads, self.batch, self.parts)](
            query, keys, values, raw_keys, raw_values, active, state, descriptors, error,
            self.output, self.partial, self.stats, *self.aged,
            self.batch, self.heads, scale, group_size, self.width, raw_keys.shape[2], self.chunk, 32, self.max_slots,
            has_full, torch.finfo(torch.bfloat16).max, fuse_append, self.parts == 1, num_warps=4,
            AGE_BITS=self.age_bits, QUINARY=self.quinary, FUSE_AGE=fuse_age,
            enable_fp_fusion=not self.age_bits,
        )
        if self.parts > 1:
            rows = self.batch * self.heads * 4
            _merge_tiles[(rows,)](self.partial, self.stats, self.output, rows, self.width,
                                  self.parts, triton.next_power_of_2(self.parts), num_warps=4)
        return self.output
