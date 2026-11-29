"""Fused Ada-or-newer packing of one low-bit K/V group."""

import torch
import triton
import triton.language as tl

from thinkv.algorithm.policy import Format
from thinkv.algorithm.quantization import PackedTensor


@triton.jit
def _scale_code(scale):
    # Round directly from FP32. Lowering an FP8 cast through FP16 can round
    # twice at an E4M3 midpoint. Scale is nonnegative and bounded by 448.
    bits = scale.to(tl.uint32, bitcast=True)
    high = (bits >> 20).to(tl.int32)
    residue = bits & 0xfffff
    carry = (residue > 0x80000) | ((residue == 0x80000) & ((high & 1) != 0))
    normal = high - (120 * 8) + carry.to(tl.int32)
    scaled = scale * 512.
    base = tl.floor(scaled).to(tl.int32)
    fraction = scaled - base.to(tl.float32)
    carry = (fraction > .5) | ((fraction == .5) & ((base & 1) != 0))
    return tl.where(scale < 2.0**-6, base + carry.to(tl.int32), normal).to(tl.uint8)


@triton.jit
def _encode_rows(entries, BITS: tl.constexpr, QUINARY: tl.constexpr):
    maximum = tl.max(tl.abs(entries), axis=1)
    # Torch's CUDA division by the scalar 6 multiplies by its FP32 reciprocal.
    if QUINARY:
        ideal = maximum * 0.5
    else:
        ideal = maximum * (1.0 / 6.0) if BITS == 4 else maximum
    bounded_scale = tl.where(ideal > 0., tl.clamp(ideal, 2.0**-9, 448.), 0.)
    encoded_scale = _scale_code(bounded_scale).to(tl.float8e4nv, bitcast=True)
    denominator = tl.maximum(encoded_scale.to(tl.float32), 2.0**-9)
    magnitude = tl.div_rn(tl.abs(entries), denominator[:, None])
    if QUINARY:
        code = 2 * ((magnitude > .5).to(tl.int32) + (magnitude > 1.5).to(tl.int32))
        code |= tl.where(entries < 0., 8, 0)
    elif BITS == 4:
        # Alternating strict comparisons implement the even midpoint code.
        code = ((magnitude > .25).to(tl.int32) + (magnitude >= .75).to(tl.int32)
                + (magnitude > 1.25).to(tl.int32) + (magnitude >= 1.75).to(tl.int32)
                + (magnitude > 2.5).to(tl.int32) + (magnitude >= 3.5).to(tl.int32)
                + (magnitude > 5.).to(tl.int32))
        code |= tl.where(entries < 0., 8, 0)
    else:
        code = tl.where(magnitude > .5, tl.where(entries < 0., 2, 1), 0)
    return code, encoded_scale


@triton.jit(do_not_specialize=["tokens"])
def _pack_pair(keys, values, key_codes, key_scales, value_codes, value_scales, invalid, tokens,
               kh, kt, kd, vh, vt, vd, KEY_WIDTH: tl.constexpr, VALUE_WIDTH: tl.constexpr,
               VALUE_GROUPS: tl.constexpr, GROUP: tl.constexpr, BITS: tl.constexpr, QUINARY: tl.constexpr,
               TILE: tl.constexpr):
    head = tl.program_id(1)
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, GROUP)
    is_key = row < KEY_WIDTH
    value_row = row - KEY_WIDTH
    real_value = ~is_key & (value_row < tokens * VALUE_GROUPS)
    value_token = value_row // VALUE_GROUPS
    value_channel = (value_row % VALUE_GROUPS)[:, None] * GROUP + lane[None, :]
    key = tl.load(keys + head * kh + lane[None, :] * kt + row[:, None] * kd,
                  is_key[:, None] & (lane[None, :] < tokens), other=0).to(tl.float32)
    value = tl.load(values + head * vh + value_token[:, None] * vt + value_channel * vd,
                    real_value[:, None] & (value_channel < VALUE_WIDTH), other=0).to(tl.float32)
    entries = tl.where(is_key[:, None], key, value)
    finite = tl.abs(entries) <= 3.4028234663852886e38
    if tl.sum(tl.sum((~finite).to(tl.int32), axis=1), axis=0):
        tl.atomic_or(invalid, 1, sem="relaxed")
    entries = tl.where(finite, entries, 0.)

    code, encoded_scale = _encode_rows(entries, BITS, QUINARY)

    lanes_per_byte: tl.constexpr = 8 // BITS
    bytes_per_group: tl.constexpr = GROUP // lanes_per_byte
    shifted = code << ((lane % lanes_per_byte) * BITS)[None, :]
    packed = tl.sum(tl.reshape(shifted, (TILE, bytes_per_group, lanes_per_byte)), axis=2).to(tl.uint8)
    byte = tl.arange(0, bytes_per_group)
    key_offset = head * KEY_WIDTH + row
    value_offset = head * tokens * VALUE_GROUPS + value_row
    tl.store(key_codes + key_offset[:, None] * bytes_per_group + byte[None, :], packed, is_key[:, None])
    tl.store(value_codes + value_offset[:, None] * bytes_per_group + byte[None, :], packed, real_value[:, None])
    tl.store(key_scales + key_offset, encoded_scale, is_key)
    tl.store(value_scales + value_offset, encoded_scale, real_value)


def pack_group_pair(keys: torch.Tensor, values: torch.Tensor, format: Format,
                    group_size: int) -> tuple[PackedTensor, PackedTensor]:
    """Pack cache-shaped K and V with the same layout as the Torch codec."""
    heads, tokens, key_width = keys.shape
    value_width = values.shape[-1]
    bits = 2 if format is Format.TERNARY else 4
    bytes_per_group = group_size * bits // 8
    value_groups = triton.cdiv(value_width, group_size)
    device = keys.device
    kd = torch.empty((heads, key_width, bytes_per_group), dtype=torch.uint8, device=device)
    vd = torch.empty((heads, tokens, value_groups * bytes_per_group), dtype=torch.uint8, device=device)
    ks = torch.empty((heads, key_width, 1), dtype=torch.float8_e4m3fn, device=device)
    vs = torch.empty((heads, tokens, value_groups), dtype=torch.float8_e4m3fn, device=device)
    invalid = torch.zeros((), dtype=torch.int32, device=device)
    tile = 16
    with torch.cuda.device(device):
        _pack_pair[(triton.cdiv(key_width + tokens * value_groups, tile), heads)](
            keys, values, kd, ks, vd, vs, invalid, tokens, *keys.stride(), *values.stride(),
            key_width, value_width, value_groups, group_size, bits, format is Format.QUINARY, tile,
            num_warps=4, enable_fp_fusion=False,
        )
        if invalid.item():
            raise ValueError("quantization expects finite values")
    return (PackedTensor(kd, ks, format, 1, tokens, group_size, keys.dtype),
            PackedTensor(vd, vs, format, 2, value_width, group_size, values.dtype))
