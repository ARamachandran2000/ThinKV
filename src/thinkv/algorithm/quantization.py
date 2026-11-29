"""Packed reference codecs for ThinKV.

Quinary uses the AutoFP2 levels {-2, -1, 0, 1, 2} in ThinKV's packed E2M1
layout. See AutoEMatic, Section 3.2, https://arxiv.org/abs/2611.10165.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from thinkv.algorithm.policy import Format

_FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0
_NVFP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_LOW_BIT_MAX = {Format.TERNARY: 1.0, Format.QUINARY: 2.0, Format.NVFP4: _NVFP4_LEVELS[-1]}


def _pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    lanes = 8 // bits
    codes = F.pad(codes, (0, -codes.shape[-1] % lanes))
    fields = codes.reshape(*codes.shape[:-1], -1, lanes)
    shifts = torch.arange(lanes, device=codes.device, dtype=torch.uint8) * bits
    return (fields << shifts).sum(-1, dtype=torch.int32).to(torch.uint8)


def _unpack(data: torch.Tensor, bits: int) -> torch.Tensor:
    shifts = torch.arange(8 // bits, device=data.device, dtype=torch.uint8) * bits
    return ((data.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(-2)


@dataclass(frozen=True)
class PackedTensor:
    """Encoded payload and scales, with the metadata needed to decode it."""

    data: torch.Tensor
    scale: torch.Tensor
    format: Format
    axis: int
    axis_length: int
    group_size: int
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.data, self.scale))

    def dequantize(self) -> torch.Tensor:
        if self.format is Format.FULL:
            return self.data.movedim(-1, self.axis)
        if self.format is Format.FP8:
            values = self.data.float() * self.scale
        else:
            bits = 2 if self.format is Format.TERNARY else 4
            groups = self.scale.shape[-1]
            codes = _unpack(self.data, bits)[..., :groups * self.group_size]
            codes = codes.reshape(*self.scale.shape, self.group_size)
            if self.format is Format.TERNARY:
                values = (codes == 1).float() - (codes == 2).float()
            else:
                levels = self.scale.new_tensor(_NVFP4_LEVELS, dtype=torch.float32)
                values = levels[(codes & 7).long()] * torch.where(codes & 8 != 0, -1, 1)
            values = (values * self.scale.float().unsqueeze(-1)).flatten(-2)
        maximum = torch.finfo(self.dtype).max
        return values[..., :self.axis_length].clamp(-maximum, maximum).to(self.dtype).movedim(-1, self.axis)


@torch.no_grad()
def quantize(tensor: torch.Tensor, format: Format, *, group_size: int = 16, axis: int = -1) -> PackedTensor:
    """Quantize along axis using packed E2M1, ternary, quinary, or scaled E4M3.

    The low-bit formats use one E4M3 scale per group. Quinary uses the E2M1
    storage layout with a five-level codebook. FP8 uses one FP32 scale for
    the entire input tensor. FULL stores the data at source precision.
    """
    format = Format(format)
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not tensor.numel():
        raise ValueError("quantization expects a nonempty FP16, BF16 or FP32 tensor")
    if not torch.isfinite(tensor).all():
        raise ValueError("quantization expects finite values")
    if type(group_size) is not int or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not -tensor.ndim <= axis < tensor.ndim:
        raise ValueError("axis is out of range")
    axis %= tensor.ndim
    values = tensor.movedim(axis, -1)
    length = values.shape[-1]
    if format is Format.FULL:
        data = values.clone(memory_format=torch.contiguous_format)
        return PackedTensor(data, tensor.new_empty(0), format, axis, length, group_size, tensor.dtype)
    values = values.to(torch.float32).contiguous()
    if format is Format.FP8:
        scale = (values.abs().amax() / _FP8_MAX).clamp_min(torch.finfo(torch.float32).tiny)
        data = (values / scale).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8).contiguous()
    else:
        groups = F.pad(values, (0, -length % group_size)).unflatten(-1, (-1, group_size))
        ideal_scale = groups.abs().amax(-1) / _LOW_BIT_MAX[format]
        min_scale = 2 ** -9  # Smallest positive E4M3 subnormal.
        scale = torch.where(ideal_scale > 0, ideal_scale.clamp(min_scale, _FP8_MAX), 0).to(_FP8)
        denominator = scale.float().unsqueeze(-1).clamp_min(min_scale)
        if format is Format.TERNARY:
            large = groups.abs() / denominator > 0.5
            codes = torch.where(large, torch.where(groups < 0, 2, 1), 0).to(torch.uint8)
            data = _pack(codes.flatten(-2), 2)
        else:
            magnitude = groups.abs() / denominator
            if format is Format.QUINARY:
                # E2M1 magnitudes 0, 1, and 2 occupy codes 0, 2, and 4.
                codes = 2 * ((magnitude > 0.5).to(torch.uint8) + (magnitude > 1.5).to(torch.uint8))
            else:
                levels = groups.new_tensor(_NVFP4_LEVELS)
                midpoints = (levels[:-1] + levels[1:]) * 0.5
                codes = torch.bucketize(magnitude, midpoints)
                # A midpoint tie goes to the code with an even low bit.
                midpoint = midpoints[codes.clamp_max(len(midpoints) - 1)]
                codes = codes + ((codes % 2 == 1) & (magnitude == midpoint))
            data = _pack((codes.to(torch.uint8) | ((groups < 0).to(torch.uint8) << 3)).flatten(-2), 4)
    return PackedTensor(data, scale, format, axis, length, group_size, tensor.dtype)


def _quantize_block_pair(keys: torch.Tensor, values: torch.Tensor, format: Format,
                         group_size: int) -> tuple[PackedTensor, PackedTensor]:
    if (keys.is_cuda and values.device == keys.device and torch.version.hip is None
            and format in _LOW_BIT_MAX and group_size in (4, 8, 16, 32, 64)
            and keys.shape[0] <= 128 and keys.shape[1] <= group_size
            and max(keys.shape[-1], values.shape[-1]) <= 256
            and torch.cuda.get_device_capability(keys.device) >= (8, 9)):
        try:
            from thinkv.kernels.quantization import pack_group_pair
        except ModuleNotFoundError as exc:
            if exc.name != "triton":
                raise
        else:
            return pack_group_pair(keys, values, format, group_size)
    return (quantize(keys, format, group_size=group_size, axis=1),
            quantize(values, format, group_size=group_size, axis=2))
