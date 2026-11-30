"""Configuration and thought classification for ThinKV."""
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, Enum
import math

import torch


class Thought(IntEnum):
    """Numeric codes also encode the importance order in the paper."""

    TRANSITION = 0
    EXECUTION = 1
    REASONING = 2


class Format(str, Enum):
    TERNARY = "ternary"
    QUINARY = "quinary"
    NVFP4 = "nvfp4"
    FP8 = "fp8"
    FULL = "full"


class Components(str, Enum):
    """The full algorithm and the two component ablations in the paper."""

    BOTH = "both"
    TBQ = "tbq"
    TBE = "tbe"


class EvictionPolicy(str, Enum):
    """Choose when the historical retention schedule is applied."""

    BUDGET = "budget"
    TRANSITION = "transition"


@dataclass(frozen=True)
class ThoughtPolicy:
    """Selected zero-based layers and two calibrated sparsity fractions."""

    layers: tuple[int, ...]
    low: float
    high: float

    def __post_init__(self):
        object.__setattr__(self, "layers", tuple(self.layers))
        if not self.layers or any(type(i) is not int or i < 0 for i in self.layers):
            raise ValueError("layers must contain nonnegative integer layer indices")
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("layers must be unique")
        if not 0 <= self.low < self.high <= 1:
            raise ValueError("thresholds must satisfy 0 <= low < high <= 1")

    def classify(self, sparsities: Mapping[int, float]) -> Thought:
        missing = set(self.layers).difference(sparsities)
        if missing:
            raise ValueError(f"Missing sparsity measurements for layers {sorted(missing)}")
        scores = [float(sparsities[i]) for i in self.layers]
        if any(not 0 <= score <= 1 for score in scores):
            raise ValueError("sparsity measurements must be finite fractions in [0, 1]")
        average = math.fsum(scores) / len(scores)
        if average >= self.high:
            return Thought.TRANSITION
        if average >= self.low:
            return Thought.REASONING
        return Thought.EXECUTION


@dataclass(frozen=True)
class ThinKVConfig:
    thought_policy: ThoughtPolicy
    budget: int = 1024
    refresh_period: int = 128
    group_size: int = 16
    retention: tuple[int, ...] = (64, 32, 16, 8, 4)
    reasoning_format: Format = Format.NVFP4
    kmeans_iterations: int = 12
    hard_budget: bool = True
    components: Components = Components.BOTH
    transition_format: Format = Format.TERNARY
    initial_reasoning: bool = True
    recent_window: int = 32
    prefill_last_resort: bool = True
    prefill_full_precision: bool = False
    eviction_policy: EvictionPolicy = EvictionPolicy.BUDGET
    adaptive_max_budget: int | None = None

    @classmethod
    def from_dict(cls, settings: Mapping, *, archived: bool = False) -> "ThinKVConfig":
        """Load serialized settings, preserving the eviction behavior of older reports."""
        values = dict(settings)
        policy = values["thought_policy"]
        if isinstance(policy, Mapping):
            values["thought_policy"] = ThoughtPolicy(**policy)
        if "transition_annealing" in values:
            anneal = values.pop("transition_annealing")
            if type(anneal) is not bool or "eviction_policy" in values:
                raise ValueError("invalid legacy eviction policy")
            values["eviction_policy"] = EvictionPolicy.TRANSITION if anneal else EvictionPolicy.BUDGET
        elif archived:
            values.setdefault("eviction_policy", EvictionPolicy.TRANSITION)
        return cls(**values)

    def __post_init__(self):
        for name in ("budget", "refresh_period", "group_size", "kmeans_iterations"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        object.__setattr__(self, "retention", tuple(self.retention))
        if not self.retention or any(type(r) is not int or r < 1 for r in self.retention):
            raise ValueError("retention must contain positive integer sizes")
        if any(a <= b for a, b in zip(self.retention, self.retention[1:])):
            raise ValueError("retention must be strictly descending")
        object.__setattr__(self, "reasoning_format", Format(self.reasoning_format))
        if self.reasoning_format not in (Format.NVFP4, Format.FP8):
            raise ValueError("reasoning_format must be NVFP4 or FP8")
        object.__setattr__(self, "components", Components(self.components))
        object.__setattr__(self, "transition_format", Format(self.transition_format))
        if self.transition_format not in (Format.TERNARY, Format.QUINARY, Format.NVFP4):
            raise ValueError("transition_format must be ternary, quinary, or NVFP4")
        if type(self.initial_reasoning) is not bool:
            raise ValueError("initial_reasoning must be a boolean")
        if type(self.prefill_last_resort) is not bool:
            raise ValueError("prefill_last_resort must be a boolean")
        if type(self.prefill_full_precision) is not bool:
            raise ValueError("prefill_full_precision must be a boolean")
        object.__setattr__(self, "eviction_policy", EvictionPolicy(self.eviction_policy))
        if type(self.recent_window) is not int or self.recent_window < 0:
            raise ValueError("recent_window must be a nonnegative integer")
        if self.adaptive_max_budget is not None:
            if type(self.adaptive_max_budget) is not int or self.adaptive_max_budget <= self.budget:
                raise ValueError("adaptive_max_budget must be an integer greater than budget")
            if (self.components is Components.TBQ or not self.hard_budget
                    or self.eviction_policy is not EvictionPolicy.BUDGET):
                raise ValueError("adaptive retention requires hard, budget-driven eviction")

    def format_for(self, thought: Thought) -> Format:
        if self.components is Components.TBE:
            return Format.FULL
        return {
            Thought.REASONING: self.reasoning_format,
            Thought.EXECUTION: Format.NVFP4,
            Thought.TRANSITION: self.transition_format,
        }[thought]


def row_sparsity(logits: torch.Tensor, visible: torch.Tensor | None = None) -> torch.Tensor:
    """Fraction below 1% of each row's max attention weight.

    Input contains scaled pre-softmax logits. True entries of an optional
    broadcastable mask are visible. An all-masked row has no defined sparsity.
    """
    if not logits.is_floating_point() or logits.ndim == 0 or logits.shape[-1] == 0:
        raise ValueError("logits must have a nonempty floating-point key dimension")
    if visible is not None and visible.dtype != torch.bool:
        raise ValueError("visible must be a boolean mask")
    allowed = torch.isfinite(logits) if visible is None else visible & torch.isfinite(logits)
    scores = logits.to(torch.float64 if logits.dtype == torch.float64 else torch.float32)
    scores = scores.masked_fill(~allowed, -torch.inf)
    cutoff = scores.amax(dim=-1, keepdim=True) + math.log(0.01)
    return ((scores < cutoff) & allowed).sum(-1) / allowed.sum(-1)


def _decode_logits(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Single-token GQA logits [kv_heads, query_groups, tokens]."""
    if (query.ndim != 2 or key.ndim != 3 or not key.shape[0] or not key.shape[1]
            or not key.shape[2] or not query.shape[0] or query.shape[1] != key.shape[2]
            or query.shape[0] % key.shape[0]):
        raise ValueError("expected Q [query_heads, key_dim] and K [kv_heads, tokens, key_dim] for GQA")
    if query.device != key.device or not query.is_floating_point() or not key.is_floating_point():
        raise ValueError("query and key must be floating point on the same device")
    grouped = query.reshape(key.shape[0], -1, key.shape[-1]).float()
    logits = (grouped @ key.float().transpose(-1, -2)) * (key.shape[-1] ** -0.5)
    if not torch.isfinite(logits).all():
        raise ValueError("decode logits must be finite")
    return logits


def decode_sparsity(
    query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor | None = None
) -> float:
    """Measure the pooled attention distribution specified in Appendix C.2.

    Positions align distributions when TBE retains different tokens per head.
    With a shared token order the caller can omit positions.
    """
    weights = _decode_logits(query, key).amax(dim=1).softmax(-1)
    if positions is None:
        distribution = weights.mean(0)
    else:
        if positions.shape != weights.shape or positions.device != key.device or positions.dtype != torch.long:
            raise ValueError("positions must be int64 [kv_heads, tokens] on the key device")
        union, ids = torch.unique(positions.flatten(), sorted=True, return_inverse=True)
        distribution = weights.new_zeros(union.numel()).scatter_add_(0, ids, weights.flatten())
        distribution /= weights.shape[0]
    return (distribution < 0.01 * distribution.max()).float().mean().item()


def decode_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Reference full-context single-token GQA over retained, post-RoPE keys."""
    logits = _decode_logits(query, key)
    if (value.ndim != 3 or value.shape[:2] != key.shape[:2] or value.device != query.device
            or not value.is_floating_point() or not value.shape[-1]):
        raise ValueError("value must align with key heads and tokens on the same device")
    return (logits.softmax(-1) @ value.float()).flatten(0, 1).to(query.dtype)
