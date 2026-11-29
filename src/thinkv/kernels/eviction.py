"""CUDA farthest-first seeding and empty-cluster recovery for TBE."""

import torch
import triton
import triton.language as tl

from thinkv.algorithm.eviction import _seed_distance_row


@triton.jit(do_not_specialize=["num_tokens", "num_centers"])
def _repair_empty(Distances, Representatives, Occupied, Result, num_tokens, num_centers,
                  head_stride, token_stride, center_stride, TOKENS: tl.constexpr, CENTERS: tl.constexpr):
    head = tl.program_id(0)
    tokens = tl.arange(0, TOKENS)
    centers = tl.arange(0, CENTERS)
    base = head * num_centers
    occupied = tl.load(Occupied + base + centers, centers < num_centers, False)
    representatives = tl.load(Representatives + base + centers, centers < num_centers, -1).to(tl.int32)
    reserved = (tokens[:, None] == representatives[None, :]) & occupied[None, :]
    used = (tokens >= num_tokens) | (tl.sum(reserved.to(tl.int32), axis=1) > 0)
    distances = Distances + head * head_stride + tokens * token_stride
    for index in range(num_centers):
        representative = tl.load(Representatives + base + index).to(tl.int32)
        if not tl.load(Occupied + base + index):
            row = tl.load(distances + index * center_stride, ~used, float("inf"))
            is_nan = row != row
            first_nan = tl.min(tl.where(is_nan, tokens, TOKENS), axis=0)
            numeric = tl.where(is_nan, float("inf"), row)
            nearest = tl.argmin(numeric, axis=0, tie_break_left=True)
            representative = tl.where(first_nan < TOKENS, first_nan, nearest)
            used = used | (tokens == representative)
        tl.store(Result + base + index, representative)


def _repair_empty_cuda(distances: torch.Tensor, representatives: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
    """Recover empty clusters from reference distances in centroid order."""
    heads, tokens, centers = distances.shape
    result = torch.empty_like(representatives, memory_format=torch.contiguous_format)
    with torch.cuda.device(distances.device):
        _repair_empty[(heads,)](distances, representatives.contiguous(), occupied.contiguous(), result,
                                 tokens, centers, *distances.stride(), triton.next_power_of_2(tokens),
                                 triton.next_power_of_2(centers), num_warps=4)
    return result


@triton.jit(do_not_specialize=["tokens"])
def _pair_distances(points, distances, stride_head, stride_token, stride_dim, tokens,
                    WIDTH: tl.constexpr, TILE: tl.constexpr, DIM: tl.constexpr):
    source = tl.program_id(0)
    dest = tl.program_id(1) * TILE + tl.arange(0, TILE)
    head = tl.program_id(2)
    channels = tl.arange(0, DIM)
    base = points + head * stride_head
    query = tl.load(base + source * stride_token + channels * stride_dim, channels < WIDTH, other=0)
    candidates = tl.load(base + dest[:, None] * stride_token + channels[None, :] * stride_dim,
                         (dest[:, None] < tokens) & (channels[None, :] < WIDTH), other=0)
    difference = query[None, :] - candidates
    squared = tl.sum(difference * difference, axis=1)
    tl.store(distances + (head * tokens + source) * tokens + dest, squared, dest < tokens)


@triton.jit(do_not_specialize=["keep", "count"])
def _select_seeds(distances, indices, uncertain, keep, count, BLOCK: tl.constexpr,
                  MARGIN: tl.constexpr, ABSOLUTE_MARGIN: tl.constexpr):
    head = tl.program_id(0)
    tokens = tl.arange(0, BLOCK)
    used = tokens >= count
    nearest = tl.full((BLOCK,), float("inf"), tl.float32)
    current = tl.full((), 0, tl.int32)
    retry = tl.full((), False, tl.int1)
    for index in range(keep - 1):
        tl.store(indices + head * keep + index, current)
        row = tl.load(distances + (head * count + current) * count + tokens,
                      tokens < count, other=0)
        invalid = (row != row) | (tl.abs(row) == float("inf"))
        retry = retry | (tl.sum(invalid.to(tl.int32), axis=0) > 0)
        row = tl.where(invalid, 0., row)
        nearest = tl.minimum(nearest, row)
        used = used | (tokens == current)
        eligible = tl.where(used, -1., nearest)
        current = tl.argmax(eligible, axis=0, tie_break_left=True)
        top = tl.max(eligible, axis=0)
        second = tl.max(tl.where(tokens == current, -1., eligible), axis=0)
        retry = retry | (top - second <= top * MARGIN + ABSOLUTE_MARGIN)
    tl.store(indices + head * keep + keep - 1, current)
    tl.store(uncertain + head, retry.to(tl.int32))


@triton.jit(do_not_specialize=["keep", "count"])
def _refine_seeds(distances, exact_rows, indices, requested, status, keep, count, BLOCK: tl.constexpr,
                  MARGIN: tl.constexpr, ABSOLUTE_MARGIN: tl.constexpr):
    head = tl.program_id(0)
    tokens = tl.arange(0, BLOCK)
    used = tokens >= count
    nearest = tl.full((BLOCK,), float("inf"), tl.float32)
    lower = tl.full((BLOCK,), float("inf"), tl.float32)
    upper = tl.full((BLOCK,), float("inf"), tl.float32)
    source = tl.full((BLOCK,), -1, tl.int32)
    current = tl.full((), 0, tl.int32)
    request = tl.full((), -1, tl.int32)
    for index in range(keep - 1):
        tl.store(indices + head * keep + index, current)
        origin = head * count + current
        row = tl.load(distances + origin * count + tokens, tokens < count, other=0)
        invalid = (row != row) | (tl.abs(row) == float("inf"))
        valid = tl.sum(invalid.to(tl.int32), axis=0) == 0
        row = tl.where(invalid, 0., row)
        exact = tl.load(exact_rows + origin)
        uncertainty = tl.where(exact, 0., row * MARGIN + ABSOLUTE_MARGIN)
        row_lower = row - uncertainty
        owns_lower = (row_lower < lower) | ((row_lower == lower) & exact)
        source = tl.where(owns_lower, tl.where(exact, -1, current), source)
        lower = tl.minimum(lower, row_lower)
        upper = tl.minimum(upper, row + uncertainty)
        nearest = tl.minimum(nearest, row)
        used = used | (tokens == current)
        eligible = tl.where(used, -1., nearest)
        current = tl.argmax(eligible, axis=0, tie_break_left=True)
        best_lower = tl.sum(tl.where(tokens == current, lower, 0.), axis=0)
        competing = tl.where(used | (tokens == current), -1., upper)
        other = tl.argmax(competing, axis=0, tie_break_left=True)
        other_upper = tl.max(competing, axis=0)
        ordered = (best_lower > other_upper) | ((best_lower == other_upper) & (current < other))
        source_best = tl.sum(tl.where(tokens == current, source, 0), axis=0)
        source_other = tl.sum(tl.where(tokens == other, source, 0), axis=0)
        missing = tl.where(source_best >= 0, source_best, source_other)
        can_refine = (missing >= 0) & (tl.max(eligible, axis=0) > ABSOLUTE_MARGIN)
        proposal = tl.where(can_refine, missing, -2)
        request = tl.where(request == -1, tl.where(valid, tl.where(ordered, -1, proposal), -2), request)
    tl.store(indices + head * keep + keep - 1, current)
    tl.store(requested + head, request)
    tl.atomic_max(status, tl.where(request == -2, 2, (request >= 0).to(tl.int32)), sem="relaxed")


def seed_indices(points: torch.Tensor, keep: int, *, refinements: int = 0) -> torch.Tensor | None:
    """Seed normalized FP32 points, returning None when rankings need the Torch reduction."""
    if points.ndim != 3 or not points.is_cuda or points.dtype != torch.float32 or not points.numel():
        raise ValueError("seeding expects normalized nonempty CUDA FP32 keys shaped [heads, tokens, width]")
    heads, tokens, width = points.shape
    if not 1 <= keep < tokens or refinements < 0:
        raise ValueError("seeding needs fewer seeds than tokens and a nonnegative refinement limit")
    distances = points.new_empty((heads, tokens, tokens))
    indices = torch.empty((heads, keep), dtype=torch.long, device=points.device)
    tile = 16
    # Positive squared terms can add with a different rounding order. The
    # margin covers both candidates after comparing two FP32 reduction orders.
    # The absolute term also covers underflow at subnormal distances.
    info = torch.finfo(torch.float32)
    with torch.cuda.device(points.device):
        _pair_distances[(tokens, triton.cdiv(tokens, tile), heads)](
            points, distances, *points.stride(), tokens, width, tile, triton.next_power_of_2(width),
            num_warps=4, enable_fp_fusion=False,
        )
        if refinements:
            return _seed_with_refinement(points, distances, indices, keep, refinements)
        uncertain = torch.empty((heads,), dtype=torch.int32, device=points.device)
        _select_seeds[(heads,)](distances, indices, uncertain, keep, tokens, triton.next_power_of_2(tokens),
                               2 * (width + 4) * info.eps, 4 * width * info.tiny, num_warps=4,
                               enable_fp_fusion=False)
        return None if uncertain.any() else indices


def _seed_with_refinement(points: torch.Tensor, distances: torch.Tensor, indices: torch.Tensor,
                          keep: int, refinements: int) -> torch.Tensor | None:
    heads, tokens, width = points.shape
    head_ids = torch.arange(heads, device=points.device)
    exact = torch.zeros((heads, tokens), dtype=torch.bool, device=points.device)
    requested = torch.empty_like(head_ids)
    status = torch.zeros((), dtype=torch.int32, device=points.device)
    info = torch.finfo(torch.float32)
    while True:
        status.zero_()
        _refine_seeds[(heads,)](distances, exact, indices, requested, status, keep, tokens,
                               triton.next_power_of_2(tokens), (width + 4) * info.eps, 2 * width * info.tiny,
                               num_warps=4, enable_fp_fusion=False)
        outcome = status.item()
        if outcome == 0:
            return indices
        if outcome == 2 or refinements == 0:
            return None
        refinements -= 1
        # Re-evaluate one requested row per head with the original Torch
        # reduction input shape. Heads with a certified scan keep their rows.
        source = requested.clamp_min(0)
        active = requested >= 0
        row = _seed_distance_row(points, head_ids, source)
        distances[head_ids, source] = torch.where(active[:, None], row, distances[head_ids, source])
        exact[head_ids, source] |= active
