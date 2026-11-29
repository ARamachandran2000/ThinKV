"""Deterministic, per-KV-head K-means eviction (Section 4.3, Appendix D.4)."""
from dataclasses import dataclass

import torch

REPRESENTATIVE_TIE_RULE = "first-source-member-for-two-point-clusters"


@dataclass(frozen=True)
class Clusters:
    keys: torch.Tensor
    representatives: torch.Tensor


def _distances(points: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    return torch.cdist(points, centers, compute_mode="donot_use_mm_for_euclid_dist")


def _repair_empty(distances: torch.Tensor, representatives: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
    heads, tokens, centers = distances.shape
    if (distances.is_cuda and torch.version.hip is None and heads <= 32 and tokens <= 128 and centers <= 64
            and torch.cuda.get_device_capability(distances.device)[0] >= 8):
        try:
            from thinkv.kernels.eviction import _repair_empty_cuda
        except ModuleNotFoundError as exc:
            if exc.name != "triton":
                raise
        else:
            return _repair_empty_cuda(distances, representatives, occupied)
    return _torch_repair_empty(distances, representatives, occupied)


def _torch_repair_empty(distances: torch.Tensor, representatives: torch.Tensor,
                        occupied: torch.Tensor) -> torch.Tensor:
    heads, tokens, centers = distances.shape
    rows = torch.arange(heads, device=distances.device)
    used = (torch.nn.functional.one_hot(representatives, tokens).bool() & occupied[..., None]).any(dim=1)
    representatives = representatives.clone()
    for index in range(centers):
        fallback = distances[..., index].masked_fill(used, torch.inf).argmin(-1)
        representative = torch.where(occupied[:, index], representatives[:, index], fallback)
        used[rows, representative] = True
        representatives[:, index] = representative
    return representatives


def _seed_distance_row(points: torch.Tensor, heads: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    centers = points[heads, indices]
    return (points - centers[:, None]).square().sum(-1)


def _seed_indices(points: torch.Tensor, keep: int) -> torch.Tensor:
    heads, tokens, width = points.shape
    if (points.is_cuda and torch.version.hip is None and heads <= 32 and 8 <= keep <= 64 and keep < tokens <= 128
            and 16 <= width <= 128 and torch.cuda.get_device_capability(points.device)[0] >= 8):
        try:
            from thinkv.kernels.eviction import seed_indices
        except ModuleNotFoundError as exc:
            if exc.name != "triton":
                raise
        else:
            accelerated = seed_indices(points, keep, refinements=4 if keep > 16 else 0)
            if accelerated is not None:
                return accelerated
    return _torch_seed_indices(points, keep)


def _torch_seed_indices(points: torch.Tensor, keep: int) -> torch.Tensor:
    heads, tokens, _ = points.shape
    rows = torch.arange(heads, device=points.device)
    selected = torch.zeros((heads, tokens), dtype=torch.bool, device=points.device)
    current = torch.zeros(heads, dtype=torch.long, device=points.device)
    nearest = torch.full_like(points[..., 0], torch.inf)
    seeds = [current]
    for _ in range(keep - 1):
        selected[rows, current] = True
        nearest = torch.minimum(nearest, _seed_distance_row(points, rows, current))
        current = nearest.masked_fill(selected, -1).argmax(-1)
        seeds.append(current)
    return torch.stack(seeds, dim=1)


@torch.no_grad()
def cluster_keys(keys: torch.Tensor, keep: int, iterations: int = 12) -> Clusters:
    """Return centroid keys and unique indices of corresponding input values.

    Each KV head is clustered separately with Euclidean distance. A populated
    cluster uses its closest member's value. An empty cluster takes the closest
    unused member and its key, preserving token count even with duplicate keys.
    The two members of a midpoint cluster tie. Use the first in source order.
    """
    if keys.ndim != 3 or not keys.numel() or not keys.is_floating_point():
        raise ValueError("keys must be a nonempty [heads, tokens, dim] floating tensor")
    if type(keep) is not int or not 1 <= keep <= keys.shape[1]:
        raise ValueError("keep must lie between one and the token count")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be positive")
    heads, tokens, width = keys.shape
    if keep == tokens:
        return Clusters(keys, torch.arange(tokens, device=keys.device).expand(heads, -1))
    points = keys.float()
    # Uniform per-head scaling keeps distance and centroid arithmetic finite.
    scale = points.abs().amax(dim=(1, 2), keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    points = points / scale
    rows = torch.arange(heads, device=keys.device)
    indices = _seed_indices(points, keep)
    centers = points[rows[:, None], indices]
    assignments = torch.zeros((heads, tokens), dtype=torch.long, device=keys.device)
    counts_source = points.new_ones((heads, tokens))
    for _ in range(iterations):
        new_assignments = _distances(points, centers).argmin(-1)
        counts = points.new_zeros((heads, keep)).scatter_add_(1, new_assignments, counts_source)
        expanded = new_assignments.unsqueeze(-1).expand(-1, -1, width)
        sums = torch.zeros_like(centers).scatter_add_(1, expanded, points)
        centers = torch.where(counts[..., None] > 0, sums / counts.clamp_min(1)[..., None], centers)
        if torch.equal(assignments, new_assignments):
            break
        assignments = new_assignments

    distances = _distances(points, centers)
    member = torch.arange(keep, device=keys.device) == new_assignments[..., None]
    representatives = distances.masked_fill(~member, torch.inf).argmin(1)
    representatives = torch.where(counts == 2, member.to(torch.int32).argmax(1), representatives)
    occupied = counts > 0
    if not occupied.all():
        representatives = _repair_empty(distances, representatives, occupied)
        centers = torch.where(occupied[..., None], centers, points[rows[:, None], representatives])
    order = representatives.argsort(dim=1)
    ids = representatives.gather(1, order)
    return Clusters((centers.gather(1, order[..., None].expand(-1, -1, width)).clamp(-1, 1) * scale).to(keys.dtype), ids)
