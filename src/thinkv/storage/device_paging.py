"""Tensor-backed Continuous Thinking slot placement."""

from dataclasses import dataclass, field, replace

import torch

from thinkv.storage.paging import PageInfo, _Group, _Lane, _Page, _PagedLayer
from thinkv.algorithm.policy import Thought


def _replacements(slots: torch.Tensor, candidates: torch.Tensor,
                  departing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match incoming representatives to departing positions within their segment."""
    # A source position belongs to one segment and is unique within each head.
    order = slots[..., 1].masked_fill(~departing, torch.iinfo(torch.int64).max).sort(dim=1)
    rank = torch.searchsorted(order.values, candidates[..., 1].contiguous()).clamp_max(slots.shape[1] - 1)
    previous = order.indices.gather(1, rank)
    match = (departing.gather(1, previous)
             & (slots[..., 1].gather(1, previous) == candidates[..., 1])
             & (slots[..., 2].gather(1, previous) == candidates[..., 2]))
    return previous, match


def _place(slots: torch.Tensor, page_thoughts: torch.Tensor, departing: torch.Tensor,
           candidates: torch.Tensor, thoughts: torch.Tensor, page_size: int,
           incoming: tuple[int, ...], growth: tuple[int, ...],
           has_departures: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    new_pages = sum(growth)
    if (slots.is_cuda and not has_departures and len(incoming) == 1
            and slots.shape[1] + new_pages * page_size <= 4096):
        try:
            from thinkv.kernels.placement import append_lanes
        except ModuleNotFoundError as error:
            if error.name != "triton":
                raise
        else:
            return append_lanes(slots, page_thoughts, candidates, page_size, incoming[0], new_pages)
    return _place_tensor(slots, page_thoughts, departing, candidates, thoughts,
                         page_size, incoming, growth, has_departures)


def _place_tensor(slots: torch.Tensor, page_thoughts: torch.Tensor, departing: torch.Tensor,
                  candidates: torch.Tensor, thoughts: torch.Tensor, page_size: int,
                  incoming: tuple[int, ...], growth: tuple[int, ...],
                  has_departures: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads, width, _ = slots.shape
    occupied = slots[..., 1] >= 0
    if width and has_departures:
        destination, matched = _replacements(slots, candidates, departing)
        claimed = slots.new_zeros((heads, width + 1)).scatter_add_(
            1, destination.masked_fill(~matched, width), matched.long())
        vacant = ((slots[..., 0] == 0) | departing) & (claimed[:, :width] == 0)
    else:
        destination = torch.zeros_like(candidates[..., 0])
        matched = torch.zeros_like(destination, dtype=torch.bool)
        vacant = (slots[..., 0] == 0) | departing
    slots = torch.cat((slots[..., :1].masked_fill(departing.unsqueeze(-1), 0), slots[..., 1:]), dim=-1)
    slot_numbers = torch.arange(width, device=slots.device)
    slot_thoughts = page_thoughts.repeat_interleave(page_size, dim=1)
    overflow = torch.full_like(destination, -1)
    reused = slots.new_zeros(())
    for thought in incoming:
        needed = ~matched & (thoughts == thought)
        rank = needed.long().cumsum(dim=1) - 1
        free = vacant & (slot_thoughts == thought)
        excess = rank - free.sum(dim=1, keepdim=True)
        overflow = torch.where(needed, excess, overflow)
        if width:
            # A deleted lane precedes unused capacity of the same thought.
            priority = (slot_numbers + width * (~occupied)).masked_fill(~free, 2 * width)
            selected = priority.argsort(dim=1).gather(1, rank.clamp(0, width - 1))
            from_pool = needed & (excess < 0)
            destination = torch.where(from_pool, selected, destination)
            reused = reused + (from_pool & occupied.gather(1, selected)).sum()

    new_pages = sum(growth)
    if new_pages:
        growing = [kind for kind, pages in enumerate(growth) if pages]
        if len(growing) == 1:
            destination = torch.where(overflow >= 0, width + overflow, destination)
            added_thoughts = slots.new_full((heads, new_pages), growing[0])
        else:
            opening = (overflow >= 0) & (overflow.remainder(page_size) == 0)
            page = opening.long().cumsum(dim=1) - 1
            for thought in growing:
                kind = thoughts == thought
                latest = page.masked_fill(~(kind & opening), -1).cummax(dim=1).values
                slot = width + latest * page_size + overflow.remainder(page_size)
                destination = torch.where(kind & (overflow >= 0), slot, destination)
            added_thoughts = slots.new_zeros((heads, new_pages + 1))
            added_thoughts.scatter_reduce_(1, page.masked_fill(~opening, new_pages),
                                          thoughts.expand_as(page), reduce="amax")
            added_thoughts = added_thoughts[:, :new_pages]
        page_thoughts = torch.cat((page_thoughts, added_thoughts), dim=1)
        added_slots = slots.new_zeros((heads, new_pages * page_size, 4))
        added_slots[..., 1] = -1
        slots = torch.cat((slots, added_slots), dim=1)
    slots.scatter_(1, destination.unsqueeze(-1).expand_as(candidates), candidates)
    return slots, page_thoughts, reused


@dataclass(frozen=True)
class _DevicePagedLayer:
    """An immutable placement snapshot, shared unchanged by tail-only steps."""

    page_size: int
    group_size: int
    groups: dict[int, _Group] = field(default_factory=dict)
    tails: tuple = ()
    page_counts: tuple[int, ...] = (0, 0, 0)
    # Each row holds group ID, absolute position, segment start, and group lane.
    slots: torch.Tensor | None = None
    page_thoughts: torch.Tensor | None = None
    reuse_count: torch.Tensor | None = None
    kernel_cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def heads(self) -> int:
        return 0 if self.slots is None else self.slots.shape[0]

    @property
    def placement_bytes(self) -> int:
        tensors = (self.slots, self.page_thoughts, self.reuse_count)
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)

    def reconcile(self, segments: list, heads: int) -> "_DevicePagedLayer":
        groups, tails = {}, []
        for info, buffer in segments:
            for block in buffer.blocks:
                groups[id(block)] = self.groups.get(id(block)) or _Group(info.thought, info.start, block)
            if buffer.tail is not None:
                tails.append(buffer.tail)
        if self.slots is not None and self.groups.keys() == groups.keys():
            return replace(self, tails=tuple(tails))
        if self.slots is None and not groups and not tails:
            return self

        slots, page_thoughts, reuse_count = self.slots, self.page_thoughts, self.reuse_count
        if slots is None:
            source = next(iter(groups.values())).block.positions if groups else tails[0].positions
            slots = source.new_empty((heads, 0, 4))
            page_thoughts = source.new_empty((heads, 0))
            reuse_count = source.new_zeros(())
        departing_ids = self.groups.keys() - groups.keys()
        departing = (torch.isin(slots[..., 0], slots.new_tensor(tuple(departing_ids)))
                     if departing_ids else torch.zeros_like(slots[..., 0], dtype=torch.bool))
        added, kinds, identities, starts, offsets = [], [], [], [], []
        counts = [0] * len(Thought)
        for identity, group in groups.items():
            width = group.block.positions.shape[1]
            counts[group.thought] += width
            if identity not in self.groups:
                added.append(group.block.positions)
                identities.extend([identity] * width)
                starts.extend([group.segment] * width)
                offsets.extend(range(width))
                kinds.extend([int(group.thought)] * width)
        page_counts = tuple(max(previous, (count + self.page_size - 1) // self.page_size)
                            for previous, count in zip(self.page_counts, counts))
        if added:
            positions = torch.cat(added, dim=1)
            group_ids, segment_starts, lanes, thoughts = slots.new_tensor((identities, starts, offsets, kinds)).unbind(0)
            candidates = torch.stack((group_ids.expand_as(positions), positions, segment_starts.expand_as(positions),
                                      lanes.expand_as(positions)), dim=-1)
            growth = tuple(new - old for new, old in zip(page_counts, self.page_counts))
            incoming = tuple(sorted(set(kinds)))
            slots, page_thoughts, reused = _place(slots, page_thoughts, departing, candidates,
                                                  thoughts, self.page_size, incoming, growth, bool(departing_ids))
            reuse_count = reuse_count + reused
        else:
            slots = torch.cat((slots[..., :1].masked_fill(departing.unsqueeze(-1), 0), slots[..., 1:]), dim=-1)
        return _DevicePagedLayer(self.page_size, self.group_size, groups, tuple(tails), page_counts,
                                 slots, page_thoughts, reuse_count)

    @property
    def slots_reused(self) -> int:
        return int(self.reuse_count.item()) if self.reuse_count is not None else 0

    @property
    def table(self) -> tuple[PageInfo, ...]:
        if self.slots is None:
            return ()
        rows = []
        for thought_ids, slots in zip(self.page_thoughts.tolist(), self.slots.tolist()):
            lanes = [None if pos < 0 else _Lane(seg, pos, group or None, offset)
                     for group, pos, seg, offset in slots]
            rows.append(tuple(_Page(Thought(kind), tuple(lanes[start:start + self.page_size]))
                              for kind, start in zip(thought_ids, range(0, len(lanes), self.page_size))))
        return _PagedLayer(self.page_size, tuple(rows)).table

    def slot_order(self, device: torch.device) -> torch.Tensor:
        """Encode the current group index and in-group lane for the GPU directory."""
        if self.slots.device != device:
            raise ValueError("query and page placement must use the same device")
        identities = self.slots[..., 0]
        if not self.groups:
            return self.slots.new_empty((self.heads, 0))
        ids, indices = zip(*sorted((identity, index) for index, identity in enumerate(self.groups, 1)))
        rank = torch.searchsorted(self.slots.new_tensor(ids), identities.contiguous()).clamp_max(len(ids) - 1)
        order = self.slots.new_tensor(indices)[rank] * self.group_size + self.slots[..., 3]
        return order.masked_fill(identities == 0, 0)

    def materialize(self):
        from thinkv.algorithm.cache import LayerKV, _join

        joined = _join([group.block.decode() for group in self.groups.values()] + list(self.tails))
        order = joined.positions.argsort(dim=1)
        return LayerKV(
            joined.keys.gather(1, order.unsqueeze(-1).expand_as(joined.keys)),
            joined.values.gather(1, order.unsqueeze(-1).expand_as(joined.values)),
            joined.positions.gather(1, order),
        )

    def attend(self, query: torch.Tensor, *, scale: float | None = None) -> torch.Tensor:
        retained = self.materialize()
        width = query.shape[-1]
        queries = query.float().reshape(self.heads, -1, width)
        logits = (queries @ retained.keys.float().transpose(-1, -2)) * (width ** -.5 if scale is None else scale)
        return (logits.softmax(dim=-1) @ retained.values.float()).flatten(0, 1).to(query.dtype)
