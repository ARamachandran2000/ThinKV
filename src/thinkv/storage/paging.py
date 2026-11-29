"""Continuous Thinking placement and physical-order reference attention."""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from thinkv.algorithm.policy import Thought

if TYPE_CHECKING:
    from thinkv.algorithm.cache import LayerKV, SegmentInfo, _Block, _Buffer


@dataclass(frozen=True)
class PageInfo:
    """One head-local row of the Continuous Thinking block table."""

    head: int
    block: int
    thought: Thought
    filled: int
    segment_masks: tuple[tuple[int, int], ...]
    eviction_mask: int


@dataclass(frozen=True)
class _Lane:
    segment: int
    position: int
    group: int | None
    offset: int


@dataclass(frozen=True)
class _Page:
    thought: Thought
    slots: tuple[_Lane | None, ...]


@dataclass(frozen=True)
class _Group:
    thought: Thought
    segment: int
    block: "_Block"
    positions: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class _PagedLayer:
    """Persistent page metadata and references to the existing packed group payloads."""

    page_size: int
    pages: tuple[tuple[_Page, ...], ...] = ()
    groups: dict[int, _Group] = field(default_factory=dict)
    tails: tuple["LayerKV", ...] = ()
    slots_reused: int = 0
    group_size: int = 16
    kernel_cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def heads(self) -> int:
        return len(self.pages)

    @property
    def placement_bytes(self) -> int:
        return 0

    def slot_order(self, device: torch.device) -> torch.Tensor:
        offsets = {identity: index * self.group_size for index, identity in enumerate(self.groups, 1)}
        rows = []
        for pages in self.pages:
            row = [offsets[lane.group] + lane.offset if lane is not None and lane.group is not None else 0
                   for page in pages for lane in page.slots]
            while row and row[-1] == 0:
                row.pop()
            rows.append(row)
        width = max(map(len, rows))
        return torch.tensor([row + [0] * (width - len(row)) for row in rows], dtype=torch.int64, device=device)

    def reconcile(self, segments: list[tuple["SegmentInfo", "_Buffer"]], heads: int) -> "_PagedLayer":
        # A packed block's placement is immutable. Source positions are unique
        # within each head and segment, even when different heads retain different keys.
        old_groups = self.groups
        groups = {}
        tails = []
        for info, buffer in segments:
            for block in buffer.blocks:
                identity = id(block)
                group = old_groups.get(identity)
                if group is None:
                    positions = tuple(tuple(row) for row in block.positions.tolist())
                    group = _Group(info.thought, info.start, block, positions)
                groups[identity] = group
            if buffer.tail is not None:
                tails.append(buffer.tail)

        if self.pages and old_groups.keys() == groups.keys():
            return replace(self, tails=tuple(tails))

        removed = old_groups.keys() - groups.keys()
        added = [(identity, group) for identity, group in groups.items() if identity not in old_groups]
        next_pages = []
        reused = self.slots_reused
        for head in range(heads):
            wanted = {
                (group.segment, position): (_Lane(group.segment, position, identity, offset), group.thought)
                for identity, group in added
                for offset, position in enumerate(group.positions[head])
            }
            previous = self.pages[head] if self.pages else ()
            page_slots = [list(page.slots) for page in previous]
            page_types = [page.thought for page in previous]
            free: dict[Thought, list[tuple[int, int]]] = {thought: [] for thought in Thought}
            empty: dict[Thought, list[tuple[int, int]]] = {thought: [] for thought in Thought}
            for page_id, page in enumerate(previous):
                for slot_id, slot in enumerate(page.slots):
                    if slot is None:
                        empty[page.thought].append((page_id, slot_id))
                        continue
                    if slot.group is None:
                        free[page.thought].append((page_id, slot_id))
                        continue
                    if slot.group not in removed:
                        continue
                    replacement = wanted.pop((slot.segment, slot.position), None)
                    if replacement is not None:
                        page_slots[page_id][slot_id] = replacement[0]
                    else:
                        page_slots[page_id][slot_id] = replace(slot, group=None)
                        free[page.thought].append((page_id, slot_id))
            # Consume lowest-numbered slots, giving evicted locations priority over unused capacity.
            for vacant in (*free.values(), *empty.values()):
                vacant.reverse()
            for lane, thought in wanted.values():
                if free[thought]:
                    page_id, slot_id = free[thought].pop()
                    reused += 1
                else:
                    if not empty[thought]:
                        page_id = len(page_slots)
                        page_slots.append([None] * self.page_size)
                        page_types.append(thought)
                        empty[thought].extend((page_id, slot_id) for slot_id in reversed(range(self.page_size)))
                    page_id, slot_id = empty[thought].pop()
                page_slots[page_id][slot_id] = lane
            next_pages.append(tuple(_Page(kind, tuple(slots)) for kind, slots in zip(page_types, page_slots)))
        return _PagedLayer(self.page_size, tuple(next_pages), groups, tuple(tails), reused, self.group_size)

    @property
    def table(self) -> tuple[PageInfo, ...]:
        entries = []
        for head, pages in enumerate(self.pages):
            for block, page in enumerate(pages):
                owners: dict[int, int] = {}
                filled, eviction = 0, 0
                for index, lane in enumerate(page.slots):
                    if lane is None:
                        continue
                    mask = 1 << index
                    owners[lane.segment] = owners.get(lane.segment, 0) | mask
                    filled += 1
                    if lane.group is None:
                        eviction |= mask
                entries.append(PageInfo(head, block, page.thought, filled, tuple(sorted(owners.items())), eviction))
        return tuple(entries)

    def _head_tiles(self, head: int, decoded: dict):
        """Yield K/V and source positions for each nonempty page, then the tail."""
        for page in self.pages[head]:
            keys, values, positions = [], [], []
            for lane in page.slots:
                if lane is None or lane.group is None:
                    continue
                if lane.group not in decoded:
                    decoded[lane.group] = self.groups[lane.group].block.decode()
                group = decoded[lane.group]
                keys.append(group.keys[head, lane.offset])
                values.append(group.values[head, lane.offset])
                positions.append(lane.position)
            if keys:
                yield torch.stack(keys), torch.stack(values), positions
        for tail in self.tails:
            yield tail.keys[head], tail.values[head], tail.positions[head]

    def materialize(self) -> "LayerKV":
        """Export retained K/V in chronological order for diagnostics or native probing."""
        from thinkv.algorithm.cache import LayerKV

        decoded = {}
        all_keys, all_values, all_positions = [], [], []
        for head in range(len(self.pages)):
            tiles = list(self._head_tiles(head, decoded))
            keys = torch.cat([tile[0] for tile in tiles])
            values = torch.cat([tile[1] for tile in tiles])
            positions = torch.cat([torch.as_tensor(ids, device=keys.device, dtype=torch.long) for _, _, ids in tiles])
            order = positions.argsort()
            all_keys.append(keys[order])
            all_values.append(values[order])
            all_positions.append(positions[order])
        return LayerKV(torch.stack(all_keys), torch.stack(all_values), torch.stack(all_positions))

    def attend(self, query: torch.Tensor, *, scale: float | None = None) -> torch.Tensor:
        """Reference single-token grouped-query attention in physical page order."""
        heads = len(self.pages)
        if not heads or query.ndim != 2 or not query.numel() or query.shape[0] % heads:
            raise ValueError("query must be [query_heads, key_dim] with groups matching the page table")
        queries = query.float().reshape(heads, -1, query.shape[-1])
        scale = query.shape[-1] ** -0.5 if scale is None else scale
        outputs, decoded = [], {}
        for head, rows in enumerate(queries):
            running_max = -torch.inf
            total = 0.0
            result = 0.0
            for keys, values, _ in self._head_tiles(head, decoded):
                logits = (rows @ keys.float().T) * scale
                maximum = torch.maximum(logits.amax(-1, keepdim=True), torch.as_tensor(running_max, device=query.device))
                decay = (running_max - maximum).exp()
                weights = (logits - maximum).exp()
                result = result * decay + weights @ values.float()
                total = total * decay + weights.sum(-1, keepdim=True)
                running_max = maximum
            outputs.append(result / total)
        return torch.cat(outputs).to(query.dtype)
