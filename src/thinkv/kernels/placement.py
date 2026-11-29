"""Same-thought slot allocation for packed appends."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["old_width", "width", "count"])
def _append(Old, Thoughts, Candidates, New, Reuses, old_width, width, count,
            PAGE: tl.constexpr, KIND: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.program_id(0)
    slot = tl.arange(0, BLOCK)
    exists = slot < old_width
    previous = Old + (head * old_width + slot) * 4
    identity = tl.load(previous, exists, 0)
    position = tl.load(previous + 1, exists, -1)
    thought = tl.load(Thoughts + head * (old_width // PAGE) + slot // PAGE, exists, -1)
    vacant = exists & (identity == 0) & (thought == KIND)
    evicted = vacant & (position >= 0)
    empty = vacant & (position < 0)
    evicted_count = tl.sum(evicted.to(tl.int32), 0)
    old_rank = tl.where(evicted, tl.cumsum(evicted.to(tl.int32)) - 1,
                        evicted_count + tl.cumsum(empty.to(tl.int32)) - 1)
    growth_rank = evicted_count + tl.sum(empty.to(tl.int32), 0) + slot - old_width
    rank = tl.where(exists, old_rank, growth_rank)
    insert = (vacant | ~exists) & (slot < width) & (rank >= 0) & (rank < count)
    source = Candidates + (head * count + rank) * 4
    destination = New + (head * width + slot) * 4
    tl.store(destination, tl.where(insert, tl.load(source, insert, 0), identity), slot < width)
    tl.store(destination + 1, tl.where(insert, tl.load(source + 1, insert, -1), position), slot < width)
    for column in tl.static_range(2, 4):
        old = tl.load(previous + column, exists, 0)
        candidate = tl.load(source + column, insert, 0)
        tl.store(destination + column, tl.where(insert, candidate, old), slot < width)
    tl.store(Reuses + head, tl.sum((evicted & insert).to(tl.int32), 0))


def append_lanes(slots: torch.Tensor, page_thoughts: torch.Tensor, candidates: torch.Tensor,
                 page_size: int, thought: int, new_pages: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads, old_width, _ = slots.shape
    width = old_width + new_pages * page_size
    with torch.cuda.device(slots.device):
        placed = slots.new_empty((heads, width, 4))
        reused = slots.new_empty((heads,))
        _append[(heads,)](slots, page_thoughts, candidates, placed, reused, old_width, width, candidates.shape[1],
                          page_size, thought, triton.next_power_of_2(width))
        if new_pages:
            page_thoughts = torch.cat((page_thoughts, slots.new_full((heads, new_pages), thought)), dim=1)
        return placed, page_thoughts, reused.sum()
