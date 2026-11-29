"""Token selection shared by the generation worker and offline evaluation."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Sampling:
    """Temperature, nucleus probability and request-local seed."""

    temperature: float
    top_p: float
    seed: int

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature <= 0 or not 0 < self.top_p <= 1:
            raise ValueError("sampling needs positive finite temperature and 0 < top-p <= 1")


def _choose(logits, sampling: Sampling | None, generator: torch.Generator | None) -> torch.Tensor:
    scores = logits[:, -1]
    if sampling is None:
        return scores.argmax(-1, keepdim=True)
    scores = scores.float() / sampling.temperature
    if sampling.top_p == 1:
        return torch.multinomial(scores.softmax(-1), 1, generator=generator)
    ranked, ids = scores.sort(descending=True, dim=-1)
    weights = ranked.softmax(-1)
    weights = weights.masked_fill(weights.cumsum(-1) - weights >= sampling.top_p, 0)
    return ids.gather(-1, torch.multinomial(weights, 1, generator=generator))


def _eos(model) -> set[int]:
    value = model.generation_config.eos_token_id
    return {value} if isinstance(value, int) else set(value or ())
