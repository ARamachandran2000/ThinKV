"""In-process continuous batching for a single Transformers model."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import count
from time import perf_counter
from typing import Literal

import torch

from thinkv.storage.arena import ArenaCapacityError, PackedArena
from thinkv.algorithm.cache import CacheUsage
from thinkv.algorithm.policy import ThinKVConfig, Thought
from .sampling import Sampling, _choose, _eos
from .transformers import TransformersThinKV, decode_batch


@dataclass(frozen=True)
class RequestMetrics:
    """Terminal usage and latency measured from the start of prefill."""

    ttft_ms: float
    tpot_ms: float | None
    cache: CacheUsage
    thought_tokens: dict[Thought, int]
    sparsity_history_bytes: int


@dataclass(frozen=True)
class TokenEvent:
    """One generated token, a terminal status, or both."""

    request_id: int
    token_id: int | None
    finish_reason: Literal["eos", "length", "cancelled", "capacity"] | None = None
    metrics: RequestMetrics | None = None


@dataclass
class _Request:
    prompt: torch.Tensor
    max_tokens: int
    eos: frozenset[int]
    sampling: Sampling | None
    generator: torch.Generator | None


@dataclass
class _BatchResult:
    logits: torch.Tensor | None = None


@dataclass
class _Active:
    session: TransformersThinKV
    max_tokens: int
    eos: frozenset[int]
    sampling: Sampling | None
    generator: torch.Generator | None
    pending: tuple[_BatchResult, int] | None
    last_token: int | None = None
    count: int = 0
    started_at: float | None = None
    first_token_at: float | None = None


class ThinKVWorker:
    """Stream generated tokens from independent requests on a shared model.

    Serialize calls on the arena's owning stream and dedicate the arena to
    this worker. Prompts can be CPU tensors or tensors on the model device
    whose writes are visible on that stream.
    """

    def __init__(self, model: torch.nn.Module, config: ThinKVConfig, *, max_batch_size: int = 8,
                 page_size: int = 8, paged_attention: str = "torch", sparsity_window: int | None = None,
                 arena: PackedArena | None = None, device_placement: bool = False, capture_metrics: bool = False,
                 packed_refresh: bool = False):
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if type(page_size) is not int or page_size < 1:
            raise ValueError("page_size must be a positive integer")
        self.model = model
        self.config = config
        self.device = model.device
        self._owns_arena = arena is None
        self.arena = arena if arena is not None else PackedArena(self.device)
        self.arena._check_access(self.device)
        self._max_batch_size = max_batch_size
        self._capture_metrics = capture_metrics
        self._options = dict(page_size=page_size, paged_attention=paged_attention, sparsity_window=sparsity_window,
                             packed_arena=self.arena, device_placement=device_placement, packed_refresh=packed_refresh)
        # Validate the model and configuration before accepting any requests.
        self._session().close()
        self._vocab_size = model.get_input_embeddings().num_embeddings
        self._ids = count()
        self._queued: dict[int, _Request] = {}
        self._active: dict[int, _Active] = {}
        self._outbox: list[TokenEvent] = []
        self._closed = False

    def _session(self) -> TransformersThinKV:
        return TransformersThinKV(self.model, self.config, **self._options)

    @property
    def has_work(self) -> bool:
        """Whether any request or undelivered event remains."""
        return bool(self._queued or self._active or self._outbox)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the ThinKV worker is closed")
        self.arena._check_access(self.device)

    def submit(self, input_ids: torch.Tensor, *, max_new_tokens: int, sampling: Sampling | None = None,
               eos_token_ids: Iterable[int] | None = None) -> int:
        """Copy an unpadded prompt into the FIFO and return its request ID.

        Omit `sampling` for greedy decoding. Omit `eos_token_ids` for the
        model defaults, or pass an empty iterable to generate to the limit.
        """
        self._check_open()
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]
                or input_ids.dtype != torch.long or input_ids.device not in (torch.device("cpu"), self.device)):
            raise ValueError("input_ids must be unpadded int64 [1, tokens] on CPU or the model device")
        prompt = input_ids.to(device="cpu", copy=True)
        if ((prompt < 0) | (prompt >= self._vocab_size)).any():
            raise ValueError("prompt contains a token ID outside the embedding vocabulary")
        eos = frozenset(_eos(self.model) if eos_token_ids is None else eos_token_ids)
        if any(type(token) is not int or not 0 <= token < self._vocab_size for token in eos):
            raise ValueError("EOS token IDs must be integers in the embedding vocabulary")
        generator = None if sampling is None else torch.Generator(device=self.device).manual_seed(sampling.seed)
        request_id = next(self._ids)
        self._queued[request_id] = _Request(prompt, max_new_tokens, eos, sampling, generator)
        return request_id

    def cancel(self, request_id: int) -> bool:
        """Release a queued or active request and enqueue a cancellation event."""
        self._check_open()
        if request_id not in self._queued and request_id not in self._active:
            return False
        self._outbox.append(TokenEvent(request_id, None, "cancelled"))
        self._queued.pop(request_id, None)
        self._release(request_id)
        return True

    def _release(self, request_id: int) -> None:
        state = self._active.pop(request_id, None)
        if state is not None:
            state.session.close()

    def _decode(self, cohort: list[_Active]) -> None:
        if not cohort:
            return
        batch = _BatchResult()
        pending = [(batch, row) for row in range(len(cohort))]
        sessions = [state.session for state in cohort]
        tokens = torch.tensor([[state.last_token] for state in cohort], device=self.device, dtype=torch.long)
        try:
            batch.logits = decode_batch(sessions, tokens)
        except ArenaCapacityError:
            pass
        else:
            for state, result in zip(cohort, pending):
                state.pending = result
            return
        if len(cohort) > 1:
            midpoint = len(cohort) // 2
            self._decode(cohort[:midpoint])
            self._decode(cohort[midpoint:])

    def _emit(self, request_id: int, state: _Active) -> None:
        assert state.pending is not None
        batch, row = state.pending
        assert batch.logits is not None
        rng = None if state.generator is None else state.generator.get_state()
        try:
            token = int(_choose(batch.logits[row:row + 1], state.sampling, state.generator).item())
            count = state.count + 1
            reason = "eos" if token in state.eos else "length" if count == state.max_tokens else None
            metrics = None
            first_token_at = state.first_token_at
            if state.started_at is not None:
                now = perf_counter()
                if first_token_at is None:
                    first_token_at = now
                if reason is not None:
                    metrics = RequestMetrics(
                        (first_token_at - state.started_at) * 1_000,
                        (now - first_token_at) * 1_000 / (count - 1) if count > 1 else None,
                        state.session.cache.usage(), state.session.cache.thought_tokens,
                        state.session.sparsity_history_bytes,
                    )
            self._outbox.append(TokenEvent(request_id, token, reason, metrics))
        except Exception:
            if rng is not None:
                state.generator.set_state(rng)
            raise
        state.pending = None
        state.last_token = token
        state.count = count
        state.first_token_at = first_token_at
        if reason is not None:
            self._release(request_id)

    def _prefill(self, request: _Request) -> _Active | None:
        session = self._session()
        active = None
        try:
            started_at = perf_counter() if self._capture_metrics else None
            logits = session.prefill(request.prompt.to(self.device))
            active = _Active(session, request.max_tokens, request.eos, request.sampling, request.generator,
                             (_BatchResult(logits), 0), started_at=started_at)
        except ArenaCapacityError:
            pass
        finally:
            if active is None:
                session.close()
        return active

    def _admit(self) -> None:
        for _ in range(self._max_batch_size - len(self._active)):
            if not self._queued:
                break
            request_id = next(iter(self._queued))
            active = self._prefill(self._queued[request_id])
            if active is None:
                if self._active:
                    break
                self._outbox.append(TokenEvent(request_id, None, "capacity"))
                del self._queued[request_id]
                continue
            self._active[request_id] = active
            del self._queued[request_id]
            self._emit(request_id, active)

    def step(self) -> list[TokenEvent]:
        """Advance the current cohort once, then admit queued prompts.

        Each request can emit at most one token per call. A full arena causes
        smaller cohort retries. If every active request is blocked, the newest
        ends with a capacity event. A queued prompt that cannot fit alone also
        ends with a capacity event. Recovery delivers any queued events and
        samples already committed logits before issuing more decode work.
        """
        self._check_open()
        if not self._outbox:
            ready = [(request_id, state) for request_id, state in self._active.items() if state.pending is not None]
            if ready:
                for request_id, state in ready:
                    self._emit(request_id, state)
            else:
                self._advance()
        return self.drain_events()

    def drain_events(self) -> list[TokenEvent]:
        """Take already emitted events without advancing requests or performing CUDA work."""
        events, self._outbox = self._outbox, []
        return events

    def _advance(self) -> None:
        self._decode(list(self._active.values()))
        ready = [(request_id, state) for request_id, state in self._active.items() if state.pending is not None]
        blocked = len(ready) < len(self._active)
        if blocked and not ready:
            newest = next(reversed(self._active))
            self._outbox.append(TokenEvent(newest, None, "capacity"))
            self._release(newest)
        for request_id, state in ready:
            self._emit(request_id, state)
        if not blocked:
            self._admit()

    def close(self) -> None:
        """Discard requests and trim the worker-created arena if present."""
        if not self._closed:
            self.arena._check_access(self.device)
            for request_id in tuple(self._active):
                self._release(request_id)
            self._queued.clear()
            self._outbox.clear()
            if self._owns_arena:
                self.arena.trim()
            self._closed = True
