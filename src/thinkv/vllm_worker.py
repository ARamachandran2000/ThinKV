"""Single-GPU ThinKV worker for the vLLM v1 scheduler (vLLM 0.34)."""

from dataclasses import asdict, dataclass, field
import math
from time import monotonic
from typing import TYPE_CHECKING

import torch
from vllm.outputs import RequestError
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from thinkv.storage.arena import ArenaCapacityError, PackedArena
from thinkv.runtime.cuda_graphs import DecodeGraphs
from thinkv.algorithm.policy import ThinKVConfig
from .sampling import Sampling, _choose
from .transformers import TransformersThinKV, decode_batch

if TYPE_CHECKING:
    from thinkv.runtime.gpu_controller import _RequestSlot
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


@dataclass(frozen=True)
class _Options:
    compression: dict
    page_size: int = 8
    paged_attention: str = "triton"
    sparsity_window: int | None = None
    device_placement: bool = False
    packed_refresh: bool = False
    arena_max_bytes: int | None = None
    arena_chunk_groups: int = 8
    graph_max_batch_size: int = 8
    gpu_controller: bool = False
    fused_kv_decode: bool | None = None


@dataclass
class _Request:
    session: TransformersThinKV
    sampling: Sampling | None
    generator: torch.Generator | None
    top_k: int
    last_token: int | None = None
    controller_slot: "_RequestSlot | None" = None


@dataclass
class _RunnerOutput(ModelRunnerOutput):
    request_errors: dict[str, RequestError] = field(default_factory=dict)
    deferred_prefills: list[str] = field(default_factory=list)
    prefill_blockers: set[str] = field(default_factory=set)


class _InvalidRequest(ValueError):
    pass


def _validate_sampling(params: "SamplingParams") -> None:
    if not math.isfinite(params.temperature) or params.temperature < 0 or not 0 < params.top_p <= 1:
        raise _InvalidRequest("sampling requires finite nonnegative temperature and 0 < top-p <= 1")
    if params.seed is not None and not -(2**63) <= params.seed <= 2**64 - 1:
        raise _InvalidRequest("sampling seed is outside the Torch generator range")
    unsupported = {
        "presence_penalty": params.presence_penalty != 0,
        "frequency_penalty": params.frequency_penalty != 0,
        "repetition_penalty": params.repetition_penalty != 1,
        "min_p": params.min_p != 0,
        "min_tokens": params.min_tokens != 0,
        "logprobs": params.logprobs is not None or params.logprob_token_ids is not None,
        "prompt_logprobs": params.prompt_logprobs is not None or params.prompt_logprob_token_ids is not None,
        "structured_outputs": params.structured_outputs is not None,
        "logit_bias": bool(params.logit_bias),
        "allowed_token_ids": params.allowed_token_ids is not None,
        "bad_words": bool(params.bad_words),
        "thinking_token_budget": params.thinking_token_budget is not None,
        "trace_decode_token_ids": params.trace_decode_token_ids is not None,
        "watermarking": params.watermarking is True,
        "extra_args": bool(params.extra_args),
    }
    rejected = [name for name, enabled in unsupported.items() if enabled]
    if rejected:
        raise _InvalidRequest(f"ThinKV vLLM worker does not support sampling parameters: {', '.join(rejected)}")


class ThinKVScheduler(Scheduler):
    """Queue ThinKV prefills through arena pressure and deliver request errors."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._arena_wait: tuple[set[str], set[str]] | None = None

    def schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
        if self._arena_wait is None:
            return super().schedule(throttle_prefills)
        deferred, residents = self._arena_wait
        if not deferred.intersection(self.requests) or not residents.issubset(r.request_id for r in self.running):
            self._arena_wait = None
            return super().schedule(throttle_prefills)

        # Let the resident batch decode while a queued prompt is waiting for
        # cells. An admission slot reopens when a resident finishes or aborts.
        admission_limit = self.max_num_active_reqs
        self.max_num_active_reqs = 0
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_active_reqs = admission_limit

    def update_from_output(self, scheduler_output: "SchedulerOutput",
                           model_runner_output: ModelRunnerOutput) -> dict[int, EngineCoreOutputs]:
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if not isinstance(model_runner_output, _RunnerOutput):
            return outputs
        errors = model_runner_output.request_errors
        if errors:
            for request in self.finish_requests(errors, RequestStatus.FINISHED_ERROR):
                error = errors[request.request_id]
                outputs.setdefault(request.client_index, EngineCoreOutputs()).outputs.append(
                    EngineCoreOutput(request_id=request.request_id, new_token_ids=[],
                                     finish_reason=request.get_finished_reason(), stop_reason=error.message,
                                     error=error, events=request.take_events(), trace_headers=request.trace_headers)
                )
        if model_runner_output.deferred_prefills:
            deferred = set()
            timestamp = monotonic()
            new_ids = {request.req_id for request in scheduler_output.scheduled_new_reqs}
            # Preemption prepends to the FIFO. Walk the unsuccessful prefills
            # backwards to preserve their original scheduling order.
            for request_id in reversed(model_runner_output.deferred_prefills):
                request = self.requests.get(request_id)
                if request is not None and request.status == RequestStatus.RUNNING:
                    if request_id not in new_ids or request.num_output_tokens or request.num_in_flight_tokens:
                        raise RuntimeError("only a fresh ThinKV prefill can be deferred for arena capacity")
                    self.running.remove(request)
                    self._preempt_request(request, timestamp)
                    # The failed prefill never published any worker state.
                    self.reset_preempted_req_ids.discard(request_id)
                    deferred.add(request_id)
            if deferred:
                self._arena_wait = deferred, model_runner_output.prefill_blockers
        return outputs


class ThinKVVllmWorker(WorkerBase):
    """Execute vLLM scheduler batches using ThinKV's own packed cache and model adapter."""

    def init_device(self) -> None:
        config = self.vllm_config
        if not issubclass(self.scheduler_config.get_scheduler_cls(), ThinKVScheduler):
            raise ValueError("set scheduler_cls='thinkv.vllm_worker.ThinKVScheduler'")
        if (self.device_config.device.type != "cuda" or self.parallel_config.world_size != 1
                or self.parallel_config.data_parallel_size != 1 or not self.is_driver_worker):
            raise ValueError("ThinKV vLLM worker requires one CUDA device and one driver worker")
        if (self.scheduler_config.async_scheduling or self.scheduler_config.enable_chunked_prefill
                or self.cache_config.enable_prefix_caching):
            raise ValueError("use synchronous execution with chunked prefill and prefix caching disabled")
        max_scheduled = self.scheduler_config.max_num_scheduled_tokens or self.scheduler_config.max_num_batched_tokens
        if self.scheduler_config.long_prefill_token_threshold or max_scheduled < self.model_config.max_model_len:
            raise ValueError("the ThinKV vLLM worker needs a scheduling budget covering one full context")
        if (self.model_config.runner_type != "generate" or self.model_config.quantization is not None
                or self.model_config.enable_sleep_mode or self.model_config.logits_processors
                or self.model_config.return_sampling_mask
                or self.lora_config is not None or self.speculative_config is not None
                or self.kv_transfer_config is not None or config.ec_transfer_config is not None
                or config.watermark_config is not None or config.aux_output_config.enable_return_routed_experts):
            raise ValueError("ThinKV vLLM worker requires an unquantized, text-only generation configuration")
        if (self.cache_config.cache_dtype != "auto" or self.cache_config.kv_cache_memory_bytes is not None
                or self.cache_config.kv_offloading_size is not None or self.cache_config.num_gpu_blocks_override is not None
                or self.cache_config.gpu_memory_utilization is not None):
            raise ValueError("configure packed cache dtype and capacity through the ThinKV worker options")
        if config.offload_config.uva.cpu_offload_gb or config.offload_config.prefetch.offload_group_size:
            raise ValueError("ThinKV vLLM worker requires all model weights on its GPU")
        self.device = torch.device("cuda", self.local_rank)
        torch.cuda.set_device(self.device)
        options = config.additional_config.get("thinkv")
        if not isinstance(options, dict):
            raise ValueError("supply a ThinKV configuration via additional_config['thinkv']")
        self._options = _Options(**options)
        if self._options.fused_kv_decode and not self._options.gpu_controller:
            raise ValueError("fused KV decode requires the GPU controller")
        self._graphs = None
        self._controller = None
        self._config = ThinKVConfig.from_dict(self._options.compression)
        self._arena = PackedArena(self.device, chunk_groups=self._options.arena_chunk_groups,
                                  max_bytes=self._options.arena_max_bytes)
        self._requests: dict[str, _Request] = {}
        self._seeds = torch.Generator(device="cpu").manual_seed(self.model_config.seed)

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from transformers import AutoModelForCausalLM

        if load_dummy_weights or self.load_config.load_format not in ("auto", "safetensors", "pt"):
            raise ValueError("ThinKV vLLM worker needs an ordinary Transformers checkpoint")
        use_safetensors = {"auto": None, "safetensors": True, "pt": False}[self.load_config.load_format]
        config = self.model_config
        model = AutoModelForCausalLM.from_pretrained(
            config.model, config=config.hf_config, dtype=config.dtype, token=config.hf_token, revision=config.revision,
            cache_dir=self.load_config.download_dir, use_safetensors=use_safetensors,
            attn_implementation="sdpa",
        )
        self._model = model.eval().to(self.device)
        self._new_session().close()
        self._vocab_size = model.get_input_embeddings().num_embeddings
        if not config.enforce_eager:
            self._graphs = DecodeGraphs(self._model, self.device, self._options.graph_max_batch_size)
        if self._options.gpu_controller:
            from thinkv.runtime.gpu_controller import GPUDecodeController

            if self._options.paged_attention != "triton" or not self._config.recent_window:
                raise ValueError("the GPU controller needs Triton attention and a protected recent window")
            self._controller = GPUDecodeController(self._model, self.device, self._config,
                                                   self.scheduler_config.max_num_seqs, self._graphs,
                                                   fused_kv_decode=self._options.fused_kv_decode)

    def get_model(self) -> torch.nn.Module:
        return self._model

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def get_kv_cache_spec(self) -> dict[str, "KVCacheSpec"]:
        # ThinKV owns the actual mixed-format pages and their lifetimes.
        return {}

    def get_supported_kv_cache_layouts(self) -> list[str]:
        return ["LBNHC"]

    def initialize_from_config(self, kv_cache_config: "KVCacheConfig") -> None:
        if kv_cache_config.kv_cache_groups:
            raise ValueError("ThinKV vLLM worker owns its KV cache")

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(0.0, 0.0)

    def reset_encoder_cache(self) -> None:
        """The text worker has no encoder cache."""

    def _new_session(self) -> TransformersThinKV:
        options = self._options
        return TransformersThinKV(self._model, self._config, page_size=options.page_size,
                                  paged_attention=options.paged_attention, sparsity_window=options.sparsity_window,
                                  packed_arena=self._arena, device_placement=options.device_placement,
                                  packed_refresh=options.packed_refresh)

    def _release(self, request_id: str) -> None:
        state = self._requests.pop(request_id, None)
        if state is not None:
            self._close(state)

    def _close(self, state: _Request) -> None:
        if state.controller_slot is not None:
            self._controller.release(state.controller_slot)
        state.session.close()

    def _prefill(self, request: "NewRequestData", token_count: int) -> tuple[_Request, torch.Tensor]:
        prompt_ids = request.prompt_token_ids
        if (not prompt_ids or request.prompt_embeds is not None or request.mm_features or request.lora_request
                or request.pooling_params is not None or request.sampling_params is None
                or (request.prompt_is_token_ids is not None and not all(request.prompt_is_token_ids))):
            raise _InvalidRequest("ThinKV vLLM prefill needs an unpadded token prompt with sampling parameters")
        if request.num_computed_tokens or token_count != len(prompt_ids) or request.prefill_token_ids != prompt_ids:
            raise _InvalidRequest("ThinKV vLLM worker requires a complete prefill with no cached prefix")
        if min(prompt_ids) < 0 or max(prompt_ids) >= self._vocab_size:
            raise _InvalidRequest("prompt has a token ID outside the loaded model's embedding vocabulary")
        params = request.sampling_params
        _validate_sampling(params)
        session = self._new_session()
        try:
            logits = session.prefill(torch.tensor([prompt_ids], device=self.device, dtype=torch.long))
            sampling = generator = None
            if params.temperature != 0:
                seed = params.seed
                if seed is None:
                    seed = torch.empty((), dtype=torch.int64).random_(generator=self._seeds).item()
                sampling = Sampling(params.temperature, params.top_p, seed)
                generator = torch.Generator(device=self.device).manual_seed(seed)
            slot = self._controller.attach(session) if self._controller is not None else None
        except Exception:
            session.close()
            raise
        return _Request(session, sampling, generator, params.top_k, controller_slot=slot), logits

    @staticmethod
    def _sample(state: _Request, logits: torch.Tensor) -> int:
        if state.sampling is not None and 0 < state.top_k < logits.shape[-1]:
            logits, indices = logits.topk(state.top_k, dim=-1)
            selection = _choose(logits, state.sampling, state.generator)
            return int(indices[:, -1].gather(-1, selection).item())
        return int(_choose(logits, state.sampling, state.generator).item())

    def _decode(self, cohort: list[tuple[str, _Request]], logits: dict[str, torch.Tensor],
                errors: dict[str, RequestError]) -> None:
        if not cohort:
            return
        tokens = torch.tensor([[state.last_token] for _, state in cohort], device=self.device, dtype=torch.long)
        try:
            decoded = (self._controller.decode([state.controller_slot for _, state in cohort], tokens)
                       if self._controller is not None else None)
            if decoded is None:
                decoded = decode_batch([state.session for _, state in cohort], tokens, graphs=self._graphs,
                                       defer_qkv_validation=self._controller is not None)
        except ArenaCapacityError as exc:
            capacity = str(exc)
        else:
            logits.update((request_id, row) for (request_id, _), row in zip(cohort, decoded.split(1), strict=True))
            return
        if len(cohort) == 1:
            request_id, _ = cohort[0]
            errors[request_id] = RequestError(code="thinkv_capacity", message=capacity, retryable=True)
            self._release(request_id)
            return
        midpoint = len(cohort) // 2
        self._decode(cohort[:midpoint], logits, errors)
        self._decode(cohort[midpoint:], logits, errors)

    @torch.inference_mode()
    def execute_model(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        if (scheduler_output.scheduled_spec_decode_tokens or scheduler_output.scheduled_encoder_inputs
                or scheduler_output.preempted_req_ids):
            raise ValueError("ThinKV vLLM worker does not accept speculative, encoder or preempted steps")
        for request_id in scheduler_output.finished_req_ids:
            self._release(request_id)
        counts = scheduler_output.num_scheduled_tokens
        cached = scheduler_output.scheduled_cached_reqs
        active = []
        states = {}
        logits = {}
        errors = {}
        deferred_prefills = []
        prefill_blockers = set()
        staged = []
        for request_id, position in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
            state = self._requests[request_id]
            local_position = (state.controller_slot.position if state.controller_slot is not None
                              else state.session.cache.next_position)
            if counts[request_id] != 1 or state.last_token is None or local_position != position:
                raise RuntimeError(f"ThinKV vLLM decode out of sequence for request {request_id!r}")
            active.append((request_id, state))
            states[request_id] = state
        new_requests = scheduler_output.scheduled_new_reqs
        new_ids = {request.req_id for request in new_requests}
        if len(new_ids) != len(new_requests) or new_ids.intersection(self._requests):
            raise RuntimeError("ThinKV vLLM scheduler supplied duplicate or already live prefill IDs")
        if counts.keys() != new_ids.union(states):
            raise RuntimeError("ThinKV vLLM scheduler output is missing request data")
        try:
            self._decode(active, logits, errors)
            for request in new_requests:
                request_id = request.req_id
                try:
                    state, logits[request_id] = self._prefill(request, counts[request_id])
                except _InvalidRequest as exc:
                    errors[request_id] = RequestError(code="validation_error", message=str(exc))
                except ArenaCapacityError as exc:
                    if self._requests or staged:
                        deferred_prefills.append(request_id)
                        prefill_blockers.update(self._requests)
                        prefill_blockers.update(key for key, _ in staged)
                    else:
                        errors[request_id] = RequestError(code="thinkv_capacity", message=str(exc), retryable=True)
                else:
                    staged.append((request_id, state))
                    states[request_id] = state
            sampled = {request_id: self._sample(states[request_id], row) for request_id, row in logits.items()}
        except Exception:
            for _, state in staged:
                self._close(state)
            raise
        for request_id, token in sampled.items():
            states[request_id].last_token = token
        self._requests.update(staged)
        return _RunnerOutput(req_ids=list(counts),
                             sampled_token_ids=[[sampled[key]] if key in sampled else [] for key in counts],
                             request_errors=errors, deferred_prefills=deferred_prefills,
                             prefill_blockers=prefill_blockers)

    def thinkv_usage(self) -> dict:
        """Report physical arena usage and absolute positions for worker inspection."""
        return {"arena": asdict(self._arena.usage()), "requests": {
            key: {"position": (state.controller_slot.position if state.controller_slot is not None
                               else state.session.cache.next_position),
                  "retained": (state.controller_slot.retained if state.controller_slot is not None
                               else len(state.session.cache))}
            for key, state in self._requests.items()}}

    def thinkv_controller_usage(self) -> dict:
        controller = self._controller
        if controller is None:
            return {"steps": 0, "tokens": 0, "reserved_bytes": 0, "fused_steps": 0}
        buffers = (controller.keys, controller.values, controller.directories, controller.state)
        return {"steps": controller.steps, "tokens": controller.tokens, "fused_steps": controller.fused_steps,
                "reserved_bytes": sum(buffer.nbytes for buffer in buffers)}

    def thinkv_cache_diagnostics(self) -> dict:
        """Snapshot classifier decisions and retention without syncing cache tensors."""
        requests = {}
        for key, state in self._requests.items():
            cache = state.session.cache
            slot = state.controller_slot
            shadow = slot.shadow if slot is not None else None
            segments = tuple(segment.info for segment in shadow) if shadow is not None else cache.segments
            counts = cache.thought_tokens
            if shadow is not None:
                counts[segments[-1].thought] += slot.pending
            requests[key] = {
                "decoded": sum(counts.values()),
                "last_refresh": state.session.last_refresh_sparsities,
                "thought_tokens": {thought.name.lower(): count for thought, count in counts.items()},
                "retained_prompt": sum(info.length for info in segments if info.start < cache._prefill_tokens),
                "retained_history": sum(info.history_tokens for info in segments),
                "compressed_segments": sum(info.eviction_count > 0 for info in segments),
            }
            if cache.config.adaptive_max_budget is not None:
                requests[key]["history_budget"] = cache.history_budget
        return requests

    def thinkv_graph_usage(self) -> dict:
        return {"captures": self._graphs.captures if self._graphs is not None else 0,
                "replays": self._graphs.replays if self._graphs is not None else 0}

    def shutdown(self) -> None:
        for request_id in tuple(getattr(self, "_requests", ())):
            self._release(request_id)
        if hasattr(self, "_arena"):
            self._arena.trim()
        self._graphs = None
        self._controller = None
        if hasattr(self, "_model"):
            del self._model
