"""Reference decoding for unpadded Llama and Qwen3 sequences."""
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
import math

import numpy as np
import torch

from thinkv.storage.arena import PackedArena
from thinkv.algorithm.cache import DecodeStep, ThinKVCache
from thinkv.runtime.cuda_graphs import DecodeGraphs
from thinkv.algorithm.policy import ThinKVConfig, _decode_logits, decode_sparsity


def _mapped_device(value) -> torch.device | None:
    try:
        device = torch.device("cuda", value) if type(value) is int else torch.device(value)
    except (RuntimeError, TypeError, ValueError):
        return None
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _uses_cpu_offload_on(model: torch.nn.Module, device: torch.device) -> bool:
    placements = getattr(model, "hf_device_map", None)
    if not isinstance(placements, dict) or not placements:
        return False
    targets = {_mapped_device(value) for value in placements.values()}
    if targets != {device, torch.device("cpu")}:
        return False
    try:
        from accelerate.hooks import AlignDevicesHook, SequentialHook
    except ImportError:
        return False

    def aligns(module, *, offload=False):
        hook = getattr(module, "_hf_hook", None)
        hooks = hook.hooks if isinstance(hook, SequentialHook) else (hook,)
        return any(isinstance(hook, AlignDevicesHook) and _mapped_device(hook.execution_device) == device
                   and (not offload or (hook.offload and hook.weights_map is not None)) for hook in hooks)

    return aligns(model) and all(aligns(module, offload=True) for module in model.modules()
                                 if any(p.is_meta for p in module.parameters(recurse=False)))


def _model_execution_device(model: torch.nn.Module) -> torch.device:
    devices = {parameter.device for parameter in model.parameters()}
    if len(devices) == 1:
        device, = devices
        if device.type in ("cpu", "cuda"):
            return device

    # Accelerate keeps offloaded weights on the host and installs them on the
    # execution device at each forward. Cache tensors stay on that single GPU.
    embedding_device = model.get_input_embeddings().weight.device
    if (embedding_device.type == "cuda" and devices == {embedding_device, torch.device("meta")}
            and _uses_cpu_offload_on(model, embedding_device)):
        return embedding_device
    raise ValueError("the adapter needs one CPU or CUDA execution device with resident or CPU-offloaded weights")


def _load_inference_model(checkpoint: str, device: torch.device, dtype: torch.dtype, *,
                          gpu_resident_layers: int | None = None) -> tuple[torch.nn.Module, dict | None]:
    from transformers import AutoConfig, AutoModelForCausalLM

    options = {"dtype": dtype, "attn_implementation": "sdpa"}
    if gpu_resident_layers is None:
        return AutoModelForCausalLM.from_pretrained(checkpoint, **options).to(device).eval(), None

    if device.type != "cuda":
        raise ValueError("CPU weight offload requires a CUDA execution device")
    from accelerate import __version__ as accelerate_version

    device = _mapped_device(device)
    config = AutoConfig.from_pretrained(checkpoint)
    if config.model_type not in ("llama", "qwen3"):
        raise ValueError("CPU weight offload requires a stock Llama or Qwen3 checkpoint")
    layers = config.num_hidden_layers
    if not 0 <= gpu_resident_layers < layers:
        raise ValueError(f"the number of GPU-resident layers must be between 0 and {layers - 1}")
    device_map = {name: str(device) for name in ("model.embed_tokens", "model.norm", "model.rotary_emb", "lm_head")}
    device_map.update({f"model.layers.{index}": str(device) if index < gpu_resident_layers else "cpu"
                       for index in range(layers)})
    model = AutoModelForCausalLM.from_pretrained(checkpoint, config=config, device_map=device_map, **options).eval()
    if _model_execution_device(model) != device:
        raise ValueError("the dispatched model does not execute on the requested CUDA device")
    placement = {"gpu_resident_decoder_layers": gpu_resident_layers,
                 "offloaded_decoder_layers": layers - gpu_resident_layers,
                 "inference_device": str(device), "accelerate": accelerate_version,
                 "device_map": {name: str(location) for name, location in model.hf_device_map.items()}}
    return model, placement


def _recent_sparsity(logits: torch.Tensor, visible: torch.Tensor | None = None) -> torch.Tensor:
    """Score [query heads, decode steps, recent keys] using the Figure 3 rule."""
    if visible is not None:
        logits = logits.masked_fill(~visible, -torch.inf)
    sparse = logits < logits.amax(dim=-1, keepdim=True) + math.log(0.01)
    if visible is not None:
        sparse &= visible
    count = logits.shape[-1] if visible is None else visible.sum(dim=-1)
    return sparse.sum(dim=-1).float().mean(dim=0) / count


def _recent_logits(query: torch.Tensor, key: torch.Tensor, recent: torch.Tensor) -> torch.Tensor:
    keys = torch.cat((recent, key), dim=1)
    heads, _, dim = keys.shape
    grouped = query.reshape(heads, -1, dim)
    return ((grouped @ keys.transpose(-1, -2)).float() * (dim ** -0.5)).reshape(-1, 1, keys.shape[1])


def _historical_attention(cache: ThinKVCache, query: torch.Tensor, keys: torch.Tensor,
                          positions: torch.Tensor) -> float:
    """Measure attention to older generated keys, using each head's physical positions."""
    horizon = max(cache.config.refresh_period, cache.config.recent_window)
    old = (positions >= cache._prefill_tokens) & (positions <= cache.next_position - horizon)
    weights = _decode_logits(query, keys).softmax(-1)[..., :-1]
    return (weights * old[:, None, :]).sum(-1).mean().clamp(0, 1).item()


class _Probe:
    """Supply retained K/V plus the candidate, without touching cache state."""

    def __init__(self, cache: ThinKVCache, recent_keys: dict[int, torch.Tensor],
                 history_attention: dict[int, float] | None = None):
        self.cache = cache
        self.recent_keys = recent_keys
        self.query: torch.Tensor | None = None
        self.sparsities: dict[int, float] = {}
        self.history_attention = history_attention

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self.cache.layer(layer_idx)
        all_keys = torch.cat((layer.keys, key[0]), dim=1)
        all_values = torch.cat((layer.values, value[0]), dim=1)
        if self.query is not None:
            if self.history_attention is not None:
                self.history_attention[layer_idx] = _historical_attention(self.cache, self.query, all_keys, layer.positions)
            recent = self.recent_keys.get(layer_idx)
            if recent is not None:
                logits = _recent_logits(self.query, key[0], recent)
                if not torch.isfinite(logits).all():
                    raise ValueError("recent-key attention logits must be finite")
                self.sparsities[layer_idx] = _recent_sparsity(logits).item()
            else:
                position = torch.full_like(layer.positions[:, :1], self.cache.next_position)
                all_positions = torch.cat((layer.positions, position), dim=1)
                self.sparsities[layer_idx] = decode_sparsity(self.query, all_keys, all_positions)
        return all_keys.unsqueeze(0), all_values.unsqueeze(0)


class _Commit:
    """Apply the shared decode plan before the stock self-attention runs."""

    def __init__(self, step: DecodeStep, projected_keys: dict[int, torch.Tensor | None]):
        self.step = step
        self.projected_keys = projected_keys

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.projected_keys:
            self.projected_keys[layer_idx] = key[0]
        result = self.step.update_layer(layer_idx, key[0], value[0])
        return result.keys.unsqueeze(0), result.values.unsqueeze(0)


class _FullCacheProbe:
    """Collect calibration scores from a separate, uncompressed native cache."""

    def __init__(self, native_cache, visible: torch.Tensor, window: tuple[torch.Tensor, torch.Tensor] | None):
        self.native_cache = native_cache
        self.visible = visible
        self.window = window
        self.query: torch.Tensor | None = None
        self.sparsities: list[torch.Tensor] = []
        self.finite: list[torch.Tensor] = []

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        all_keys, all_values = self.native_cache.update(key, value, layer_idx)
        assert self.query is not None
        heads, _, dim = all_keys.shape[1:]
        steps = self.query.shape[1]
        if self.window is None:
            grouped = self.query.reshape(heads, -1, steps, dim).float()
            logits = (grouped @ all_keys[0, :, None].float().transpose(-1, -2)) * (dim ** -0.5)
            self.finite.append((logits.isfinite() | ~self.visible).all())
            pooled = logits.amax(1).masked_fill(~self.visible, -torch.inf)
            distribution = pooled.softmax(-1).mean(0)
            cutoff = 0.01 * distribution.amax(-1, keepdim=True)
            hits = ((distribution < cutoff) & self.visible).sum(-1)
            self.sparsities.append(hits / self.visible.sum(-1))
        else:
            indices, recent_visible = self.window
            grouped = self.query.reshape(heads, -1, dim)
            logits = (grouped @ all_keys[0].transpose(-1, -2)).float() * (dim ** -0.5)
            logits = logits.reshape(-1, steps, all_keys.shape[-2])
            recent_logits = logits.gather(-1, indices.expand(logits.shape[0], -1, -1))
            self.finite.append((recent_logits.isfinite() | ~recent_visible).all())
            self.sparsities.append(_recent_sparsity(recent_logits, recent_visible))
        return all_keys, all_values


class TransformersThinKV:
    """One ThinKV session for an existing, evaluation-mode causal LM.

    Supports the stock Transformers 5.22 Llama and Qwen3 implementations
    with static RoPE, full attention, and eager or SDPA on one device.
    Accelerate can keep a subset of the weights on the CPU for one CUDA device.
    Session state is independent even when several sessions share the model.
    """

    def __init__(self, model: torch.nn.Module, config: ThinKVConfig, *, page_size: int | None = None,
                 paged_attention: str = "torch", arena_chunk_groups: int | None = None,
                 sparsity_window: int | None = None, packed_arena: PackedArena | None = None,
                 device_placement: bool = False, packed_refresh: bool = False):
        try:
            from transformers.models.llama.modeling_llama import LlamaForCausalLM
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope
            from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as qwen_rope
        except ImportError as exc:
            raise ImportError("Install thinkv[transformers] to use the model adapter") from exc
        if isinstance(model, LlamaForCausalLM):
            self._rotate = llama_rope
            self._is_qwen = False
        elif isinstance(model, Qwen3ForCausalLM):
            self._rotate = qwen_rope
            self._is_qwen = True
        else:
            raise ValueError("the adapter requires a stock LlamaForCausalLM or Qwen3ForCausalLM")
        if model.training:
            raise ValueError("call model.eval() before creating a ThinKV session")
        if model.config._attn_implementation not in ("eager", "sdpa"):
            raise ValueError("the adapter requires eager or sdpa attention")
        layer_types = getattr(model.config, "layer_types", None)
        if layer_types and any(kind != "full_attention" for kind in layer_types):
            raise ValueError("the adapter requires full attention in every layer")
        if model.model.rotary_emb.rope_type not in ("default", "llama3"):
            raise ValueError("the adapter requires default or llama3 RoPE")
        self.model = model
        self.device = _model_execution_device(model)
        if paged_attention not in ("torch", "triton"):
            raise ValueError("paged_attention must be torch or triton")
        if paged_attention == "triton" and (page_size is None or self.device.type != "cuda"):
            raise ValueError("Triton attention requires page_size and a CUDA model")
        layers = len(model.model.layers)
        if max(config.thought_policy.layers) >= layers:
            raise ValueError("policy layers must exist in the model")
        if sparsity_window is not None and (type(sparsity_window) is not int or sparsity_window < 2):
            raise ValueError("sparsity_window must be at least two keys")
        if packed_refresh and (paged_attention != "triton" or sparsity_window is None):
            raise ValueError("packed_refresh requires Triton attention and a recent-key sparsity window")
        self.cache = ThinKVCache(config, layers, page_size=page_size,
                                 arena_chunk_groups=arena_chunk_groups, packed_arena=packed_arena,
                                 device_placement=device_placement)
        if packed_arena is not None and packed_arena.device != self.device:
            raise ValueError("packed arena and model must be on the same device")
        self.sparsity_window = sparsity_window
        self._recent_keys: dict[int, torch.Tensor] = {}
        self._paged = page_size is not None
        self._paged_attention = paged_attention
        self._packed_refresh = packed_refresh
        self._last_refresh_sparsities: dict[int, float] = {}

    @property
    def last_refresh_sparsities(self) -> dict[int, float]:
        """Measured scores from the most recent committed refresh."""
        return self._last_refresh_sparsities.copy()

    @property
    def sparsity_history_bytes(self) -> int:
        """Full-precision key bytes retained for the optional recent-key probe."""
        return sum(tensor.numel() * tensor.element_size() for tensor in self._recent_keys.values())

    def _validate_ids(self, input_ids: torch.Tensor, *, decode: bool) -> None:
        if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]
                or input_ids.dtype != torch.long or input_ids.device != self.device
                or (decode and input_ids.shape[1] != 1)):
            raise ValueError("input_ids must be unpadded int64 [1, tokens] on the model device")
        if self.model.training:
            raise ValueError("the model must stay in evaluation mode")

    def close(self) -> None:
        """End this request and release its cache and recent-key history."""
        self.cache.close()
        self._recent_keys.clear()
        self._last_refresh_sparsities.clear()

    def _prefill_backbone(self, input_ids: torch.Tensor):
        return self.model.model(input_ids=input_ids, use_cache=True, return_dict=True,
                                output_attentions=False, output_hidden_states=False)

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Initialize the session with native causal attention and return final prompt logits."""
        self.cache._require_open()
        self.cache._check_arena_device(self.device)
        if self.cache.next_position:
            raise ValueError("create a new session to prefill another prompt")
        self._validate_ids(input_ids, decode=False)
        result = self._prefill_backbone(input_ids)
        logits = self.model.lm_head(result.last_hidden_state[:, -1:])
        layers = [(layer.keys[0], layer.values[0]) for layer in result.past_key_values.layers]
        history = {}
        if self.sparsity_window is not None:
            history = {index: layers[index][0][:, 1 - self.sparsity_window:].clone()
                       for index in self.cache.config.thought_policy.layers}
        self.cache.prefill(layers)
        self._recent_keys = history
        return logits

    def _query(self, attention: torch.nn.Module, normalized: torch.Tensor) -> torch.Tensor:
        query = attention.q_proj(normalized).reshape(*normalized.shape[:2], -1, attention.head_dim)
        if self._is_qwen:
            query = attention.q_norm(query)
        return query.transpose(1, 2)

    def _probe_query(self, layer: torch.nn.Module, hidden: torch.Tensor, rotary: tuple) -> torch.Tensor:
        query = self._query(layer.self_attn, layer.input_layernorm(hidden))
        return self._rotate(query, query, *rotary)[0][0, :, 0]

    def _paged_layer(self, layer: torch.nn.Module, hidden: torch.Tensor, rotary: tuple,
                     steps: Sequence[DecodeStep], projected: Sequence[dict[int, torch.Tensor | None]],
                     invalid: torch.Tensor | None = None) -> torch.Tensor:
        query, keys, values = self._paged_qkv(layer, hidden, rotary)
        attended = self._paged_attention_step(layer, query, keys, values, steps, projected, invalid)
        return self._paged_output(layer, hidden, attended)

    def _paged_attention_step(self, layer, query, keys, values, steps, projected, invalid=None):
        attention = layer.self_attn
        index = attention.layer_idx
        query = query[:, :, 0]
        if not query.is_floating_point() or not math.isfinite(attention.scaling):
            raise ValueError("paged queries must be floating point and the attention scale must be finite")
        if self._paged_attention == "triton":
            try:
                from .kernels.attention import attend_batch, qkv_isfinite
            except ModuleNotFoundError as exc:
                if exc.name == "triton":
                    raise ImportError("install thinkv[triton] for fused CUDA attention") from exc
                raise
            finite = qkv_isfinite(query, keys, values, invalid=invalid)
        else:
            finite = bool(torch.stack([t.isfinite().all() for t in (query, keys, values)]).all())
        if finite is False:
            raise ValueError("paged Q/K/V must be finite")
        for row, step in enumerate(steps):
            if index in projected[row]:
                projected[row][index] = keys[row]
            step._stage(index, keys[row], values[row], check_finite=False)
        pages = tuple(step._pages[index] for step in steps)
        if self._paged_attention == "triton":
            result = attend_batch(pages, query, scale=attention.scaling)
        else:
            result = torch.stack([page.attend(row, scale=attention.scaling) for page, row in zip(pages, query)])
        return result

    def _paged_qkv(self, layer: torch.nn.Module, hidden: torch.Tensor,
                   rotary: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attention = layer.self_attn
        normalized = layer.input_layernorm(hidden)
        shape = (*normalized.shape[:2], -1, attention.head_dim)
        query = self._query(attention, normalized)
        key = attention.k_proj(normalized).reshape(shape)
        if self._is_qwen:
            key = attention.k_norm(key)
        query, key = self._rotate(query, key.transpose(1, 2), *rotary)
        value = attention.v_proj(normalized).reshape(shape).transpose(1, 2)
        return query, key, value

    @staticmethod
    def _paged_output(layer: torch.nn.Module, hidden: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
        hidden = hidden + layer.self_attn.o_proj(result.reshape(*hidden.shape[:2], -1))
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    @staticmethod
    def _layer(layer: torch.nn.Module, hidden: torch.Tensor, positions: torch.Tensor, rotary: tuple,
               update: _Probe | _Commit | _FullCacheProbe, mask: torch.Tensor | None = None) -> torch.Tensor:
        return layer(hidden, position_ids=positions, position_embeddings=rotary,
                     attention_mask=mask, past_key_values=update, use_cache=True)

    @torch.inference_mode()
    def calibration_trace(self, prompt_ids: torch.Tensor, continuation_ids: torch.Tensor, *,
                          chunk_size: int = 32, sparsity_window: int | None = None) -> np.ndarray:
        """Replay fixed continuation IDs with native K/V.

        The default uses the paper's pooled full-context score. Pass a window
        size to capture the per-query-head score used by the Figure 3 fit.
        """
        self._validate_ids(prompt_ids, decode=False)
        self._validate_ids(continuation_ids, decode=False)
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("calibration chunk_size must be a positive integer")
        if sparsity_window is not None and (type(sparsity_window) is not int or sparsity_window < 2):
            raise ValueError("sparsity_window must be at least two keys")
        offsets = None if sparsity_window is None else torch.arange(sparsity_window - 1, -1, -1, device=self.device)
        result = self._prefill_backbone(prompt_ids)
        backbone = self.model.model
        start = prompt_ids.shape[1]
        trace = []
        finite = []
        for chunk in continuation_ids.split(chunk_size, dim=1):
            end = start + chunk.shape[1]
            hidden = backbone.embed_tokens(chunk)
            positions = torch.arange(start, end, device=self.device).unsqueeze(0)
            visible = torch.arange(end, device=self.device) <= positions.T
            mask = hidden.new_zeros(visible.shape).masked_fill(~visible, torch.finfo(hidden.dtype).min)
            window = None
            if offsets is not None:
                indices = positions.T - offsets
                window = indices.clamp_min(0), indices >= 0
            probe = _FullCacheProbe(result.past_key_values, visible, window)
            rotary = backbone.rotary_emb(hidden, positions)
            for layer in backbone.layers:
                query = self._query(layer.self_attn, layer.input_layernorm(hidden))
                probe.query = self._rotate(query, query, *rotary)[0][0]
                hidden = self._layer(layer, hidden, positions, rotary, probe, mask[None, None])
            trace.append(torch.stack(probe.sparsities, dim=-1))
            finite.append(torch.stack(probe.finite).all())
            start = end
        if not torch.stack(finite).all():
            raise ValueError("calibration logits must be finite")
        return torch.cat(trace).to(device="cpu", dtype=torch.float64).numpy()

    def _require_decode(self) -> None:
        self.cache._require_open()
        self.cache._check_arena_device(self.device)
        if not self.cache.next_position:
            raise ValueError("prefill the session before decoding")

    def _refresh_scores(self, embedding: torch.Tensor, positions: torch.Tensor,
                        rotary: tuple, *, history_attention: dict[int, float] | None = None
                        ) -> dict[int, float] | None:
        if not self.cache.needs_refresh:
            return None
        if self._packed_refresh:
            return _packed_recent_scores((self,), embedding, rotary, history_attention=[history_attention])[0]
        selected = set(self.cache.config.thought_policy.layers)
        probe = _Probe(self.cache, self._recent_keys, history_attention)
        hidden = embedding
        for index in range(max(selected) + 1):
            layer = self.model.model.layers[index]
            probe.query = self._probe_query(layer, hidden, rotary) if index in selected else None
            hidden = self._layer(layer, hidden, positions, rotary, probe)
        return probe.sparsities

    def _next_history(self, projected: dict[int, torch.Tensor | None]) -> dict[int, torch.Tensor]:
        history = {}
        for index, key in projected.items():
            previous = self._recent_keys[index]
            start = max(0, previous.shape[1] - (self.sparsity_window - 2))
            history[index] = torch.cat((previous[:, start:], key), dim=1)
        return history

    @torch.inference_mode()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Process a single input token and return logits for the next token."""
        self._require_decode()
        self._validate_ids(input_ids, decode=True)
        backbone = self.model.model
        embedding = backbone.embed_tokens(input_ids)
        positions = torch.full_like(input_ids, self.cache.next_position)
        rotary = backbone.rotary_emb(embedding, positions)
        history_attention = {} if self.cache.needs_budget_probe else None
        scores = self._refresh_scores(embedding, positions, rotary, history_attention=history_attention)
        with self.cache.begin_step(scores, history_attention=history_attention) as step:
            projected = dict.fromkeys(self._recent_keys)
            hidden = embedding
            if self._paged:
                steps, keys_by_request = (step,), (projected,)
                for layer in backbone.layers:
                    hidden = self._paged_layer(layer, hidden, rotary, steps, keys_by_request)
            else:
                committed = _Commit(step, projected)
                for layer in backbone.layers:
                    hidden = self._layer(layer, hidden, positions, rotary, committed)
            logits = self.model.lm_head(backbone.norm(hidden))
            history = self._next_history(projected)
            step.commit()
        self._recent_keys = history
        if scores is not None:
            self._last_refresh_sparsities = scores
        return logits

    @torch.inference_mode()
    def generate(
        self, input_ids: torch.Tensor, *, max_new_tokens: int, eos_token_id: int | Iterable[int] | None = None
    ) -> torch.Tensor:
        """Run single-sequence greedy generation, returning prompt and generated IDs."""
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if eos_token_id is None:
            eos_token_id = self.model.generation_config.eos_token_id
        eos_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
        logits = self.prefill(input_ids)
        tokens = [input_ids]
        for step in range(max_new_tokens):
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens.append(token)
            if token.item() in eos_ids or step + 1 == max_new_tokens:
                break
            logits = self.decode(token)
        return torch.cat(tokens, dim=1)


def _packed_recent_scores(sessions: Sequence[TransformersThinKV], hidden: torch.Tensor,
                          rotary: tuple, *, history_attention: Sequence[dict[int, float] | None] | None = None
                          ) -> list[dict[int, float]]:
    """Read committed pages and the candidate without starting a cache transaction."""
    try:
        from .kernels.attention import attend_batch
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            raise ImportError("install thinkv[triton] for fused CUDA attention") from exc
        raise

    first = sessions[0]
    scores = [{} for _ in sessions]
    finite = []
    selected = [set(s.cache.config.thought_policy.layers) for s in sessions]
    last = max(max(layers) for layers in selected)
    pages = ()
    try:
        for index, layer in enumerate(first.model.model.layers):
            query, key, value = first._paged_qkv(layer, hidden, rotary)
            query = query[:, :, 0]
            for row, session in enumerate(sessions):
                if index in selected[row]:
                    logits = _recent_logits(query[row], key[row], session._recent_keys[index])
                    finite.append(logits.isfinite().all())
                    scores[row][index] = _recent_sparsity(logits).reshape(())
                    if history_attention is not None and history_attention[row] is not None:
                        retained = session.cache.layer(index)
                        keys = torch.cat((retained.keys, key[row]), dim=1)
                        history_attention[row][index] = _historical_attention(
                            session.cache, query[row], keys, retained.positions)
            if index == last:
                break
            pages = tuple(s.cache._pages[index] for s in sessions)
            attended = attend_batch(pages, query, scale=layer.self_attn.scaling, candidate=(key, value))
            hidden = first._paged_output(layer, hidden, attended)
        if not torch.stack(finite).all():
            raise ValueError("recent-key attention logits must be finite")
        floats = iter(torch.stack([score for row in scores for score in row.values()]).tolist())
        return [{index: next(floats) for index in row} for row in scores]
    except BaseException as exc:
        # Packed readers may hold committed group leases in unwound frames.
        pages = ()
        cache = next((s.cache for s in sessions if s.cache._shared_arena is not None), first.cache)
        cache._release_failed_frames(exc)
        raise


def _batch_refresh_scores(sessions: Sequence[TransformersThinKV], hidden: torch.Tensor,
                          positions: torch.Tensor, rotary: tuple, history_attention: Sequence[dict[int, float] | None]
                          ) -> list[dict[int, float] | None]:
    rows = [row for row, s in enumerate(sessions) if s._packed_refresh and s.cache.needs_refresh]
    scores = [None if s._packed_refresh else s._refresh_scores(
        hidden[row:row + 1], positions[row:row + 1], tuple(part[row:row + 1] for part in rotary),
        history_attention=history_attention[row])
        for row, s in enumerate(sessions)]
    if rows:
        indices = torch.tensor(rows, dtype=torch.long, device=hidden.device)
        values = _packed_recent_scores(tuple(sessions[row] for row in rows), hidden.index_select(0, indices),
                                       tuple(part.index_select(0, indices) for part in rotary),
                                       history_attention=[history_attention[row] for row in rows])
        for row, score in zip(rows, values):
            scores[row] = score
    return scores


@torch.inference_mode()
def decode_batch(sessions: Sequence[TransformersThinKV], input_ids: torch.Tensor,
                 *, graphs: DecodeGraphs | None = None, defer_qkv_validation: bool = False) -> torch.Tensor:
    """Decode one token per active paged session, in the caller's row order.

    Sessions share a model and backend. The caller provides one valid token ID
    per row, serializes access to the sessions, and may change the active cohort
    on every call. Host-observed failures before publication abort the cohort.
    """
    sessions = tuple(sessions)
    if not sessions or len({id(session.cache) for session in sessions}) != len(sessions):
        raise ValueError("decode_batch needs distinct, nonempty sessions")
    first = sessions[0]
    if graphs is not None and (graphs.model is not first.model or graphs.device != first.device):
        raise ValueError("decode graphs must belong to the batch's model and CUDA device")
    if any(session.model is not first.model or not session._paged
           or session._paged_attention != first._paged_attention for session in sessions):
        raise ValueError("batch sessions must use the same model and paged attention backend")
    if first._paged_attention == "triton" and len({s.cache.config.group_size for s in sessions}) != 1:
        raise ValueError("batched Triton sessions must use the same group size")
    if defer_qkv_validation and (first._paged_attention != "triton" or not all(s.cache.config.recent_window for s in sessions)):
        raise ValueError("deferred Q/K/V validation requires Triton attention and a protected recent window")
    if input_ids.shape != (len(sessions), 1) or input_ids.dtype != torch.long or input_ids.device != first.device:
        raise ValueError("input_ids must be int64 [requests, 1] on the model device")
    for row, session in enumerate(sessions):
        session._require_decode()
        session._validate_ids(input_ids[row:row + 1], decode=True)
    backbone = first.model.model
    if ((input_ids < 0) | (input_ids >= backbone.embed_tokens.num_embeddings)).any():
        raise ValueError("batch contains a token ID outside the embedding vocabulary")
    hidden = backbone.embed_tokens(input_ids)
    positions = torch.tensor([[s.cache.next_position] for s in sessions], device=first.device)
    rotary = backbone.rotary_emb(hidden, positions)
    history_attention = [{} if s.cache.needs_budget_probe else None for s in sessions]
    scores = _batch_refresh_scores(sessions, hidden, positions, rotary, history_attention)
    # The newest K/V remain raw, so speculative staging cannot feed them to a packer or eviction.
    invalid = torch.zeros((), device=first.device, dtype=torch.int32) if defer_qkv_validation else None
    with ExitStack() as transactions:
        steps = [transactions.enter_context(s.cache.begin_step(score, history_attention=attention))
                 for s, score, attention in zip(sessions, scores, history_attention, strict=True)]
        projected = [dict.fromkeys(s._recent_keys) for s in sessions]
        if graphs is None or len(sessions) > graphs.max_batch_size:
            for layer in backbone.layers:
                hidden = first._paged_layer(layer, hidden, rotary, steps, projected, invalid)
            logits = first.model.lm_head(backbone.norm(hidden))
        else:
            for index, layer in enumerate(backbone.layers):
                def project(state, cos, sin):
                    return first._paged_qkv(layer, state, (cos, sin))

                query, keys, values = graphs.run((index, "qkv"), project, hidden, *rotary)
                attended = first._paged_attention_step(layer, query, keys, values, steps, projected, invalid)
                hidden = graphs.run((index, "mlp"), lambda state, result: first._paged_output(layer, state, result),
                                    hidden, attended)
            # A capacity retry can run another cohort of the same size before sampling this one.
            logits = graphs.run(("logits",), lambda state: first.model.lm_head(backbone.norm(state)), hidden).clone()
        if invalid is not None and invalid.item():
            raise ValueError("paged Q/K/V must be finite")
        histories = [session._next_history(keys) for session, keys in zip(sessions, projected)]
        prepared = []
        try:
            for step in steps:
                prepared.append(step._prepare_commit())
            for row, session in enumerate(sessions):
                steps[row]._publish(prepared[row])
                session._recent_keys = histories[row]
                if scores[row] is not None:
                    session._last_refresh_sparsities = scores[row]
        finally:
            prepared.clear()
    return logits
