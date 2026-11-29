"""Check ThinKV pages and fused attention while replaying a saved history."""

import argparse
from collections import deque
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from thinkv import ThinKVConfig
from thinkv.kernels import attention as triton_attention
from thinkv.algorithm.cache import DecodeStep, _join
from thinkv.evaluation import _encode, _positive, _write_json, read_jsonl
from thinkv.transformers import TransformersThinKV, _load_inference_model


class CacheCheck:
    def __init__(self, recent_window):
        self.recent_window = recent_window
        self.recent = {}
        self.recording = False
        self.stage = DecodeStep._stage
        self.attend = triton_attention.attend_batch
        self.dense = {}
        self.layers = 0
        self.maximum = 0.

    def stage_layer(self, step, index, key, value, **kwargs):
        buffers = self.stage(step, index, key, value, **kwargs)
        if self.recent_window:
            self.recent[index].append((key.clone(), value.clone()))
        if self.recording:
            page = step._pages[index]
            dense = _join([buffer.read() for buffer in buffers])
            actual = page.materialize()
            for name in ("positions", "keys", "values"):
                torch.testing.assert_close(getattr(actual, name), getattr(dense, name), atol=0, rtol=0)
            if self.recent_window:
                recent = self.recent[index]
                n = len(recent)
                for actual, parts in zip((dense.keys, dense.values), zip(*recent, strict=True), strict=True):
                    torch.testing.assert_close(actual[:, -n:], torch.cat(parts, dim=1), atol=0, rtol=0)
                expected = torch.arange(step.position - n + 1, step.position + 1, device=key.device)
                torch.testing.assert_close(dense.positions[:, -n:], expected.expand(key.shape[0], -1), atol=0, rtol=0)
            self.dense[id(page)] = dense
        return buffers

    def attend_layers(self, pages, query, *, scale=None):
        fused = self.attend(pages, query, scale=scale)
        if self.recording:
            for page, q, actual in zip(pages, query, fused, strict=True):
                dense = self.dense.pop(id(page))
                q = q.float().reshape(dense.keys.shape[0], -1, q.shape[-1])
                scores = q @ dense.keys.float().transpose(-1, -2)
                weights = (scores * scale).softmax(-1)
                expected = (weights @ dense.values.float()).reshape_as(actual).to(actual.dtype)
                torch.testing.assert_close(actual, expected, atol=.008, rtol=.012)
                self.layers += 1
                self.maximum = max(self.maximum, (actual.float() - expected.float()).abs().max().item())
        return fused


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--history-backend", choices=("native", "triton"), default="native")
    parser.add_argument("--recent-window", type=int, help="override the archived protected window")
    parser.add_argument("--initial-reasoning", action=argparse.BooleanOptionalAction,
                        help="override the archived opening thought policy")
    parser.add_argument("--steps", type=_positive, nargs="+", required=True, help="one-based committed decode steps to check")
    parser.add_argument("--gpu-resident-layers", type=_positive)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    source = json.loads(args.source.read_text())
    settings = source["settings"]
    history, = (row for row in source["runs"] if (row["id"], row["repeat"], row["backend"])
                == (args.id, args.repeat, args.history_backend))
    steps = set(args.steps)
    if max(steps) > len(history["generated_ids"]):
        parser.error("the archived continuation is too short")
    config = settings["compression"].copy()
    config.setdefault("initial_reasoning", False)
    config.setdefault("recent_window", 0)
    config.setdefault("prefill_last_resort", False)
    if args.initial_reasoning is not None:
        config["initial_reasoning"] = args.initial_reasoning
    if args.recent_window is not None:
        config["recent_window"] = args.recent_window
    config = ThinKVConfig.from_dict(config, archived=True)
    if settings["dtype"] != "bfloat16" or config.budget != 1024:
        parser.error("use a BF16 benchmark with a 1,024-token budget")
    prompt, = (row for row in read_jsonl(Path(settings["dataset"])) if row.id == args.id)
    device = torch.device("cuda:0")
    model, placement = _load_inference_model(settings["model"], device, torch.bfloat16,
                                             gpu_resident_layers=args.gpu_resident_layers)
    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    prompt_ids = _encode(tokenizer, prompt.text, device, settings["raw_prompt"])
    if prompt_ids.shape[1] != history["prompt_tokens"]:
        raise RuntimeError("the rendered prompt length differs from the archive")
    continuation = torch.tensor([history["generated_ids"][:max(steps)]], device=device)
    checker = CacheCheck(config.recent_window)
    rows = []

    def stage(step, *args, **kwargs):
        return checker.stage_layer(step, *args, **kwargs)

    with (closing(TransformersThinKV(model, config, page_size=settings["page_size"], paged_attention="triton",
                                    arena_chunk_groups=settings["arena_chunk_groups"], device_placement=True,
                                    sparsity_window=settings.get("sparsity_window"))) as session,
          patch.object(DecodeStep, "_stage", stage),
          patch.object(triton_attention, "attend_batch", checker.attend_layers)):
        session.prefill(prompt_ids)
        if config.recent_window:
            for index in range(model.config.num_hidden_layers):
                layer = session.cache.layer(index)
                prefix = (tensor[:, -config.recent_window:].split(1, dim=1) for tensor in (layer.keys, layer.values))
                checker.recent[index] = deque(zip(*prefix, strict=True), maxlen=config.recent_window)
        for step, ids in enumerate(continuation.split(1, dim=1), 1):
            checker.recording = step in steps
            checker.layers = 0
            checker.maximum = 0.
            session.decode(ids)
            if checker.recording:
                if checker.dense or checker.layers != model.config.num_hidden_layers:
                    raise RuntimeError("the cache check missed a layer")
                segments = session.cache.segments
                rows.append({"step": step, "layers_checked": checker.layers, "retained": len(session.cache),
                             "recent": sum(segment.recent_tokens for segment in segments),
                             "evictions": sum(segment.eviction_count for segment in segments),
                             "thought": segments[-1].thought.name.lower(), "max_attention_error": checker.maximum})
                print(rows[-1], flush=True)
    _write_json(args.output, {"source": str(args.source), "id": args.id, "repeat": args.repeat,
                             "history_backend": args.history_backend,
                             "gpu": torch.cuda.get_device_name(device), "weight_placement": placement,
                             "config": asdict(config), "device_placement": True,
                             "paged_kv_positions_exact": True, "protected_kv_exact": bool(config.recent_window),
                             "rows": rows})


if __name__ == "__main__":
    main()
