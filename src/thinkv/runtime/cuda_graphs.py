"""Replay fixed-shape decode operations around ThinKV's variable cache work."""

from dataclasses import dataclass

import torch


@dataclass
class _Region:
    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, ...]
    output: torch.Tensor | tuple[torch.Tensor, ...]


class DecodeGraphs:
    """One worker's CUDA graphs, keyed by decode batch size and model region."""

    def __init__(self, model: torch.nn.Module, device: torch.device, max_batch_size: int):
        if device.type != "cuda" or type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("decode graphs require CUDA and a positive graph batch limit")
        self.model = model
        self.device = device
        self.max_batch_size = max_batch_size
        self._regions: dict[tuple, _Region] = {}
        self._stream = torch.cuda.Stream(device=device)
        self._replay_stream = None
        self.replays = 0

    @property
    def captures(self) -> int:
        return len(self._regions)

    def run(self, name: tuple, operation, *inputs: torch.Tensor):
        batch = inputs[0].shape[0]
        if batch > self.max_batch_size:
            return operation(*inputs)
        key = (batch, *name)
        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream(self.device)
            if self._replay_stream is None:
                self._replay_stream = current
            elif current != self._replay_stream:
                raise ValueError("decode graphs must replay on their owning CUDA stream")
            region = self._regions.get(key)
            if region is None:
                static = tuple(value.clone(memory_format=torch.preserve_format) for value in inputs)
                self._stream.wait_stream(current)
                with torch.cuda.stream(self._stream):
                    operation(*static)
                current.wait_stream(self._stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self._stream, capture_error_mode="thread_local"):
                    output = operation(*static)
                region = self._regions[key] = _Region(graph, static, output)
            else:
                for static, value in zip(region.inputs, inputs, strict=True):
                    static.copy_(value)
            region.graph.replay()
            self.replays += 1
        return region.output
