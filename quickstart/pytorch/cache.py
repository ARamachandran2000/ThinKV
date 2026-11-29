"""Run thought-adaptive prefill and decode on CPU without a model checkpoint."""

import torch

from thinkv import ThinKVCache, ThinKVConfig, ThoughtPolicy, decode_attention


def main() -> None:
    rng = torch.Generator().manual_seed(7)
    config = ThinKVConfig(ThoughtPolicy((0,), low=0.5, high=0.8),
                          budget=32, recent_window=16, refresh_period=32)
    cache = ThinKVCache(config, num_layers=1)
    try:
        prefix_k, prefix_v = (torch.randn(4, 64, 32, generator=rng) for _ in range(2))
        cache.prefill([(prefix_k, prefix_v)])

        # An integration supplies model-projected queries and keys after RoPE.
        query = torch.randn(16, 32, generator=rng)
        key = torch.randn(4, 1, 32, generator=rng)
        value = torch.randn(4, 1, 32, generator=rng)
        scores = {0: cache.probe(0, query, key)} if cache.needs_refresh else None
        thought = cache.step([(key, value)], scores)
        layer = cache.layer(0)
        output = decode_attention(query, layer.keys, layer.values)
        usage = cache.usage()
        assert output.shape == query.shape
        assert usage.retained_tokens <= config.budget + config.recent_window
        print(f"{thought.name.lower()}, position {cache.next_position}, "
              f"{usage.retained_tokens} retained entries, {cache.payload_bytes} KV payload bytes")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
