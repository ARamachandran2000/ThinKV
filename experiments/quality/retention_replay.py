"""Replay the cache layout with recorded refresh scores and alternate retention schedules."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from thinkv import Components, ThinKVCache, ThinKVConfig
from thinkv.algorithm.cache import _Segment
from thinkv.evaluation import _write_json


def replay(config, row, shared_steps, *, verify):
    prompt_tokens, steps = row["prompt_tokens"], row["generated_tokens"] - 1
    refreshes = {record["decode_step"]: record for record in row["refresh"]}
    if len(refreshes) != len(row["refresh"]) or refreshes.keys() != set(range(0, steps, config.refresh_period)):
        raise ValueError(f"incomplete or inconsistent refresh trace for repeat {row['repeat']}")

    num_layers = max(config.thought_policy.layers) + 1
    cache = ThinKVCache(config, num_layers)
    prompt = torch.zeros((1, prompt_tokens, 1))
    cache.prefill([(prompt, prompt)] * num_layers)
    thoughts = Counter()
    first_below = {16: None, 8: None, 1: None}
    trace = []
    peak_tokens = 0
    for step in range(steps):
        observed = refreshes.get(step)
        scores = {int(layer): score for layer, score in observed["sparsities"].items()} if observed else None
        # Inspect only the production planner's metadata. No layer is staged,
        # and the transaction's buffers and operations are never published.
        with cache.begin_step(scores) as transaction:
            infos = tuple(route.info for route in transaction._routes)
            thought = transaction.thought.name.lower()
        cache._segments = tuple(_Segment(info, ()) for info in infos)
        cache._decode_tokens += 1
        thoughts[thought] += 1
        total = sum(info.length for info in infos)
        prefill = sum(info.length for info in infos if info.start < prompt_tokens)
        peak_tokens = max(peak_tokens, total)
        if config.hard_budget and sum(info.history_tokens for info in infos) > config.budget:
            raise ValueError(f"budget exceeded at step {step}")
        for limit, first in first_below.items():
            if first is None and prefill < limit:
                first_below[limit] = step
        counts = {"decode_step": step, "thought": thought, "prefill_retained": prefill, "retained_tokens": total}
        if observed:
            if verify and any(observed[key] != value for key, value in counts.items()):
                raise ValueError(f"archived route differs for repeat {row['repeat']} at step {step}")
            trace.append(counts)
        if step == shared_steps - 1:
            shared_final = counts

    if verify and (counts["retained_tokens"] != row["retained_tokens"]
                   or thoughts != Counter(row["thought_decode_tokens"])):
        raise ValueError(f"archived terminal route differs for repeat {row['repeat']}")
    return {"retention": config.retention, "verified_archive_refreshes": len(trace) if verify else 0,
            "shared_final": shared_final, "final": counts, "peak_retained_tokens": peak_tokens,
            "first_step_prefill_below": first_below, "refresh": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="paired benchmark JSON with refresh traces")
    parser.add_argument("--id", required=True, help="prompt ID from the source")
    parser.add_argument("--floor", type=int, nargs="+", default=(8, 16), help="alternate retention schedule floors")
    parser.add_argument("--allow-replay-drift", action="store_true",
                        help="replay scores from an earlier cache planner without requiring identical occupancy")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("the replay output must differ from its source")

    source_bytes = args.source.read_bytes()
    source = json.loads(source_bytes)
    settings = source["settings"]["compression"].copy()
    settings.setdefault("initial_reasoning", False)
    settings.setdefault("recent_window", 0)
    settings.setdefault("prefill_last_resort", False)
    config = ThinKVConfig.from_dict(settings, archived=True)
    if config.components is Components.TBQ:
        parser.error("retention replay requires a source with eviction enabled")
    rows = [row for row in source["runs"] if row["id"] == args.id and row.get("refresh")]
    if not rows or any(row["generated_tokens"] < 2 for row in rows):
        parser.error("the selected prompt must have at least one decode step and a saved refresh trace")
    if any(floor not in config.retention[:-1] for floor in args.floor):
        parser.error("alternate floors must be levels in the saved schedule above its original floor")
    alternatives = [replace(config, retention=config.retention[:config.retention.index(floor) + 1])
                    for floor in sorted(set(args.floor))]
    shared_steps = min(row["generated_tokens"] - 1 for row in rows)
    report = {"method": "production route planner replay with fixed observed refresh scores",
              "scope": "cache layout only; alternate schedules do not measure generation quality",
              "source": str(args.source), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
              "prompt_id": args.id, "config": source["settings"]["compression"],
              "shared_steps": shared_steps, "runs": []}
    if args.allow_replay_drift:
        report["requires_archived_occupancy_match"] = False
    for row in rows:
        scenarios = [replay(config, row, shared_steps, verify=not args.allow_replay_drift)]
        scenarios += [replay(alternative, row, shared_steps, verify=False) for alternative in alternatives]
        report["runs"].append({"repeat": row["repeat"], "backend": row["backend"], "prompt_tokens": row["prompt_tokens"],
                               "observed_correct": row["correct"], "observed_stopped_on_eos": row["stopped_on_eos"],
                               "decode_steps": row["generated_tokens"] - 1, "scenarios": scenarios})
    _write_json(args.output, report)
    verified = sum(run["scenarios"][0]["verified_archive_refreshes"] for run in report["runs"])
    print(f"Verified {verified} archived refreshes")


if __name__ == "__main__":
    main()
