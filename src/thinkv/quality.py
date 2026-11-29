"""Aggregate paired answer-quality reports produced by the evaluation CLI."""

from collections import Counter
from pathlib import Path
import json


_OUTCOMES = {(True, True): "both_correct", (True, False): "native_only",
             (False, True): "compressed_only", (False, False): "neither_correct"}


def summarize_quality(paths: list[Path], backend: str, *, allow_partial: bool = False) -> dict:
    """Compare scored generations over the declared manifests of disjoint shards."""
    if backend == "native":
        raise ValueError("choose a compressed backend to compare with native")
    backends = ("native", backend)
    planned = set()
    rows = {}
    protocol = None
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        manifest = report["settings"]
        complete = report.get("complete", True)
        if type(complete) is not bool or manifest.get("teacher_forced") or (not complete and not allow_partial):
            raise ValueError(f"{path} must contain a completed, answer-scored generation run")
        if "backends" in manifest and not set(backends).issubset(manifest["backends"]):
            raise ValueError(f"{path} did not schedule both requested backends")
        settings = {k: v for k, v in manifest.items()
                    if k not in ("device", "prompt_ids", "backends", "prompt_set_sha256")}
        if protocol is None:
            protocol = settings
        elif protocol != settings:
            raise ValueError(f"{path} used a different model, policy, or generation protocol")
        prompt_ids = manifest["prompt_ids"]
        repeats = manifest["repeats"]
        if type(repeats) is not int or repeats < 1:
            raise ValueError(f"{path} must declare a positive number of repeats")
        expected = {(identifier, repeat) for identifier in prompt_ids for repeat in range(1, repeats + 1)}
        if not expected or len(set(prompt_ids)) != len(prompt_ids) or expected & planned:
            raise ValueError(f"{path} must declare a nonempty, disjoint prompt shard")
        planned.update(expected)
        observed = set()
        for row in report["runs"]:
            kind = row["backend"]
            if kind not in backends:
                continue
            key = row["id"], row["repeat"]
            if type(row["repeat"]) is not int or key not in expected:
                raise ValueError(f"{path} contains a result outside the shard manifest: {key}")
            observed.add((*key, kind))
            pair = rows.setdefault(key, {})
            if kind in pair:
                raise ValueError(f"duplicate {kind} result for {key}")
            pair[kind] = row
        if complete and len(observed) != len(expected) * len(backends):
            raise ValueError(f"{path} results do not cover the complete shard manifest")
    if not planned:
        raise ValueError("no planned quality pairs found")

    cap = protocol["max_new_tokens"]
    counts = {kind: Counter(correct=0, final_boxes=0, eos=0, token_cap=0, unfinished_reasoning=0)
              for kind in backends}
    scored = Counter()
    outcomes = Counter()
    details = []
    for (identifier, repeat), pair in rows.items():
        for kind, row in pair.items():
            key = identifier, repeat, kind
            if row["expected"] is None or any(type(row[flag]) is not bool
                                               for flag in ("correct", "stopped_on_eos", "reasoning_closed")):
                raise ValueError(f"unscored or incomplete result for {key}")
            tokens = row["generated_tokens"]
            if type(tokens) is not int or not 1 <= tokens <= cap or (not row["stopped_on_eos"] and tokens != cap):
                raise ValueError(f"token count or stop reason disagrees with the cap for {key}")
            if "generated_ids" in row and len(row["generated_ids"]) != tokens:
                raise ValueError(f"saved token IDs disagree with the token count for {key}")
            if (row["correct"] and not row["answer"]) or (row["answer"] and not row["reasoning_closed"]):
                raise ValueError(f"saved final answer disagrees with the score or reasoning marker for {key}")
            seed = row.get("sample_seed")
            if protocol.get("decoding") == "sampled" and (type(seed) is not int or not 0 <= seed < 2**64):
                raise ValueError(f"missing or invalid sampled generation seed for {key}")
            scored[kind] += 1
            counts[kind].update({
                "correct": int(row["correct"]),
                "final_boxes": int(bool(row["answer"])),
                "eos": int(row["stopped_on_eos"]),
                "token_cap": int(not row["stopped_on_eos"]),
                "unfinished_reasoning": int(not row["reasoning_closed"]),
            })
        if len(pair) < len(backends):
            continue
        native, compressed = pair["native"], pair[backend]
        if native["expected"] != compressed["expected"] or native.get("sample_seed") != compressed.get("sample_seed"):
            raise ValueError(f"mismatched answer or sample seed for {(identifier, repeat)}")
        outcome = _OUTCOMES[native["correct"], compressed["correct"]]
        outcomes[outcome] += 1
        details.append({
            "id": identifier, "repeat": repeat, "expected": native["expected"], "outcome": outcome,
            "sample_seed": native.get("sample_seed"),
            **{kind: {key: row[key] for key in
                      ("answer", "correct", "generated_tokens", "stopped_on_eos", "reasoning_closed")}
               for kind, row in pair.items()},
        })
    denominator = len(planned)
    complete = len(details) == denominator
    gap_count = counts[backend]["correct"] - counts["native"]["correct"]
    report = {
        "sources": [str(path) for path in paths], "protocol": protocol,
        "paired_generations": len(details), "unique_prompts": len({key[0] for key in planned}),
        "backends": {kind: {"accuracy": stats["correct"] / denominator if scored[kind] == denominator else None,
                            **stats}
                     for kind, stats in counts.items()},
        "paired_outcomes": {label: outcomes[label] for label in _OUTCOMES.values()},
        "compressed_minus_native_pp": 100 * gap_count / denominator if complete else None,
        "pairs": details,
    }
    if allow_partial:
        missing = {kind: denominator - scored[kind] for kind in backends}
        pending = []
        for identifier, repeat in sorted(planned):
            pair = rows.get((identifier, repeat), {})
            missing_backends = [kind for kind in backends if kind not in pair]
            if missing_backends:
                pending.append({"id": identifier, "repeat": repeat, "missing_backends": missing_backends})
        for kind, stats in report["backends"].items():
            correct = counts[kind]["correct"]
            stats.update(scored_generations=scored[kind], remaining_generations=missing[kind],
                         accuracy_bounds=[correct / denominator, (correct + missing[kind]) / denominator])
        report.update(complete=complete, planned_pairs=denominator,
                      compressed_minus_native_pp_bounds=[100 * (gap_count - missing["native"]) / denominator,
                                                         100 * (gap_count + missing[backend]) / denominator],
                      pending_pairs=pending)
    return report
