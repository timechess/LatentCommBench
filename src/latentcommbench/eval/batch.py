"""Batched evaluation; cost is settled once from the batch log after the run."""

from itertools import islice
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from latentcommbench.data import read
from .runtime import Runtime, generation_at

RESUME_KEYS = ("protocol", "recipe", "agents", "options", "checkpoints", "calibration", "data", "seed",
               "qa_answer_line", "batch_size", "max_batch_tokens", "batch_rank", "batch_world_size")
# Changing batching requires a fresh run, so latency never mixes batch configurations.


def records(path, *, repair=False):
    """Read completed JSONL records; resume can discard an interrupted final write."""
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end != len(data):
        if not repair:
            raise ValueError(f"Incomplete JSONL record: {path}")
        with path.open("r+b") as f:
            f.truncate(end)
        data = data[:end]
    return [json.loads(line) for line in data.split(b"\n") if line]


def batches(examples, lengths, size, token_budget, generation):
    pending, longest = [], 0
    for example in sorted(examples, key=lambda ex: lengths[ex.task.id]):
        length = lengths[example.task.id]
        if pending and (
            len(pending) == size
            or (token_budget > 0
                and (len(pending) + 1) * (max(longest, length) + generation) > token_budget)
        ):
            yield pending
            pending, longest = [], 0
        pending.append(example)
        longest = max(longest, length)
    if pending:
        yield pending


def row(example, prediction, status="ok", **extra):
    return dict(
        id=example.task.id,
        benchmark=example.metadata["benchmark"],
        metadata=example.metadata,
        prediction=prediction,
        status=status,
        **extra,
    )


def claim(path):
    """Atomically claim one deterministic batch across local worker processes."""
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w") as stream:
        stream.write(str(os.getpid()) + "\n")
    return True


def evaluate(config, output, *, limit=None, resume=False):
    """Run all examples in batches and log each batch's cost.

    Args:
        config (dict): Evaluation settings including batch_size and data paths.
        output (str | Path): Result directory; existing directories require resume.
        limit (int | None): Diagnostic cap per source file.
        resume (bool): Reuse saved IDs after protocol-compatibility checks.

    With a claim_directory, workers dynamically claim deterministic batches via
    atomic files, so a faster GPU continues taking work. Without it, batch_rank and
    batch_world_size retain the static fallback. Successful batches are flushed to
    JSONL. OOM splits the pending batch rather than changing generation budgets.
    A partial final JSONL record can be repaired when resuming.
    Latency, communication and FLOPs are settled once by rescore from batches.jsonl."""
    from .runner import build, rescore

    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    torch.manual_seed(config.get("seed", 0))
    prediction_path = output / "predictions.jsonl"
    saved = {r["id"]: r for r in records(prediction_path, repair=resume)}
    records(output / "batches.jsonl", repair=resume)
    completed = {key for key, value in saved.items() if value["status"] != "error"}
    if config.get("claim_completed"):
        completed.update(json.loads(Path(config["claim_completed"]).read_text()))
    claim_directory = Path(config["claim_directory"]) if config.get("claim_directory") else None
    runtime = Runtime(
        [spec.get("device", "cuda:0") for spec in config["agents"].values()]
    )
    started = perf_counter()
    manager = build(config, runtime)
    if not manager.supports_batch:
        raise ValueError(f"{config['recipe']} does not support batched evaluation")
    setup_ms = (perf_counter() - started) * 1000
    senders = tuple(name for name in manager.agents if name != "receiver") or (
        "sender",
    )
    examples = [
        ex
        for path in config["data"]
        for ex in islice(read(path, senders=senders), limit)
    ]
    previous = (
        json.loads((output / "run.json").read_text())
        if resume and (output / "run.json").exists()
        else None
    )
    if previous:
        # Reusing predictions is valid only for the same model, recipe and protocol.
        for key in RESUME_KEYS:
            if previous["config"].get(key) != config.get(key):
                raise ValueError(f"Cannot resume with a changed {key}")
        if previous.get("limit") != limit:
            raise ValueError("Resume with the same sample limit")
    run = dict(
        config=config,
        setup_ms=setup_ms,
        limit=limit,
        resumed_predictions=len(completed),
    )
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    # A real input satisfies method-specific constraints such as protected-row budgets.
    for _ in range(config.get("warmup", 1) if examples else 0):
        with torch.inference_mode():
            manager.run([examples[0].task])  # warm the batched path that is timed

    batch_rank = config.get("batch_rank", 0)
    batch_world_size = config.get("batch_world_size", 1)
    def owns(kind, index):
        if claim_directory is not None:
            return claim(claim_directory / f"{kind}-{index:08d}")
        return index % batch_world_size == batch_rank
    pending = []

    with prediction_path.open("a") as predictions:
        for example_index, ex in enumerate(examples):
            if not manager.supports_private_evidence and ex.task.inputs.get("contexts"):
                # Assign non-applicable records once across workers as well.
                if owns("not-applicable", example_index) and ex.task.id not in completed:
                    predictions.write(
                        json.dumps(row(ex, "", "not_applicable", runtime=None)) + "\n"
                    )
            else:
                # Preserve the complete sequence when resuming. Worker ownership
                # is based on global batch position, so removing completed rows
                # here would shift batches and make workers overlap.
                pending.append(ex)
        predictions.flush()
        lengths = {}
        for ex in pending:
            lengths[ex.task.id] = sum(
                len(
                    agent.tokenizer.encode(
                        agent.render(manager.prompt(ex.task, name)),
                        add_special_tokens=False,
                    )
                )
                for name, agent in manager.agents.items()
            )

        with (output / "batches.jsonl").open("a") as batch_log:

            def execute(items):
                runtime.start()
                retry = False
                try:
                    with torch.inference_mode():
                        answers = manager.run([ex.task for ex in items])
                except torch.OutOfMemoryError:
                    if len(items) == 1:
                        raise
                    retry = True
                stats = runtime.finish()
                generations = [generation_at(stats, i) for i in range(len(items))] if not retry else []
                batch_id = items[0].task.id
                report = dict(
                    id=batch_id,
                    ids=[ex.task.id for ex in items],
                    size=len(items),
                    status="retry_oom" if retry else "ok",
                    max_new_tokens=manager.max_new_tokens,
                    runtime=stats,
                )
                if retry:
                    batch_log.write(json.dumps(report) + "\n")
                    batch_log.flush()
                    manager.reset()
                    torch.cuda.empty_cache()
                    split = len(items) // 2
                    execute(items[:split])
                    execute(items[split:])
                    return
                for ex, prediction, generation in zip(items, answers, generations, strict=True):
                    predictions.write(
                        json.dumps(
                            row(
                                ex,
                                prediction,
                                runtime=None,
                                batch_id=batch_id,
                                batch_size=len(items),
                                generation=generation,
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                predictions.flush()
                # Log the batch only after its predictions, so resume never counts it twice.
                batch_log.write(json.dumps(report) + "\n")
                batch_log.flush()
                print(
                    json.dumps(
                        dict(
                            batch=batch_id,
                            size=len(items),
                            seconds=stats["e2e_latency_ms"] / 1000,
                            max_new_tokens=manager.max_new_tokens,
                        )
                    ),
                    flush=True,
                )

            generation = manager.max_new_tokens + manager.sender_tokens
            batch_index = 0
            for items in batches(
                pending,
                lengths,
                config.get("batch_size", 16),
                config.get("max_batch_tokens", 32768),
                generation,
            ):
                if owns("batch", batch_index):
                    remaining = [ex for ex in items if ex.task.id not in completed]
                    if remaining:
                        execute(remaining)
                batch_index += 1
    return None if config.get('defer_scoring') else rescore(output)
