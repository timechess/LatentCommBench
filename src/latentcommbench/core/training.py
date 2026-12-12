"""Training infrastructure no command-line entry point; recipes call it."""

import json
import math
import os
import random
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from latentcommbench.data import read
from latentcommbench.eval.metrics import score
from latentcommbench.eval.runner import build

from .agent import Agent
from .cost import Cost


def prepare_batch(manager, examples):
    manager.reset()
    for agent in manager.agents.values():
        agent.batched = True
    return [ex.task for ex in examples]


def encode_target(tokenizer, text, budget):
    """Encode a complete supervised response and EOS; never truncate labels."""
    ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(ids) > budget:
        raise ValueError(f'Target has {len(ids)} tokens, over answer_tokens={budget}')
    return ids


def answer_loss(manager, examples, settings):
    """Teacher-force reference answers through the bridged receiver.
    
    The recipe's ``prefill`` installs a cache and returns a one-token prompt suffix.
    Reference text comes from target.response or target.answers[0]; EOS is appended
    and over-budget targets are rejected. Right padding uses ignore_index=-100.
    Loss is averaged over valid tokens per example, then over examples, so long
    answers do not receive a larger example weight. Requires autograd through the
    receiver's frozen layers to the installed bridge output."""
    suffix = manager.prefill(prepare_batch(manager, examples))
    receiver = manager.agents['receiver']
    answers = []
    for ex in examples:
        text = ex.target.get('response')
        if text is None:
            text = ex.target['answers'][0]
        ids = encode_target(receiver.tokenizer, text, settings['answer_tokens'])
        answers.append(ids)
    width = max(map(len, answers))
    labels = torch.tensor([ids + [-100] * (width - len(ids)) for ids in answers],
                          device=receiver.device)
    receiver.emit('supervision', purpose='answer', tokens=int((labels != -100).sum()))
    inputs = torch.cat((suffix, labels[:, :-1].masked_fill(
        labels[:, :-1] == -100, receiver.tokenizer.pad_token_id)), dim=1)
    receiver.input_mask = torch.cat(
        (torch.ones_like(suffix, dtype=torch.bool), labels[:, :-1] != -100), dim=1)
    out = receiver.step(input_ids=inputs, logits_to_keep=0, phase='training')
    per_token = F.cross_entropy(out.logits.float().transpose(1, 2), labels, reduction='none')
    return {'total': (per_token.sum(-1) / (labels != -100).sum(-1)).mean()}


class TrainingMixin:
    """Optional recipe contract for the shared single-bridge training loop.
    
    ``training_bridge`` names the optimized bridge (default ``fuse``).
    ``training_monitor`` provides the secondary loss used to break selection ties.
    Default answer CE requires ``prefill(tasks)`` to install differentiable receiver
    state and return one reserved final prompt token per row. Reconstruction
    methods override ``training_loss``. All losses must return scalar tensors with
    ``total`` as the optimization objective; other keys are diagnostic components."""

    training_bridge = 'fuse'
    training_monitor = 'total'

    def training_loss(self, examples, settings):
        """Compute a differentiable scalar loss dictionary for one micro-batch.
        
        Args:
            examples (list[Example]): Inputs plus supervision, never just Tasks.
            settings (dict): Training configuration.
        
        Returns:
            result (dict): Scalar tensors including ``total``. The default delegates to
                teacher-forced answer CE; subclasses may replace the entire objective."""
        return answer_loss(self, examples, settings)

    def training_step(self, step, settings):
        """Optional method-specific schedule, before the optimizer update."""
        pass

    def training_setup(self, train, validation):
        """Optional split-level setup before micro-batching or distributed sharding."""
        pass

    def training_selection(self, settings):
        """Choose the validation metric and optimization direction.
        
        Returns:
            result (tuple): (metric_name, mode), where mode is ``min`` or ``max``.
                The default maximizes F1 and minimizes other metrics.
        
        The chosen key must exist in the aggregate validation output. Reconstruction
        methods normally select their reconstruction component, not generation F1."""
        metric = settings.get('selection_metric', self.training_monitor)
        return metric, 'max' if metric == 'f1' else 'min'

    def training_parameter_groups(self, settings):
        return self.bridges[self.training_bridge].parameters()

    def training_eligible(self, metrics, initial, settings):
        return True

    def training_metrics(self, groups, by_dataset, settings):
        """Probe short generations for collapse and QA F1; enrich per-source metrics."""
        repeated = count = 0
        budget = self.max_new_tokens
        self.max_new_tokens = 128
        try:
            for name, group in groups.items():
                probes = group[:settings['generation_samples']]
                scores = []
                for offset in range(0, len(probes), settings['micro_batch']):
                    batch = probes[offset:offset + settings['micro_batch']]
                    texts = self.run([ex.task for ex in batch])
                    for ex, text in zip(batch, texts):
                        tokens = self.agents['receiver'].tokenizer.encode(text, add_special_tokens=False)
                        repeated += len(tokens) >= 8 and Counter(tokens).most_common(1)[0][1] / len(tokens) > .5
                        count += 1
                        if name in ('hotpotqa', 'musique', 'qasper'):
                            scores.append(score(ex, text, qa_answer_line=self.workflow == 'information')['f1'])
                if scores:
                    by_dataset[name]['f1'] = sum(scores) / len(scores)
                    by_dataset[name]['generation_count'] = len(scores)
        finally:
            self.max_new_tokens = budget
        metrics = {'repetition_rate': repeated / count if count else 0}
        if all('f1' in values for values in by_dataset.values()):
            metrics['f1'] = sum(v['f1'] for v in by_dataset.values()) / len(groups)
        return metrics


class TrainingAgent(Agent):
    def __init__(self, *args, max_input_tokens, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_input_tokens = max_input_tokens

    def encode(self, text):
        """Training input processing: retain the trailing tokens and matching padding mask."""
        ids = super().encode(text)[:, -self.max_input_tokens :]
        if self.input_mask is not None:
            self.input_mask = self.input_mask[:, -self.max_input_tokens :]
        return ids


def split_examples(examples, fraction, seed):
    """Data preparation: split groups reproducibly into training and validation sets."""
    # Keep questions about the same QASPER paper on the same side of the split.
    group = lambda ex: ex.metadata.get("paper_id", ex.task.id)
    groups = sorted({group(ex) for ex in examples})
    random.Random(seed).shuffle(groups)
    held_out = set(groups[: max(1, round(len(groups) * fraction))])
    return (
        [ex for ex in examples if group(ex) not in held_out],
        [ex for ex in examples if group(ex) in held_out],
    )


def learning_rate_scale(step, settings):
    """Training schedule: compute the learning-rate multiplier for this step."""
    warmup, total = settings["warmup_steps"], settings["max_steps"]
    if step < warmup:
        start = settings.get("warmup_start", 0.0)
        return start + (1 - start) * (step + 1) / warmup
    progress = min(1, (step - warmup) / max(1, total - warmup))
    if settings["schedule"] == "cosine":
        floor = settings.get("min_lr_ratio", 0.01)
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
    if settings["schedule"] == "constant":
        return 1.0
    return 1 - progress


def validate(manager, bridge, examples, settings):
    """Shard losses across ranks; preserve source weighting and run probes once."""
    bridge.eval()
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    started = perf_counter()
    groups = defaultdict(list)
    for ex in examples:
        groups[ex.metadata.get("benchmark", "all")].append(ex)
    device = next(bridge.parameters()).device
    # Fixed query samples and generation RNG, without changing training RNG state.
    with torch.random.fork_rng(
        devices=[device.index or 0] if device.type == "cuda" else []
    ):
        torch.manual_seed(settings["validation_seed"])
        with torch.no_grad():
            local_sums = {}
            for name, group in groups.items():
                shard = group[rank::world_size]
                sums = Counter()
                print(f'[rank {rank}] validation {name}: 0/{len(shard)}', flush=True)
                for offset in range(0, len(shard), settings["micro_batch"]):
                    batch = shard[offset : offset + settings["micro_batch"]]
                    values = manager.training_loss(batch, settings)
                    sums.update({k: v.item() * len(batch) for k, v in values.items()})
                    manager.reset()
                    done = offset + len(batch)
                    if done % (8 * settings['micro_batch']) == 0 or done == len(shard):
                        print(f'[rank {rank}] validation {name}: {done}/{len(shard)} '
                              f'elapsed={perf_counter() - started:.1f}s', flush=True)
                local_sums[name] = sums
            gathered = [None] * world_size
            if world_size > 1:
                dist.all_gather_object(gathered, local_sums)
            else:
                gathered[0] = local_sums
            by_dataset = {}
            for name, group in groups.items():
                sums = Counter()
                for values in gathered:
                    sums.update(values[name])
                by_dataset[name] = {k: v / len(group) for k, v in sums.items()}
            # Each source has equal weight in validation, independent of sampling.
            metrics = {k: sum(v[k] for v in by_dataset.values()) / len(groups)
                       for k in next(iter(by_dataset.values()))}
            if not all(math.isfinite(v) for v in metrics.values()):
                raise FloatingPointError("Non-finite validation loss")
            probes = [None]
            if rank == 0:
                print('[rank 0] validation loss complete; running probes', flush=True)
                probes[0] = manager.training_metrics(groups, by_dataset, settings)
            if world_size > 1:
                dist.broadcast_object_list(probes, src=0)
            metrics.update(probes[0])
            metrics["by_dataset"] = by_dataset
    manager.reset()
    bridge.train()
    return metrics


def save_best(path, bridge, config, step, metrics, optimizer=None):
    """Save bridge weights, validation metrics, and optional optimizer state."""
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "bridge": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
            "config": config,
            "step": step,
            "validation": metrics,
            **({'optimizer_state_dict': optimizer.state_dict()} if optimizer is not None else {}),
        },
        temporary,
    )
    temporary.replace(path)


class TrainingLoss(torch.nn.Module):
    """Expose recipe losses to DDP while registering only the trainable bridge."""

    def __init__(self, manager, settings):
        super().__init__()
        self.manager, self.settings = manager, settings
        self.bridge = manager.bridges[manager.training_bridge]

    def forward(self, examples):
        return self.manager.training_loss(examples, self.settings)


def _write_scalars(writer, metrics, step, prefix=""):
    for name, value in metrics.items():
        tag = f"{prefix}/{name}" if prefix else name
        if isinstance(value, dict):
            _write_scalars(writer, value, step, tag)
        elif isinstance(value, (int, float)):
            writer.add_scalar(tag, value, step)


def run(config, output, *, check=False):
    """Train one bridge with gradient accumulation, validation and checkpointing.
    
    Args:
        config (dict): Recipe/agent construction, training_data, optional
            validation_data, seed, and a complete ``training`` settings mapping.
        output (str | Path): Run directory. Use a new directory for independent runs.
        check (bool): Run a two-update small-batch check with reduced
            validation. Writes diagnostics but not best/final inference checkpoints.
    
    Returns:
        result (dict): Final status, steps, selected checkpoint metrics and validation history.
    
    Reads WORLD_SIZE/RANK/LOCAL_RANK for torchrun; DDP registers only the selected
    bridge. Validation runs on rank zero, then broadcasts aggregate metrics.
    Effective batch must divide world size; micro-batches accumulate to that total.
    Only rank zero writes metrics.jsonl, TensorBoard, best.pt, final.pt and summary.
    
    Base parameters stay frozen, but receiver computation after bridge installation
    must retain autograd. This entry point replaces configured Agent classes with
    TrainingAgent (preserving options); specialized Agent subclasses need a custom
    training integration. Checkpoint loading initializes bridge weights, not AdamW
    state. Each stage starts a fresh optimizer and uses its declared update budget."""
    invocation_started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = config["training"].copy()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    cuda = any(spec.get("device", "cuda:0").startswith("cuda")
               for spec in config["agents"].values())
    if world_size > 1:
        if cuda:
            torch.cuda.set_device(local_rank)
        # Autoregressive validation can leave faster ranks waiting well over ten minutes.
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=1))
    torch.manual_seed(config["seed"])
    examples = list(read(config["training_data"]))
    assert all(ex.metadata["split"] == "train" for ex in examples)
    if "validation_data" in config:
        train, validation = examples, list(read(config["validation_data"]))
        assert all(ex.metadata["split"] == "validation" for ex in validation)
        group = lambda ex: ex.metadata.get("paper_id", ex.metadata.get("source_id", ex.task.id))
        assert {group(ex) for ex in train}.isdisjoint(group(ex) for ex in validation)
        for split, derived in (('training', train), ('validation', validation)):
            if source := settings.get(f'source_{split}_data'):
                expected = {ex.task.id for ex in read(source)}
                if {ex.task.id for ex in derived} != expected:
                    raise ValueError(f'{split} traces must cover exactly the common source IDs')
    else:
        train, validation = split_examples(
            examples, settings["validation_fraction"], settings["validation_seed"]
        )
    # Mixed batches need each source's answer format, including validation probes.
    for example in train + validation:
        example.task.inputs['benchmark'] = example.metadata.get('benchmark')
    setup_train, setup_validation = train, validation
    replay, replay_validation = [], []
    if settings.get('replay_every'):
        replay = list(read(settings['replay_training_data']))
        replay_validation = list(read(settings['replay_validation_data']))
        if any(ex.metadata.get('benchmark') != 'openhermes' or ex.metadata.get('split') != split
               for split, pool in (('train', replay), ('validation', replay_validation)) for ex in pool):
            raise ValueError('Replay must use the common OpenHermes train/validation splits')
        source_id = lambda ex: ex.metadata.get('source_id', ex.task.id)
        if {source_id(ex) for ex in replay} & {source_id(ex) for ex in replay_validation + validation}:
            raise ValueError('Reconstruction replay overlaps held-out validation')
    if check:
        train = train[:settings['micro_batch'] * world_size]
        validation = validation[:2]
        replay_validation = replay_validation[:2]
        settings.update(
            max_steps=2,
            effective_batch=settings["micro_batch"] * world_size,
            eval_every=1,
            generation_samples=0,
        )
        if replay:
            settings['replay_every'] = 2
    if settings["effective_batch"] % world_size:
        raise ValueError("effective_batch must be divisible by WORLD_SIZE")
    if rank == 0:
        (output / "split.json").write_text(json.dumps({
            "train": [ex.task.id for ex in train],
            "validation": [ex.task.id for ex in validation],
            "replay_train": [ex.task.id for ex in replay],
            "replay_validation": [ex.task.id for ex in replay_validation],
        }, indent=2) + "\n")
    build_config = dict(
        config,
        allow_untrained=True,
        agents={
            name: dict(
                spec,
                **{"class": "latentcommbench.core.training:TrainingAgent"},
                options={**spec.get("options", {}), "max_input_tokens": settings["max_input_tokens"]},
            )
            for name, spec in config["agents"].items()
        },
    )
    if world_size > 1 and cuda:
        for spec in build_config["agents"].values():
            spec["device"] = f"cuda:{local_rank}"
    cost = Cost([s.get('device', 'cuda:0') for s in build_config['agents'].values()], started=invocation_started)
    cost_metadata = dict(config=config, rank=rank,
                         world_size=world_size, preflight=check, dependencies=config.get('cost_dependencies', []))
    try:
        manager = build(build_config)
    except Exception:
        cost.save(output / f'cost-rank{rank}.jsonl', status='setup_failed', metadata=cost_metadata)
        raise
    manager.observer = cost
    for agent in manager.agents.values():
        agent.observer = cost
    manager.training_setup(setup_train, setup_validation)
    bridge = manager.bridges[manager.training_bridge]
    device = next(bridge.parameters()).device
    loss_model = TrainingLoss(manager, settings)
    if world_size > 1:
        print(f'[rank {rank}] initializing DDP', flush=True)
        loss_model = DistributedDataParallel(
            loss_model, device_ids=[local_rank] if cuda else None,
            gradient_as_bucket_view=True, forward_sync_buffers=False,
        )
        if cuda:
            torch.cuda.synchronize(device)
        print(f'[rank {rank}] DDP ready', flush=True)
    # Replicas start with identical weights but use independent dropout/gate draws.
    torch.manual_seed(config["seed"] + rank)
    parameters = list(bridge.parameters())
    optimizer = torch.optim.AdamW(
        manager.training_parameter_groups(settings), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    for group in optimizer.param_groups:
        group['initial_lr'] = group['lr']
    selection, mode = manager.training_selection(settings)
    monitor = manager.training_monitor
    if check and mode == "max":
        selection, mode = monitor, "min"
    sign = -1 if mode == "max" else 1
    objective = lambda metrics: sign * metrics[selection]
    started = perf_counter()
    rng = random.Random(config["seed"])
    pool_generators = {name: torch.Generator().manual_seed(config['seed'] + i)
                       for i, name in enumerate(('primary', 'reconstruction'))}
    pending = {'primary': [], 'reconstruction': []}
    history = []
    writer = SummaryWriter(log_dir=str(output / "tensorboard"), flush_secs=30) if rank == 0 else None
    log = (output / "metrics.jsonl").open("a") if rank == 0 else None

    def record(row):
        """Logging only: record metrics and elapsed time without computing losses or updates."""
        if rank != 0:
            return
        row["seconds"] = perf_counter() - started
        log.write(json.dumps(row) + "\n")
        log.flush()
        _write_scalars(writer, {k: v for k, v in row.items() if k != "step"}, row["step"])
        if "validation" in row:
            writer.flush()
        print(json.dumps(row), flush=True)

    def validation_metrics():
        cost.enter('validation')
        settings['reconstruction_replay'] = False
        metrics = validate(manager, bridge, validation, dict(settings, validating=True))
        if replay_validation:
            cost.enter('validation/reconstruction')
            replay_settings = dict(settings, reconstruction_replay=True, generation_samples=0, validating=True)
            metrics['replay_validation'] = validate(manager, bridge, replay_validation, replay_settings)
        bridge.train()
        return metrics

    cost_status = 'failed'
    primary_examples_seen = replay_examples_seen = 0
    try:
        if settings.get('skip_initial_validation'):
            baseline = settings.get('initial_validation_file')
            initial = json.loads(Path(baseline).read_text()) if baseline else {}
            if settings.get('official_stage3') and 'replay_validation' not in initial:
                raise ValueError('Skipping Stage3 initial validation requires a saved reconstruction baseline')
            bridge.train()
            record({"step": 0, "initial_validation_skipped": True,
                    "initial_validation_file": baseline})
        else:
            initial = validation_metrics()
            record({"step": 0, "validation": initial})
        best_step = 0
        best = objective(initial) if initial and not settings.get('skip_initial_validation') else float('inf')
        best_loss = initial[monitor] if initial and not settings.get('skip_initial_validation') else float('inf')
        if settings.get('select_trained_only') or settings.get('skip_initial_validation'):
            best, best_loss = float('inf'), float('inf')
        if not check and rank == 0 and not settings.get('select_trained_only') and not settings.get('skip_initial_validation'):
            save_best(output / "best.pt", bridge, config, 0, initial)
        for step in range(1, settings["max_steps"] + 1):
            update_started = perf_counter()
            reconstruct = bool(replay) and step % settings['replay_every'] == 0
            pool_name = 'reconstruction' if reconstruct else 'primary'
            settings['reconstruction_replay'] = reconstruct
            while len(pending[pool_name]) < settings["effective_batch"]:
                order = list(replay if reconstruct else train)
                if settings.get('official_stage3'):
                    order = [order[i] for i in torch.randperm(len(order), generator=pool_generators[pool_name]).tolist()]
                else:
                    rng.shuffle(order)
                pending[pool_name].extend(order)
            group, pending[pool_name] = (
                pending[pool_name][: settings["effective_batch"]],
                pending[pool_name][settings["effective_batch"] :],
            )
            cost.enter(f'train/{pool_name}')
            if not settings.get('official_stage3'):
                group.sort(key=lambda ex: len(str(ex.task.inputs)))
            # Striding balances lengths across ranks without changing the global sample batch.
            group = group[rank::world_size]
            optimizer.zero_grad(set_to_none=True)
            manager.training_step(step - 1, settings)
            lr = settings["lr"] * learning_rate_scale(step - 1, settings)
            for g in optimizer.param_groups:
                g["lr"] = g['initial_lr'] * learning_rate_scale(step - 1, settings)
            sums = Counter()
            for offset in range(0, len(group), settings["micro_batch"]):
                batch = group[offset : offset + settings["micro_batch"]]
                cost.examples(pool_name, len(batch))
                accumulate = world_size > 1 and offset + len(batch) < len(group)
                with loss_model.no_sync() if accumulate else nullcontext():
                    values = loss_model(batch)
                    loss = values["total"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss at step {step}')
                    (loss * len(batch) / len(group)).backward()
                sums.update(
                    {k: v.item() * len(batch) / len(group) for k, v in values.items()}
                )
                manager.reset()
                del values, loss
            norm = torch.nn.utils.clip_grad_norm_(
                parameters, settings["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            if reconstruct:
                replay_examples_seen += settings['effective_batch']
            else:
                primary_examples_seen += settings['effective_batch']
            if world_size > 1:
                totals = torch.tensor(list(sums.values()), device=device, dtype=torch.float64)
                dist.all_reduce(totals)
                sums = dict(zip(sums, (totals / world_size).tolist()))
            if cuda:
                torch.cuda.synchronize(device)
            row = {
                "step": step,
                "data_pool": pool_name,
                "epoch": primary_examples_seen / len(train),
                "primary_examples_seen": primary_examples_seen,
                "replay_examples_seen": replay_examples_seen,
                "train": dict(sums),
                "lr": lr,
                "parameter_group_lrs": {str(i): g['lr'] for i, g in enumerate(optimizer.param_groups)},
                "grad_norm": norm.item(),
                "effective_batch": settings["effective_batch"],
                "world_size": world_size,
                "local_batch": len(group),
                "micro_batch": settings["micro_batch"],
                "update_seconds": perf_counter() - update_started,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            }
            due = step % settings['eval_every'] == 0
            if settings.get('eval_every_primary') and not check:
                primary_updates = primary_examples_seen // settings['effective_batch']
                after_replay = not replay or primary_updates % (settings['replay_every'] - 1) != 0 or reconstruct
                due = primary_updates % settings['eval_every_primary'] == 0 and after_replay
            if due or step == settings["max_steps"]:
                metrics = validation_metrics()
                row["validation"] = metrics
                value = objective(metrics)
                eligible = manager.training_eligible(metrics, initial, settings)
                row['selection_eligible'] = eligible
                if eligible and (value, metrics[monitor]) < (best, best_loss):
                    best, best_loss, best_step = value, metrics[monitor], step
                    if not check and rank == 0:
                        save_best(output / "best.pt", bridge, config, step, metrics,
                                  optimizer if settings.get('save_optimizer') else None)
                if not check and rank == 0 and settings.get('save_optimizer'):
                    save_best(output / 'last.pt', bridge, config, step, metrics, optimizer)
                history.append(dict(step=step, **metrics))
                row.update(best_step=best_step, best_validation=sign * best if math.isfinite(best) else None)
            record(row)
        summary = {
            "status": "budget_exhausted",
            "steps": step,
            "epochs": primary_examples_seen / len(train),
            "primary_examples_seen": primary_examples_seen,
            "replay_examples_seen": replay_examples_seen,
            "best_step": best_step,
            "best_validation": sign * best if math.isfinite(best) else None,
            "selection_metric": selection,
            "world_size": world_size,
            "initial_validation": initial,
            "validation_history": history,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "seconds": perf_counter() - started,
        }
        if rank == 0:
            save_best(output / "final.pt", bridge, config, step, metrics,
                      optimizer if settings.get('save_optimizer') and not check else None)
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary), flush=True)
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        cost_status = 'complete'
        return summary
    finally:
        cost.save(output / f'cost-rank{rank}.jsonl', status=cost_status, metadata=cost_metadata)
        if rank == 0:
            writer.close()
            log.close()
