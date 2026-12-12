"""Run a recipe or rescore saved predictions without loading any model."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path

from latentcommbench.config import load_config
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latentcommbench.core import Agent
from latentcommbench.data import read
from .metrics import aggregate, score
from .report import UNITS, suite_summary, table_row, write_summary


def load_class(path):
    module, name = path.split(":")
    return getattr(import_module(module), name)


BENCHMARKS = {
    'shared': ('gsm8k', 'math500', 'arc', 'mmlu-redux', 'humaneval', 'mbpp'),
    'private': ('hotpotqa', 'musique', 'qasper'),
}
IN_DOMAIN = {'gsm8k', 'math500', 'arc', 'hotpotqa'}
PAIRS = {'4B-4B': ('4B', '4B'), '4B-1.7B': ('4B', '1.7B'), '1.7B-4B': ('1.7B', '4B'),
         '1.7B-1.7B': ('1.7B', '1.7B')}
ROLES = {
    'single': ('receiver',),
    'sequential': ('planner', 'critic', 'refiner', 'receiver'),
    'fusion': ('sender', 'receiver'),
    'information': ('sender_1', 'sender_2', 'receiver'),
}


def normalize_suite(config):
    """Turn a handwritten ``matrix`` into explicit ``evaluations`` entries."""
    if 'matrix' not in config:
        return config
    if 'evaluations' in config:
        raise ValueError('Use matrix or evaluations, not both')
    config = deepcopy(config)
    config['evaluations'] = expand_matrix(config)
    del config['matrix']
    return config


def workflow_for(matrix, setting):
    # Private evidence uses independent senders feeding one receiver.
    if setting == 'private':
        return 'information'
    return matrix.get('workflow', 'fusion')


def expand_matrix(config):
    """Cross benchmarks, model pairs and seeds declared by one method config."""
    matrix = config['matrix']
    method = config['recipe'].split('.')[1]
    base = deepcopy(config.get('options', {}))
    runs = {}
    for setting in matrix['settings']:
        workflow = workflow_for(matrix, setting)
        pairs = matrix.get('pairs', ('4B-4B',))
        if isinstance(pairs, dict):
            pairs = pairs[setting]
        for pair in pairs:
            custom_models = matrix.get('models', {}).get(pair)
            if custom_models:
                source = target = None
            else:
                source, target = PAIRS[pair]
            for benchmark in BENCHMARKS[setting]:
                for seed in matrix.get('seeds', {}).get(setting, (config.get('seed', 42),)):
                    variants = ((True,) if setting == 'private' and matrix.get('full_context')
                                else (False,) if matrix.get('workflow') == 'single' else (None,))
                    for full in variants:
                        options = dict(base, workflow=workflow, benchmark=benchmark, seed=seed,
                                       temperature=0 if setting == 'private' else .6,
                                       top_p=1 if setting == 'private' else .95)
                        if full is not None:
                            options['full_context'] = full
                        if pair in matrix.get('layers', {}):
                            options.update(matrix['layers'][pair])
                        run = dict(
                            agents=agents_for(source, target, workflow, matrix, pair),
                            options=options, seed=seed,
                            data=[f'data/eval/{benchmark}/test.jsonl'],
                            qa_answer_line=setting == 'private', setting=setting,
                            domain='in-domain' if benchmark in IN_DOMAIN else 'ood',
                            domain_reference='task_adaptation_pool_only; generic instruction domains may overlap')
                        if setting == 'private' and full is None:
                            run['protocol'] = matrix.get('private_protocol', 'private-two-senders-no-question')
                        if matrix.get('checkpoint'):
                            checkpoint_path = matrix.get(
                                'checkpoint_path',
                                'outputs/{method}/{setting}/{pair}/{stage}/best.pt').format(
                                    method=method, setting=setting, pair=pair,
                                    stage=matrix.get('stage', ''))
                            run['checkpoints'] = {matrix['checkpoint']:
                                checkpoint_path}
                        if matrix.get('calibration'):
                            calibration = matrix['calibration']
                            calibration_seed = calibration['seed']
                            if calibration['scope'] == 'model':
                                model = (Path(custom_models['sender']['model']).name
                                         if custom_models else f'Qwen3-{source}')
                                tag = pair if custom_models else source
                                run['calibration'] = f'outputs/{method}/calibration/{tag}-s{calibration_seed}.json'
                                run['calibration_scope'] = dict(model=model, seed=calibration_seed,
                                                               protocol=calibration['protocol'])
                            elif calibration['scope'] == 'benchmark':
                                run['calibration'] = f'outputs/{method}/calibration/{setting}/{pair}/{benchmark}-s{calibration_seed}.json'
                                run['calibration_scope'] = dict(setting=setting, pair=pair,
                                                               benchmark=benchmark, seed=calibration_seed,
                                                               protocol=run.get('protocol'))
                            else:
                                raise ValueError(f'Unknown calibration scope: {calibration}')
                        if setting == 'shared' and matrix.get('shared_protocol'):
                            run['protocol'] = matrix['shared_protocol']
                        name = f'{setting}--{benchmark}--{pair}--s{seed}'
                        runs[name + ('--full-context' if full else '')] = run
    if not runs:
        raise ValueError('matrix expanded to no evaluations')
    return runs


def agents_for(source, target, workflow, matrix, pair=None):
    def agent(size):
        spec = dict(model=f'models/Qwen3-{size}', device='cuda:0', dtype='bfloat16',
                    options={'chat_template_kwargs': {'enable_thinking': False}})
        if matrix.get('agent_class'):
            spec['class'] = matrix['agent_class']
        return spec

    custom = matrix.get('models', {}).get(pair) if pair is not None else None
    if custom:
        if set(custom) != {'sender', 'receiver'}:
            raise ValueError(f'{pair}: custom model pair requires sender and receiver specs')
        source_agent, target_agent = (deepcopy(custom[name]) for name in ('sender', 'receiver'))
        for spec in (source_agent, target_agent):
            spec.setdefault('device', 'cuda:0')
            spec.setdefault('dtype', 'bfloat16')
            spec.setdefault('options', {})
            if matrix.get('agent_class'):
                spec.setdefault('class', matrix['agent_class'])
    else:
        source_agent, target_agent = agent(source), agent(source) if source == target else agent(target)
    # The single baseline stays one role; its private workflow only changes the prompt.
    names = ROLES['single'] if matrix.get('workflow') == 'single' else ROLES[workflow]
    roles = {name: target_agent if name == 'receiver' else source_agent for name in names}
    if matrix.get('receiver_class'):
        roles['receiver'] = deepcopy(roles['receiver'])
        roles['receiver']['class'] = matrix['receiver_class']
        roles['receiver']['options'] = roles['receiver']['options'] | matrix.get('receiver_options', {})
    return roles


def evaluation_runs(config):
    """Expand a method suite into named, independent evaluation configurations.

    Top-level fields are shared defaults. Each ``evaluations`` entry replaces
    entire top-level fields, including ``agents`` and ``options``. This keeps
    different role sets and prompt protocols from leaking into one another.
    A ``matrix`` block is expanded first; it is the handwritten form of the
    benchmark, model-pair and seed grid. Names are single directory components
    beneath the requested output path. A normal single-run configuration
    returns an empty-name entry unchanged.
    """
    config = normalize_suite(config)
    if 'evaluations' not in config:
        return {'': deepcopy(config)}
    entries = config['evaluations']
    if not isinstance(entries, dict) or not entries:
        raise ValueError('evaluations must be a nonempty mapping of run names to settings')
    defaults = {k: v for k, v in config.items() if k != 'evaluations'}
    runs = {}
    for name, overrides in entries.items():
        if (not isinstance(name, str) or not name or name in ('.', '..')
                or '/' in name or '\\' in name):
            raise ValueError(f'Invalid evaluation name: {name!r}')
        if not isinstance(overrides, dict) or 'evaluations' in overrides:
            raise ValueError(f'{name}: expected settings, not a nested suite')
        run = deepcopy(defaults | overrides)
        if not all(run.get(key) for key in ('recipe', 'agents', 'data')):
            raise ValueError(f'{name}: recipe, agents and data are required')
        runs[name] = run
    return runs


def build(config, observer=None):
    """Construct frozen models, role-local agents and a configured recipe.
    
    Args:
        config (dict): Requires ``recipe`` (module:Class) and ordered ``agents``.
            Optional options, calibration, checkpoints and allow_untrained customize
            the manager. Agent specs accept model, device, dtype, class and options.
        observer (Callable | None): Optional callable shared by all agents and the manager.
    
    Returns:
        result (Manager): Initialized recipe with bridges in evaluation mode.
    
    Model instances are shared by identical (model path, device, dtype) tuples;
    caches remain agent-local. Tokenizers are shared per model path and left-padded.
    Only Qwen2/Qwen3/Llama dense decoder families are accepted by this loader.
    Learnable bridges require a checkpoint unless allow_untrained is explicitly
    set for training construction or diagnostics. Checkpoint keys must match link
    names, and each loaded file must contain a ``bridge`` state dictionary."""
    calibration = None
    if 'calibration' in config:
        calibration = json.loads(Path(config['calibration']).read_text())
        if ('calibration_scope' in config and
                calibration.get('calibration_scope') != config['calibration_scope']):
            raise ValueError('Calibration must match the evaluation setting, model pair, benchmark and seed')
    models, tokenizers, agents = {}, {}, {}
    for name, spec in config["agents"].items():
        key = (
            spec["model"],
            spec.get("device", "cuda:0"),
            spec.get("dtype", "bfloat16"),
        )
        if key not in models:
            model = AutoModelForCausalLM.from_pretrained(
                key[0], dtype=getattr(torch, key[2]), attn_implementation="sdpa"
            ).to(key[1])
            if model.config.model_type not in ("qwen3", "qwen2", "llama"):
                raise ValueError(
                    "Current dense-decoder execution and FLOPs cover Qwen3, Qwen2 and Llama"
                )
            models[key] = model
        if key[0] not in tokenizers:
            tokenizers[key[0]] = AutoTokenizer.from_pretrained(key[0])
            tokenizers[key[0]].padding_side = "left"
            if tokenizers[key[0]].pad_token_id is None:
                tokenizers[key[0]].pad_token = tokenizers[key[0]].eos_token
        cls = load_class(spec["class"]) if "class" in spec else Agent
        agents[name] = cls(
            models[key], tokenizers[key[0]], name, observer, **spec.get("options", {})
        )
    options = config.get("options", {}).copy()
    if calibration is not None:
        options['selected'] = calibration['selected']
    manager = load_class(config["recipe"])(agents, observer=observer, **options)
    for name, bridge in manager.bridges.items():
        if name in config.get("checkpoints", {}):
            state = torch.load(
                config["checkpoints"][name],
                map_location="cpu",
                weights_only=True,
            )
            bridge.load_state_dict(state["bridge"])
        elif any(p.requires_grad for p in bridge.parameters()) and not config.get(
            "allow_untrained", False
        ):
            raise ValueError(
                f"{name} needs a checkpoint; allow_untrained is for explicit smoke runs"
            )
        bridge.eval()
    return manager


def evaluate(config, output, *, limit=None, resume=False):
    """Evaluate a config (or an expanded suite) with the batch runner.
    
    Args:
        config (dict): Model/recipe configuration and normalized JSONL data paths.
        output (str | Path): Destination for run, prediction, score and summary files.
        limit (int | None): Maximum examples per data file, for diagnostics only.
        resume (bool): Continue saved work, skipping batches already logged.
    
    Evaluation enters inference_mode around model work. Parameter selection must
    be complete before execution. Unsupported private-evidence tasks are marked
    not_applicable, rather than being scored as ordinary failures."""
    config = normalize_suite(config)
    if 'evaluations' in config:
        runs = evaluation_runs(config)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=resume)
        results = {}
        for name, settings in runs.items():
            destination = output / name
            print(f'evaluation: {name}', flush=True)
            results[name] = evaluate(
                settings, destination, limit=limit,
                resume=resume and destination.exists(),
            )
        return suite_summary(output, results, runs)
    from .batch import evaluate as evaluate_batch

    return evaluate_batch(config, output, limit=limit, resume=resume)


def settle(batches, gpus):
    """One settlement from the batch log: wall time per example, scaled by GPU count and batch size.

    A batch of size B on G GPUs costs ``elapsed * G / B`` GPU-milliseconds per example.
    Percentiles are over examples, so a batch contributes its per-example cost B times.
    OOM retries are excluded; their time is not part of a completed example."""
    done = [b for b in batches if b["status"] == "ok" and b["runtime"] is not None]
    per_example = [b["runtime"]["e2e_latency_ms"] * gpus / b["size"] for b in done for _ in b["ids"]]
    times = torch.tensor(per_example, dtype=torch.float64)
    elapsed = sum(b["runtime"]["e2e_latency_ms"] for b in done)
    return dict(
        gpus=gpus,
        examples=len(per_example),
        batches=len(done),
        mean_batch_size=mean(b["size"] for b in done),
        mean_latency_ms=times.mean().item(),
        p50_latency_ms=times.quantile(0.5).item(),
        p95_latency_ms=times.quantile(0.95).item(),
        examples_per_second=len(per_example) * 1000 / elapsed,
        gpu_seconds=elapsed * gpus / 1000,
        mean_communication_bytes=sum(b["runtime"]["communication_total_bytes"] for b in done) / len(per_example),
        mean_flops_estimate=sum(b["runtime"]["flops_estimate"] for b in done) / len(per_example),
        oom_retries=sum(b["status"] == "retry_oom" for b in batches),
        source="batch_log",
    )


def rescore(output, *, score_workers=8, scored_rows=None):
    """Recompute task scores and summaries from saved predictions.
    
    Args:
        output (str | Path): Directory containing run.json and predictions.jsonl.
    
    Returns:
        result (dict): Task, generation, runtime and optional batch-throughput summaries.
    
    Reads the original dataset paths in run.json; they must remain available.
    Does not load a language model or change raw predictions. Code benchmarks
    still invoke the sandboxed EvalPlus checker. Truncated outputs are scored as-is."""
    output = Path(output)
    run = json.loads((output / "run.json").read_text())
    with (output / "predictions.jsonl").open() as f:
        predictions = {r["id"]: r for r in map(json.loads, f)}
    rows, pending = [], []
    saved = {r['id']: r for r in scored_rows} if scored_rows is not None else None
    if saved is not None and (len(saved) != len(scored_rows) or set(saved) != set(predictions)):
        raise ValueError('Saved scores must cover every prediction exactly once')
    for path in run["config"]["data"]:
        for example in read(path):
            if example.task.id not in predictions:
                continue
            prediction = predictions[example.task.id]
            status = prediction["status"]
            metrics = {}
            if saved is not None:
                previous = saved[example.task.id]
                if previous['status'] != status or previous['benchmark'] != example.metadata['benchmark']:
                    raise ValueError('Saved score does not match prediction')
                metrics = previous['metrics']
            elif status == 'ok':
                if example.metadata['benchmark'] in ('humaneval', 'mbpp'):
                    pending.append((len(rows), example, prediction['prediction']))
                else:
                    metrics = score(example, prediction['prediction'],
                                    qa_answer_line=run['config'].get('qa_answer_line', False))
            rows.append(
                dict(
                    id=example.task.id,
                    **example.metadata,
                    status=status,
                    metrics=metrics,
                )
            )
    if pending:
        # Each task launches an independent bubblewrap/Python process. Threads
        # only supervise them, avoiding heavyweight model imports per CPU worker.
        print(json.dumps(dict(scoring=str(output), completed=0, total=len(pending), workers=score_workers)), flush=True)
        with ThreadPoolExecutor(max_workers=score_workers) as pool:
            futures = {pool.submit(score, example, prediction): index for index, example, prediction in pending}
            for completed, future in enumerate(as_completed(futures), 1):
                rows[futures[future]]['metrics'] = future.result()
                if completed % 16 == 0 or completed == len(pending):
                    print(json.dumps(dict(scoring=str(output), completed=completed, total=len(pending))), flush=True)
    temporary = output / 'scores.jsonl.tmp'
    with temporary.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    temporary.replace(output / 'scores.jsonl')
    summary = dict(
        tasks=aggregate(rows),
        not_applicable=sum(r["status"] == "not_applicable" for r in rows),
    )
    generations = [e for r in predictions.values() for e in r.get("generation", [])]
    if generations:
        receivers = [e for e in generations if e["agent"] == "receiver"]
        limits = sum(e["finish_reason"] == "length" for e in receivers)
        summary["generation"] = dict(
            receiver_samples=len(receivers), receiver_length_limit=limits,
            receiver_eos=sum(e["finish_reason"] == "eos" for e in receivers),
            max_receiver_tokens=max((e["tokens"] for e in receivers), default=0),
            sender_length_limit=sum(e["agent"] != "receiver" and e["finish_reason"] == "length" for e in generations),
        )
    gpus = len({spec.get("device", "cuda:0") for spec in run["config"]["agents"].values()})
    if (output / "batches.jsonl").exists():
        with (output / "batches.jsonl").open() as f:
            batches = [b for b in map(json.loads, f) if "runtime" in b]
        # Older runs logged a batch before its predictions; after an interrupted resume keep only the last ok copy.
        seen, kept = set(), []
        for b in reversed(batches):
            if b["status"] == "ok":
                if seen & set(b["ids"]):
                    continue
                seen |= set(b["ids"])
            kept.append(b)
        batches = kept[::-1]
        if any(b["status"] == "ok" for b in batches):
            summary["runtime"] = settle(batches, gpus)
    else:  # historical serial-path outputs
        rows = [dict(status="ok", size=1, ids=[r["id"]], runtime=r["runtime"])
                for r in predictions.values() if r.get("runtime") and r.get("status") == "ok"]
        if rows:
            summary["runtime"] = settle(rows, gpus)
    return write_summary(output, dict(table=table_row(run['config'], [summary]), units=UNITS, **summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--limit", type=int)
    run.add_argument("--batch-size", type=int)
    run.add_argument("--max-batch-tokens", type=int)
    run.add_argument("--resume", action="store_true")
    score_parser = sub.add_parser("score")
    score_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        config = normalize_suite(load_config(args.config))
        overrides = {
            key: getattr(args, key)
            for key in ("batch_size", "max_batch_tokens")
            if getattr(args, key) is not None
        }
        config.update(overrides)
        if 'evaluations' in config:
            config['evaluations'] = {
                name: settings | overrides
                for name, settings in evaluation_runs(config).items()
            }
        evaluate(config, args.output, limit=args.limit, resume=args.resume)
    else:
        print(json.dumps(rescore(args.output), indent=2))


if __name__ == "__main__":
    main()
