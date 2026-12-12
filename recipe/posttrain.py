"""Shared-input post-training launcher. Method-specific steps are hooks supplied by recipe/<method>/posttrain.py.

Hooks:
    receiver_model(config) -> model path used for the token-budget check
    steps(n_train, settings, world) -> (task_steps, total_steps)
    dependencies(config, checkpoint) -> paths that must exist before launch
    check(config, checkpoint, source, pools) -> raise if the inputs are inconsistent
    prepare(config, output, checkpoint, source, args, world, total) -> worker command; may edit config
    resolve_checkpoint(config) -> path, used when initial_checkpoint is 'auto'
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from latentcommbench.config import load_config, save_config


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_budgets(pools, model, settings):
    from transformers import AutoTokenizer
    from latentcommbench.core import Task
    from latentcommbench.core.prompts import fusion
    spec = model if isinstance(model, dict) else {'model': model}
    tokenizer = AutoTokenizer.from_pretrained(spec['model'])
    template_kwargs = spec.get('options', {}).get('chat_template_kwargs', {})
    for rows in pools.values():
        for row in rows:
            if len(tokenizer.encode(row['target']['response'], add_special_tokens=False)) + 1 > settings['answer_tokens']:
                raise ValueError(f'Would truncate supervision: {row["id"]}')
            prompt = fusion(Task(row['id'], row['inputs']), row['metadata']['benchmark'])
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                     add_generation_prompt=True, **template_kwargs)
            if len(tokenizer.encode(rendered, add_special_tokens=False)) > settings['max_input_tokens']:
                raise ValueError(f'Prompt exceeds declared budget: {row["id"]}')


def resolve_best(method, config, name='best.pt'):
    """Select a completed native pretraining run for this model pair and stage."""
    expected = {role: Path(config['agents'][role]['model']).name for role in ('sender', 'receiver')}
    candidates = []
    for summary in Path('outputs/pretraining', method).rglob('summary.json'):
        best = summary.with_name(name)
        saved = summary.parent.parent/'config.yaml'
        if not best.is_file() or not saved.is_file():
            continue
        origin = load_config(saved)
        if method == 'DraftKV' and origin.get('training', {}).get('stage') != 2:
            continue
        agents = origin.get('agents', {})
        if all(Path(agents.get(role, {}).get('model', '')).name == name for role, name in expected.items()):
            candidates.append(best)
    if not candidates:
        raise FileNotFoundError(f'No completed {method} pretraining best checkpoint; run pretraining or pass --checkpoint')
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main(method, *, receiver_model, steps, dependencies, prepare, check=None, resolve_checkpoint=None):
    parser = argparse.ArgumentParser(description=f'{method} shared-input post-training')
    parser.add_argument('--config', type=Path, default=Path(f'recipe/{method}/posttrain.yaml'))
    parser.add_argument('--gpus')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check', action='store_true', help='Two-update smoke test; requires a real pretrained checkpoint')
    args = parser.parse_args()
    config = load_config(args.config)
    gpus = args.gpus or config['runtime']['gpus']
    devices = gpus.split(',')
    if not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        raise ValueError('Specify distinct GPU indices')
    world = len(devices)
    if args.checkpoint:
        # A saved reconstruction baseline describes one particular initial model.
        if str(args.checkpoint) != config['initial_checkpoint']:
            config['training'].pop('initial_validation_file', None)
            config['training']['skip_initial_validation'] = False
        config['initial_checkpoint'] = str(args.checkpoint)
    if config['initial_checkpoint'] == 'auto':
        resolver = resolve_checkpoint or (lambda c: resolve_best(method, c))
        config['initial_checkpoint'] = str(resolver(config))
    checkpoint = Path(config['initial_checkpoint'])
    source = Path(config['shared_data'])
    pools = {s: [json.loads(l) for l in (source / f'{s}.jsonl').open()] for s in ('train', 'validation')}
    if {r['id'] for r in pools['train']} & {r['id'] for r in pools['validation']}:
        raise ValueError('Train/validation overlap')
    settings = config['training']
    batch = settings['effective_batch']
    if batch % (world * settings['micro_batch']):
        raise ValueError('effective_batch must be divisible by GPUs * micro_batch')
    task_steps, total = steps(len(pools['train']), settings, world)
    output = args.output or Path('outputs/finetuning') / method / datetime.now().strftime('shared-native-%Y%m%d-%H%M%S-%f')
    missing = [str(p) for p in dependencies(config, checkpoint) if not Path(p).exists()]
    plan = dict(method=method, gpus=gpus, train_examples=len(pools['train']), validation_examples=len(pools['validation']),
                effective_batch=batch, epochs=settings['epochs'], task_steps=task_steps, total_steps=total,
                answer_tokens=settings['answer_tokens'], output=str(output), initial_checkpoint=str(checkpoint),
                missing_dependencies=missing)
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return plan
    if missing:
        raise FileNotFoundError('Pretraining/draft preparation must finish first: ' + ', '.join(missing))
    if check:
        check(config, checkpoint, source, pools)
    if receiver_model is not None:
        check_budgets(pools, receiver_model(config), settings)
    output.mkdir(parents=True, exist_ok=False)
    save_config(output / 'launch-plan.json', plan | {'data_sha256': {s: digest(source / f'{s}.jsonl') for s in pools}})
    worker = prepare(config, output, checkpoint, source, args, world, total)
    save_config(output / 'config.yaml', config)
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={world}', *worker]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, NCCL_P2P_DISABLE='1', OMP_NUM_THREADS='4',
               PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', PYTORCH_ALLOC_CONF='expandable_segments:True',
               CUBLAS_WORKSPACE_CONFIG=':4096:8')
    print(f'Log: {output}/train.log', flush=True)
    with (output / 'train.log').open('w') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
