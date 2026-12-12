"""Shared experiment configuration and deterministic ARC-C sample selection."""
import argparse
import json
from pathlib import Path
import random

from recipe.diagnostics.parallel import partition
from latentcommbench.config import load_config
from latentcommbench.data import read
from latentcommbench.eval.runner import evaluation_runs


def parser(description, *, samples=32):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--method', choices=['LatentMAS', 'KITE'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=samples, help='0: full ARC-C test split')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-new-tokens', type=int, default=2048)
    return p


def setup(args):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    config_path = 'recipe/baselines/text.yaml' if args.method == 'TextMAS' else f'recipe/{args.method}/config.yaml'
    config = next(c for c in evaluation_runs(load_config(config_path)).values()
                  if c['setting'] == 'shared' and c['options']['benchmark'] == 'arc')
    if args.seed != config['seed']:
        raise ValueError('This protocol uses seed 42 and its existing calibration; use --seed 42')
    for spec in config['agents'].values():
        spec['device'] = args.device
    config['options']['max_new_tokens'] = args.max_new_tokens
    if args.method != 'TextMAS':
        config['options']['latent_steps'] = 40
    if getattr(args, 'greedy', False):
        config['options'].update(temperature=0.0, top_p=1.0)
    examples = list(read(config['data'][0]))
    if args.samples < 0 or args.samples > len(examples):
        raise ValueError(f'--samples must be between 0 and {len(examples)}')
    if args.samples:
        examples = random.Random(args.seed).sample(examples, args.samples)
    if not getattr(args, "evaluation_sharding", False):
        examples = partition(examples, getattr(args, "shard_unit", 1))
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'run.json', dict(config=config, arguments=vars(args),
          ids=[ex.task.id for ex in examples], dataset='ARC-Challenge test'))
    return config, examples


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')
