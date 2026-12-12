"""LatentMAS on the Mode-1 512-question set: final-agent attention by layer, and accuracy under key masking."""
import argparse
import json
from pathlib import Path

import torch

from latentcommbench.config import load_config
from latentcommbench.data import read
from latentcommbench.eval.metrics import score
from latentcommbench.eval.runner import build, evaluate, evaluation_runs
from recipe.LatentMAS.recipe import Recipe as LatentMAS
from recipe.diagnostics.causal import plan
from .common import write
from .instrument import CATEGORIES, Instrument

MASKS = ('none', 'prompt', 'latent', 'all')


class Masked(LatentMAS):
    mask = False

    def forward(self, task):
        # Whole forward, so each agent's own prefill also cannot read the ablated keys.
        with Instrument(self, mask_previous=self.mask):
            return super().forward(task)


class Prompt(Masked):
    mask = 'prompt'


class Latent(Masked):
    mask = 'latent'


class All(Masked):
    mask = 'all'


def configure(args):
    config = next(c for c in evaluation_runs(load_config('recipe/LatentMAS/config.yaml')).values()
                  if c['setting'] == 'shared' and c['options']['benchmark'] == 'arc')
    for spec in config['agents'].values():
        spec['device'] = args.device
    config['options']['max_new_tokens'] = args.max_new_tokens
    config.update(batch_size=args.batch_size, max_batch_tokens=0)
    return config


def attention(args, config, data):
    manager = build(config)
    rows = []
    with (args.output / 'predictions.jsonl').open('w') as stream:
        for dataset, examples in data.items():
            manager.benchmark = dataset
            ordered = plan.order(manager, examples)
            for i in range(0, len(ordered), args.batch_size):
                group = ordered[i:i + args.batch_size]
                with Instrument(manager, attention=True) as probe:
                    texts = manager.run([ex.task for ex in group])
                    for row, (ex, text) in enumerate(zip(group, texts, strict=True)):
                        record = dict(id=ex.task.id, dataset=dataset, prediction=text,
                                      metrics=score(ex, text), layers=probe.result(row))
                        rows.append(record)
                        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
                print(json.dumps(dict(experiment='attention', dataset=dataset, done=len(rows))), flush=True)
    return rows


def aggregate(rows):
    nonempty = [r for r in rows if r['layers']]
    layers = []
    for i in range(len(nonempty[0]['layers']) if nonempty else 0):
        items = [r['layers'][i] for r in nonempty]
        total = sum(r['output_tokens'] for r in items)
        layers.append(dict(layer=items[0]['layer'], output_tokens=total,
                           **{k: sum(r[k] * r['output_tokens'] for r in items) / total for k in CATEGORIES},
                           sample_mean={k: sum(r[k] for r in items) / len(items) for k in CATEGORIES}))
    return dict(samples=len(rows), empty_output_samples=len(rows) - len(nonempty), layers=layers,
                accuracy=sum(r['metrics']['accuracy'] for r in rows) / len(rows))


def masked(args, config, mask):
    out = {}
    for dataset in args.data:
        run = dict(config, recipe=f'recipe.diagnostics.continuous_states.dev512:{mask.capitalize() if mask != "none" else "Masked"}',
                   data=[str(args.output / 'samples' / f'{dataset}.jsonl')],
                   options=dict(config['options'], benchmark=dataset))
        summary = evaluate(run, args.output / f'mask-{mask}' / dataset)
        out[dataset] = dict(accuracy=summary['tasks'][dataset]['accuracy'], count=summary['tasks'][dataset]['count'])
    out['macro'] = sum(v['accuracy'] for v in out.values()) / len(out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--experiments', nargs='+', choices=('attention', *MASKS), default=['attention', *MASKS])
    p.add_argument('--limit', type=int, default=0, help='questions per dataset, smoke checks only; 0 keeps 256/128/128')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-new-tokens', type=int, default=2048)
    args = p.parse_args()
    if args.seed != 42:
        raise ValueError('The protocol uses seed 42')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    sizes = {k: min(v, args.limit) for k, v in plan.SIZES.items()} if args.limit else plan.SIZES
    data = plan.select(args.seed, sizes)
    args.data = list(data)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'samples').mkdir()
    for dataset, examples in data.items():
        ids = {ex.task.id for ex in examples}
        with open(f'data/eval/{dataset}/test.jsonl') as source, (args.output / 'samples' / f'{dataset}.jsonl').open('w') as target:
            target.writelines(line for line in source if json.loads(line)['id'] in ids)
    config = configure(args)
    summary = dict(arguments=vars(args), sizes=sizes, ids={k: [ex.task.id for ex in v] for k, v in data.items()})
    write(args.output / 'run.json', dict(config=config, **summary))
    results = {}
    for name in args.experiments:
        if name == 'attention':
            rows = attention(args, config, data)
            results['attention'] = dict(all=aggregate(rows), **{d: aggregate([r for r in rows if r['dataset'] == d])
                                                                for d in data})
        else:
            results[f'mask-{name}'] = masked(args, config, name)
        write(args.output / 'summary.json', dict(results=results, categories=CATEGORIES,
              notes='attention: generated non-EOS output tokens as queries, batch-32, EOS-compacted rows dropped; '
                    'a length-capped final token is not observed. mask-*: attention visibility only, slots and RoPE unchanged.'))


if __name__ == '__main__':
    main()
