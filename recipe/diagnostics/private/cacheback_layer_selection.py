"""HotpotQA CacheBack ablation: no latent rollout and selected scoring layers only."""

import argparse
import gc
import json
from pathlib import Path

import torch

from latentcommbench.eval.runner import evaluate
from recipe.CacheBack.recipe import Recipe as CacheBack
from .cacheback_tokens import token_statistics
from .common import config_for, write
from .evidence import CATEGORIES, Gold, RAW, annotate


class Recipe(CacheBack):
    """Production CacheBack plus passive provenance capture for the actual selection."""

    def __init__(self, agents, *, selection_output, evidence_raw=str(RAW), **kwargs):
        super().__init__(agents, **kwargs)
        self.selection_output = Path(selection_output)
        self.gold = Gold(Path(evidence_raw))
        self._annotations = {}
        self._records = []
        self._sender_names = [name for name in agents if name != 'receiver']

    def sender_message(self, name, tasks):
        if not self._annotations:
            self._annotations = {
                task.id: annotate(self, task, self.gold.supporting_titles(task)) for task in tasks
            }
        self._records = []
        message = super().sender_message(name, tasks)
        actual = message.tensors['mask'].sum(-1).cpu().tolist()
        if actual != [row['selected_tokens'] for row in self._records]:
            raise RuntimeError('Observed positions differ from transmitted CacheBack lengths')
        self.selection_output.parent.mkdir(parents=True, exist_ok=True)
        with self.selection_output.open('a') as stream:
            for row in self._records:
                stream.write(json.dumps(row) + '\n')
        if name == self._sender_names[-1]:
            self._annotations = {}
        return message

    def observe_selection(self, sender, task, indices, prompt_length, latent_steps):
        if latent_steps != 0:
            raise ValueError('This ablation requires latent_steps=0')
        labels = self._annotations[task.id]['senders'][sender]['labels']
        if prompt_length != len(labels):
            raise ValueError('Evidence labels do not match the unpadded sender prompt')
        self._records.append(dict(id=task.id, sender=sender,
                                  **token_statistics(labels, indices.cpu().tolist())))


def aggregate_selections(path, expected_samples):
    # Evaluation performs one warmup on the first example. Keeping the last record
    # for each edge removes that duplicate while retaining the actual timed selection.
    records = {}
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            records[(row['id'], row['sender'])] = row
    if len(records) != expected_samples * 2:
        raise RuntimeError(
            f'Expected {expected_samples * 2} sender selections, found {len(records)}'
        )
    rows = list(records.values())
    # Keep the final artifact free of warmup/retry duplicates.
    Path(path).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    keys = CATEGORIES[:3]
    before = {key: sum(row['input_counts'][key] for row in rows) for key in keys}
    after = {key: sum(row['selected_counts'][key] for row in rows) for key in keys}
    selected = sum(after.values())
    evidence = after['support'] + after['distractor']
    return dict(
        samples=expected_samples,
        sender_messages=len(rows),
        input_counts=before,
        selected_counts=after,
        selected_tokens=selected,
        selected_fractions={key: after[key] / selected for key in keys},
        category_retention={
            key: after[key] / before[key] if before[key] else None for key in keys
        },
        support_within_selected_evidence=after['support'] / evidence if evidence else None,
        distractor_within_selected_evidence=after['distractor'] / evidence if evidence else None,
        aggregation='token-weighted over the two sender messages',
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--compressions', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--score-layers', type=int, nargs='+', default=list(range(17, 24)))
    parser.add_argument('--limit', type=int, help='Smoke run only; omit for full HotpotQA')
    parser.add_argument('--raw', type=Path, default=RAW)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('Batch size and optional limit must be positive')
    if (not args.compressions or len(args.compressions) != len(set(args.compressions))
            or any(type(value) is not int or value < 1 for value in args.compressions)):
        raise ValueError('Compressions must be unique positive integers')
    if args.score_layers != list(range(17, 24)):
        raise ValueError('This registered ablation is fixed to zero-based layers 17-23')

    torch.set_num_threads(4)
    torch.manual_seed(42)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'run.json', dict(
        experiment='CacheBack without latent reasoning, scoring layers 17-23 only',
        benchmark='hotpotqa', layer_indexing='zero-based', score_layers=args.score_layers,
        latent_steps=0, compressions=args.compressions, seed=42, arguments=vars(args),
    ))
    results = []
    for compression in args.compressions:
        condition = args.output / f'compression-{compression}'
        condition.mkdir()
        selection_path = condition / 'selections.jsonl'
        config = config_for('CacheBack', args.device, args.batch_size)
        config['recipe'] = 'recipe.diagnostics.private.cacheback_layer_selection:Recipe'
        config['options'].pop('keep_ratio', None)
        config['options'].update(
            compression=compression,
            latent_steps=0,
            score_layers=args.score_layers,
            selection_output=str(selection_path.resolve()),
            evidence_raw=str(args.raw.resolve()),
        )
        summary = evaluate(config, condition / 'evaluation', limit=args.limit)
        metrics = summary['tasks']['hotpotqa']
        retention = aggregate_selections(selection_path, metrics['count'])
        result = dict(
            compression=compression,
            nominal_keep_ratio=1 / compression,
            latent_steps=0,
            score_layers=args.score_layers,
            layer_indexing='zero-based',
            task_metrics=metrics,
            evidence_tokens=retention,
        )
        write(condition / 'summary.json', result)
        results.append(result)
        write(args.output / 'summary.json', dict(
            method='CacheBack', benchmark='hotpotqa', latent_steps=0,
            score_layers=args.score_layers, layer_indexing='zero-based', results=results,
            complete=len(results) == len(args.compressions),
        ))
        print(json.dumps(dict(completed=f'compression-{compression}', result=result)), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
