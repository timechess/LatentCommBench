"""Full-HotpotQA support-token retention for CacheBack compression factors in one pass."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from latentcommbench.eval.runner import build
from recipe.CacheBack import recipe as cacheback
from .cacheback_tokens import token_statistics
from .common import config_for, examples, write
from .evidence import CATEGORIES, Gold, RAW, annotate


@contextmanager
def capture_all_compressions(manager, annotations, records, compressions):
    original_select = cacheback.select_positions
    original_sender = manager.sender_message
    current = {}

    def sender(name, tasks):
        current.update(name=name, tasks=tasks, row=0)
        start = len(records)
        message = original_sender(name, tasks)
        if current['row'] != len(tasks):
            raise RuntimeError('Did not observe one score vector per sample')
        actual = message.tensors['mask'].sum(-1).cpu().tolist()
        expected = [row['selected_tokens'] for row in records[start:]
                    if row['compression'] == compressions[0]]
        if actual != expected:
            raise RuntimeError('Primary selections differ from transmitted lengths')
        return message

    def select(scores, prompt_length, latent_steps, *args, **kwargs):
        if latent_steps != 0:
            raise ValueError('This retention experiment requires latent_steps=0')
        task = current['tasks'][current['row']]
        current['row'] += 1
        labels = annotations[task.id]['senders'][current['name']]['labels']
        if prompt_length != len(labels):
            raise ValueError('Evidence labels differ from actual prompt tokenization')
        primary = None
        for compression in compressions:
            indices = original_select(scores, prompt_length, 0, compression)
            if primary is None:
                primary = indices
            records.append(dict(id=task.id, sender=current['name'], compression=compression,
                                **token_statistics(labels, indices.cpu().tolist())))
        return primary

    cacheback.select_positions = select
    manager.sender_message = sender
    try:
        yield
    finally:
        cacheback.select_positions = original_select
        manager.sender_message = original_sender


def aggregate(records, compression, samples):
    rows = [row for row in records if row['compression'] == compression]
    if len(rows) != 2 * samples:
        raise RuntimeError(f'Compression {compression}: expected {2 * samples} sender records')
    before = sum(row['input_counts']['support'] for row in rows)
    selected = sum(row['selected_counts']['support'] for row in rows)
    return dict(compression=compression, samples=samples, sender_messages=len(rows),
                support_tokens=before, selected_support_tokens=selected,
                support_retention=selected / before)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--compressions', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--raw', type=Path, default=RAW)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError('Batch size must be positive')
    if (not args.compressions or len(args.compressions) != len(set(args.compressions))
            or any(value < 1 for value in args.compressions)):
        raise ValueError('Compressions must be unique positive integers')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config = config_for('CacheBack', args.device, args.batch_size)
    config['options'].pop('keep_ratio', None)
    config['options'].update(compression=args.compressions[0], latent_steps=0)
    items = examples(config, 0, args.batch_size)
    gold = Gold(args.raw)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'run.json', dict(
        method='CacheBack', benchmark='hotpotqa', samples=len(items), latent_steps=0,
        score_layers='all', compressions=args.compressions, seed=42, config=config,
    ))
    manager = build(config)
    records = []
    with (args.output / 'selections.jsonl').open('w') as stream:
        for start in range(0, len(items), args.batch_size):
            group = items[start:start + args.batch_size]
            annotations = {
                ex.task.id: annotate(manager, ex.task, gold.supporting_titles(ex.task))
                for ex in group
            }
            batch_records = []
            manager.reset()
            try:
                with capture_all_compressions(manager, annotations, batch_records, args.compressions):
                    for sender in (name for name in manager.agents if name != 'receiver'):
                        manager.sender_message(sender, [ex.task for ex in group])
            finally:
                manager.reset()
            records.extend(batch_records)
            stream.write(''.join(json.dumps(row) + '\n' for row in batch_records))
            stream.flush()
            print(json.dumps(dict(completed=start + len(group), total=len(items))), flush=True)
    results = [aggregate(records, compression, len(items)) for compression in args.compressions]
    write(args.output / 'summary.json', dict(
        method='CacheBack', benchmark='hotpotqa', samples=len(items), latent_steps=0,
        score_layers='all', aggregation='token-weighted over both sender messages', results=results,
    ))


if __name__ == '__main__':
    main()
