"""Count supporting/distractor tokens in actual compressed CacheBack messages."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from latentcommbench.eval.runner import build
from recipe.CacheBack import recipe as cacheback
from .common import config_for, examples, write
from .evidence import Gold, RAW, annotate, public_annotation, CATEGORIES


def token_statistics(labels, selected):
    before = [labels.count(i) for i in range(3)]
    after = [sum(labels[j] == i for j in selected) for i in range(3)]
    evidence = after[0] + after[1]
    return dict(input_tokens=len(labels), selected_tokens=len(selected),
                input_counts=dict(zip(CATEGORIES[:3], before)),
                selected_counts=dict(zip(CATEGORIES[:3], after)),
                selected_fractions={k: v / len(selected) for k, v in zip(CATEGORIES[:3], after)},
                support_within_selected_evidence=after[0] / evidence if evidence else None,
                distractor_within_selected_evidence=after[1] / evidence if evidence else None,
                category_retention={k: a / b if b else None for k, a, b in zip(CATEGORIES[:3], after, before)})


@contextmanager
def capture_selection(manager, annotations, records):
    """Observe actual selected indices; do not rerun or approximate the selector."""
    original_select = cacheback.select_positions
    original_sender = manager.sender_message
    current = {}

    def sender(name, tasks):
        current.update(name=name, tasks=tasks, row=0)
        start = len(records)
        message = original_sender(name, tasks)
        if current['row'] != len(tasks):
            raise RuntimeError('Did not observe one selection per sample')
        actual_lengths = message.tensors['mask'].sum(-1).cpu().tolist()
        if actual_lengths != [r['selected_tokens'] for r in records[start:]]:
            raise RuntimeError('Selected indices differ from the transmitted message lengths')
        return message

    def select(scores, prompt_length, latent_steps, *args, **kwargs):
        indices = original_select(scores, prompt_length, latent_steps, *args, **kwargs)
        task = current['tasks'][current['row']]
        current['row'] += 1
        labels = annotations[task.id]['senders'][current['name']]['labels']
        if latent_steps != 0 or prompt_length != len(labels):
            raise ValueError('This provenance analysis requires no latent tail and exact prompt tokenization')
        chosen = indices.cpu().tolist()
        records.append(dict(id=task.id, sender=current['name'], selected_indices=chosen,
                            **token_statistics(labels, chosen)))
        return indices

    cacheback.select_positions = select
    manager.sender_message = sender
    try:
        yield
    finally:
        cacheback.select_positions = original_select
        manager.sender_message = original_sender


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--samples', type=int, default=32, help='0: full HotpotQA evaluation set')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--compression', type=int, choices=[2, 4, 8], default=2)
    parser.add_argument('--raw', type=Path, default=RAW)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError('Batch size must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config = config_for('CacheBack', args.device, args.batch_size)
    config['options'].pop('keep_ratio', None)
    config['options'].update(compression=args.compression, latent_steps=0)
    items = examples(config, args.samples, args.batch_size)
    gold = Gold(args.raw)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'run.json', dict(config=config, arguments=vars(args), ids=[e.task.id for e in items],
          scope='actual selected sender prompt positions; receiver generation is unnecessary'))
    manager = build(config)
    totals_before = [0] * 3
    totals_after = [0] * 3
    counts = []
    with (args.output / 'annotations.jsonl').open('w') as annotations_file, \
         (args.output / 'selections.jsonl').open('w') as selections_file:
        for start in range(0, len(items), args.batch_size):
            group = items[start:start + args.batch_size]
            annotations = {}
            for ex in group:
                annotation = annotate(manager, ex.task, gold.supporting_titles(ex.task))
                annotations[ex.task.id] = annotation
                annotations_file.write(json.dumps(public_annotation(annotation), ensure_ascii=False) + '\n')
            records = []
            manager.reset()
            try:
                with capture_selection(manager, annotations, records):
                    for sender in (name for name in manager.agents if name != 'receiver'):
                        # This runs the original evidence prefill and question-feedback
                        # selector. The returned message itself verifies selected lengths.
                        manager.sender_message(sender, [ex.task for ex in group])
            finally:
                manager.reset()
            by_id = {}
            for row in records:
                selections_file.write(json.dumps(row) + '\n')
                combined = by_id.setdefault(row['id'], [0, 0, 0])
                for i, key in enumerate(CATEGORIES[:3]):
                    totals_before[i] += row['input_counts'][key]
                    totals_after[i] += row['selected_counts'][key]
                    combined[i] += row['selected_counts'][key]
            counts.extend(by_id.values())
            annotations_file.flush()
            selections_file.flush()
            print(json.dumps(dict(completed=start + len(group), total=len(items))), flush=True)
    total = sum(totals_after)
    evidence = totals_after[0] + totals_after[1]
    write(args.output / 'summary.json', dict(method='CacheBack', compression=args.compression, latent_steps=0,
          samples=len(items), input_counts=dict(zip(CATEGORIES[:3], totals_before)),
          selected_counts=dict(zip(CATEGORIES[:3], totals_after)), selected_tokens=total,
          selected_fractions={k: n / total for k, n in zip(CATEGORIES[:3], totals_after)},
          support_within_selected_evidence=totals_after[0] / evidence if evidence else None,
          distractor_within_selected_evidence=totals_after[1] / evidence if evidence else None,
          category_retention={k: a / b if b else None for k, a, b in zip(CATEGORIES[:3], totals_after, totals_before)},
          equal_sample_mean_fractions={k: sum(row[i] / sum(row) for row in counts) / len(counts)
                                       for i, k in enumerate(CATEGORIES[:3])},
          aggregation='token-weighted over both sender messages; also report equal-sample means',
          latency='No task decoding or main-table latency measurement'))


if __name__ == '__main__':
    main()
