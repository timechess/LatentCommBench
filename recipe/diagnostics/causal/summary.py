"""Compute paired intervention metrics and layer statistics from saved predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from .follow import examples_by_id, extract, gold
from .stats import bootstrap, disagreement, flips

CONDITIONS = ('matched', 'matched_prime', 'zero', 'gaussian', 'swap')


def rows(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def intervention_metrics(layout, correct, seed):
    t1, t2, columns = [], {}, {}
    for dataset, entry in layout.items():
        c = {k: np.array([correct[k][i] for i in entry['ids']]) for k in CONDITIONS}
        for k in CONDITIONS:
            row = dict(dataset=dataset, condition=k, n=len(entry['ids']), accuracy=float(c[k].mean()))
            if k != 'matched':
                row |= dict(delta=float(c[k].mean() - c['matched'].mean()),
                            **dict(zip(('correct_to_wrong', 'wrong_to_correct'), flips(c['matched'], c[k]))))
            t1.append(row)
        columns[dataset] = np.stack([disagreement(c['matched'], c['matched_prime']),
                                     disagreement(c['matched'], c['zero']),
                                     disagreement(c['matched'], c['gaussian']),
                                     disagreement(c['matched'], c['swap'])], 1)
    for label, fn in (('N', lambda m: m[0]), ('P', lambda m: m[1]), ('E', lambda m: m[2]), ('C', lambda m: m[3]),
                      ('P-N', lambda m: m[1] - m[0]), ('E-N', lambda m: m[2] - m[0]), ('C-N', lambda m: m[3] - m[0])):
        t2[label] = {k: dict(zip(('value', 'lo', 'hi'), v)) for k, v in bootstrap(columns, fn, seed=seed).items()}
    return t1, t2


def kl_metrics(layout, kl, seed):
    out = []
    for field in ('kl_all', 'kl_ans'):
        for condition in ('zero', 'gaussian', 'swap', 'floor'):
            columns = {}
            for dataset, entry in layout.items():
                values = {r['id']: r[field] for r in kl if r['dataset'] == dataset and r['condition'] == condition}
                x = np.array([values[i] for i in entry['ids'] if i in values])
                columns[dataset] = x[np.isfinite(x)]
            if all(len(x) for x in columns.values()):
                out.append(dict(metric=field, condition=condition,
                                n={k: len(v) for k, v in columns.items()},
                                **{k: dict(zip(('value', 'lo', 'hi'), v))
                                   for k, v in bootstrap(columns, lambda m: m[0], seed=seed).items()}))
    return out


def donor_metrics(run, directory, predictions, seed):
    """Follow-the-donor rate on questions whose donor answer is parseable and differs from the gold answer."""
    method = run['arguments']['method']
    source = rows(directory / ('drafts.jsonl' if method == 'DraftKV' else 'donor_answers.jsonl'))
    if not source:
        return None
    examples = examples_by_id()
    parsed = {r['id']: extract(examples[r['id']], r['text' if method == 'DraftKV' else 'prediction'])
              for r in source}
    columns, sizes = {}, {}
    for dataset, entry in run['layout'].items():
        hits = []
        for i in entry['ids']:
            donor = entry['donors'][i]
            answer = parsed.get(donor)
            if answer is None or answer == gold(examples[i]):
                continue
            hits.append([extract(examples[i], predictions['swap'][i]) == answer,
                         extract(examples[i], predictions['matched'][i]) == answer])
        columns[dataset], sizes[dataset] = np.array(hits, dtype=float).reshape(-1, 2), len(hits)
    if not all(sizes.values()):
        return dict(samples=sizes, note='no usable questions in at least one dataset')
    result = {name: {k: dict(zip(('value', 'lo', 'hi'), v)) for k, v in bootstrap(columns, fn, seed=seed).items()}
              for name, fn in (('F_swap', lambda m: m[0]), ('F_matched', lambda m: m[1]),
                               ('difference', lambda m: m[0] - m[1]))}
    return dict(samples=sizes, **result)


def injection_metrics(directory):
    """Per-layer means over questions (NaN-aware) of the injection statistics, joined with single-layer swap KL."""
    injection, swaps = rows(directory / 'injection.jsonl'), rows(directory / 'layer_swap.jsonl')
    if not injection:
        return None
    scalar = [k for k, v in injection[0].items() if k not in ('id', 'dataset', 'layer') and not isinstance(v, list)]
    out = {}
    for layer in sorted({r['layer'] for r in injection}):
        entry = {k: float(np.nanmean([r[k] for r in injection if r['layer'] == layer])) for k in scalar}
        entry['questions'] = sum(r['layer'] == layer for r in injection)
        for key in ('modulation_key', 'modulation_value'):
            if key in injection[0]:
                entry[key] = np.mean([r[key] for r in injection if r['layer'] == layer], axis=0).tolist()
        for field in ('kl_all', 'kl_ans'):
            values = [r[field] for r in swaps if r['layer'] == layer]
            entry[f'swap_{field}'] = float(np.nanmean(values)) if values else None
        out[layer] = entry
    static = directory / 'static.json'
    return dict(layers=out, static=json.loads(static.read_text()) if static.exists() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    run = json.loads((args.directory / 'run.json').read_text())
    seed = run['arguments']['seed']
    predictions = {k: {} for k in CONDITIONS}
    correct = {k: {} for k in CONDITIONS}
    for r in rows(args.directory / 'predictions.jsonl'):
        predictions[r['condition']][r['id']] = r['prediction']
        correct[r['condition']][r['id']] = r['accuracy']
    accuracy, changes = intervention_metrics(run['layout'], correct, seed)
    summary = dict(accuracy=accuracy, flips=changes, donor=donor_metrics(run, args.directory, predictions, seed))
    kl = rows(args.directory / 'kl.jsonl')
    if kl:
        summary['kl'] = kl_metrics(run['layout'], kl, seed)
    injected = injection_metrics(args.directory)
    if injected:
        summary['injection'] = injected
    (args.directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
