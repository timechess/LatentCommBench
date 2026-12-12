"""Sample sharding for the diagnostic queue; standalone runs remain unchanged."""
import copy
import json
import os
from pathlib import Path


def partition(rows, unit=1):
    rank = int(os.environ.get('DIAGNOSTIC_RANK', '0'))
    world = int(os.environ.get('DIAGNOSTIC_WORLD', '1'))
    groups = [rows[i:i + unit] for i in range(0, len(rows), unit)]
    return [row for group in groups[rank::world] for row in group]


def evaluate(config, output, *, limit=None):
    from latentcommbench.eval.runner import evaluate as run
    if int(os.environ.get('DIAGNOSTIC_WORLD', '1')) == 1:
        return run(config, output, limit=limit)
    output = Path(output)
    original = copy.deepcopy(config)
    rows = []
    for path in config['data']:
        with open(path) as stream:
            items = [line for line in stream if line.strip()]
        rows.extend(items[:limit] if limit else items)
    rows = partition(rows, config.get('batch_size', 32))
    if not rows:
        raise ValueError('Empty diagnostic shard')
    data = output.parent / (output.name + '-input.jsonl')
    data.write_text(''.join(rows))
    config = copy.deepcopy(config)
    config['data'] = [str(data)]
    result = run(config, output)
    (output / 'source-config.json').write_text(json.dumps(original, indent=2) + '\n')
    return result
