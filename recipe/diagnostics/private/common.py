"""HotpotQA configurations and reuse of the existing, separate calibration split."""
import json
from pathlib import Path
import random

from recipe.diagnostics.parallel import partition
from recipe.diagnostics.continuous_states.common import write  # noqa: F401  re-exported
from latentcommbench.config import load_config
from latentcommbench.data import read
from latentcommbench.eval.runner import evaluation_runs


def config_for(method, device='cuda:0', batch_size=32):
    config = next(c for c in evaluation_runs(load_config(f'recipe/{method}/config.yaml')).values()
                  if c['setting'] == 'private' and c['options']['benchmark'] == 'hotpotqa')
    config.update(batch_size=batch_size, max_batch_tokens=0)
    for spec in config['agents'].values():
        spec['device'] = device
    return config


def select_ratio(config, ratio):
    if not 0 < ratio <= 1:
        raise ValueError('Layer ratio must be in (0,1]')
    report = json.loads(Path(config['calibration']).read_text())
    if report.get('calibration_scope') != config.get('calibration_scope'):
        raise ValueError('KVComm calibration scope differs from this benchmark/model/protocol')
    if report.get('selection', {}).get('alpha') != .8:
        raise ValueError('Expected the benchmark KVComm alpha=0.8 calibration')
    depth = json.loads((Path(config['agents']['receiver']['model']) / 'config.json').read_text())['num_hidden_layers']
    ranking = report['ranking']
    if sorted(ranking) != list(range(depth)):
        raise ValueError('Calibration must rank every model layer exactly once')
    count = int(ratio * depth)
    selected = ranking[:count]
    if ratio == .5 and report['selection'].get('ratio') == .5 and selected != report['selected']:
        raise ValueError('0.5 selection differs from the existing main-run calibration')
    # Remove only the auto-loader override, after verifying/copying calibration.
    # Otherwise build() would silently restore the original 0.5 selected list.
    config.pop('calibration')
    config['options']['selected'] = selected
    details = dict(requested_ratio=ratio, ranked_layers=selected,
                   actual_layers=sorted(set(selected) | {0}),
                   actual_count=len(set(selected) | {0}), total_layers=depth,
                   actual_ratio=len(set(selected) | {0}) / depth,
                   protocol='top floor(ratio * depth) from fixed calibration ranking, plus mandatory layer 0')
    config['diagnostic_selection'] = details
    return details, report


def examples(config, count, unit=1):
    senders = tuple(name for name in config['agents'] if name != 'receiver')
    rows = list(read(config['data'][0], senders=senders))
    if not 0 <= count <= len(rows):
        raise ValueError(f'--samples must be between 0 and {len(rows)}')
    return partition(random.Random(42).sample(rows, count) if count else rows, unit)
