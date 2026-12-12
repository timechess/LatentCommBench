"""HotpotQA-only KVComm layer-retention or CacheBack no-latent compression sweep."""
import argparse
import json
from pathlib import Path

from recipe.diagnostics.parallel import evaluate
from .common import config_for, select_ratio, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['KVComm', 'CacheBack'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--ratios', type=float, nargs='+', default=[.3, .4, .6, .7, .8, .9, 1.])
    parser.add_argument('--compressions', type=int, nargs='+', default=[4, 8])
    parser.add_argument('--limit', type=int, help='Smoke run only; omit for full HotpotQA')
    parser.add_argument('--align-positions', action='store_true', help='Full-layer KVComm: shift sender keys into consecutive RoPE positions')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('Batch size and optional sample limit must be positive')
    values = args.ratios if args.method == 'KVComm' else args.compressions
    if args.align_positions and (args.method != 'KVComm' or values != [1.]):
        raise ValueError('--align-positions requires KVComm --ratios 1')
    if len(values) != len(set(values)) or any(v <= 0 for v in values):
        raise ValueError('Sweep values must be unique and positive')
    if args.method == 'KVComm' and any(v > 1 for v in values):
        raise ValueError('Layer ratios cannot exceed 1')
    # Preflight the whole plan before any GPU run or output folder is created.
    plans = []
    calibration = None
    for value in values:
        config = config_for(args.method, args.device, args.batch_size)
        if args.method == 'KVComm':
            details, calibration = select_ratio(config, value)
            label = f'ratio-{value:g}'
            if args.align_positions:
                config['recipe'] = 'recipe.diagnostics.private.position_alignment:Recipe'
                details['position_alignment'] = 'rephase sender keys by cumulative preceding valid lengths; values and masks unchanged'
        else:
            config['options'].pop('keep_ratio', None)
            config['options'].update(compression=value, latent_steps=0)
            details = dict(compression=value, latent_steps=0, nominal_keep_ratio=1 / value)
            label = f'compression-{value}'
        plans.append((label, config, details))
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'run.json', dict(method=args.method, arguments=vars(args),
          conditions=[dict(name=n, config=c, details=d) for n, c, d in plans]))
    if calibration:
        write(args.output / 'calibration.json', calibration)
    results = []
    for label, config, details in plans:
        summary = evaluate(config, args.output / label, limit=args.limit)
        result = dict(condition=label, **details, table=summary['table'], metrics=summary['tasks']['hotpotqa'])
        results.append(result)
        write(args.output / 'summary.json', dict(method=args.method, benchmark='hotpotqa', results=results,
              complete=len(results) == len(plans),
              cacheback_note='Every compression here disables latent reasoning; a latent-enabled main result is not a matched compression baseline.'))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
