"""Evaluate CacheBack without latent reasoning on all private benchmarks."""
import argparse
import json
from pathlib import Path

from latentcommbench.config import load_config
from latentcommbench.eval.runner import evaluation_runs
from recipe.diagnostics.parallel import evaluate
from latentcommbench.eval.report import table_row
from .common import write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--keep-ratio', type=float, default=.5)
    p.add_argument('--benchmarks', nargs='+', choices=['hotpotqa', 'musique', 'qasper'],
                   default=['hotpotqa', 'musique', 'qasper'])
    p.add_argument('--limit', type=int, help='smoke runs only; omit for complete benchmark')
    args = p.parse_args()
    if not 0 < args.keep_ratio <= 1 or args.batch_size < 1:
        raise ValueError('Require 0 < keep-ratio <= 1 and positive batch size')
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for name, config in evaluation_runs(load_config('recipe/CacheBack/config.yaml')).items():
        benchmark = config['options']['benchmark']
        if benchmark not in args.benchmarks:
            continue
        config['options'].update(latent_steps=0, keep_ratio=args.keep_ratio)
        config.update(batch_size=args.batch_size, max_batch_tokens=0)
        for spec in config['agents'].values():
            spec['device'] = args.device
        evaluate(config, args.output / name, limit=args.limit)
        reports[benchmark] = json.loads((args.output / name / 'summary.json').read_text())
    write(args.output / 'summary.json', dict(method='CacheBack', latent_steps=0,
          keep_ratio=args.keep_ratio, table=table_row(config, list(reports.values())), benchmarks=reports))


if __name__ == '__main__':
    main()
