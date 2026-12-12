"""Table-ready summaries and lossless consolidation of parallel evaluation outputs."""
from collections import defaultdict
import json
from pathlib import Path
import shutil

COLUMNS = {
    'shared': [('gsm8k', 'GSM8K', 'accuracy'), ('math500', 'MATH-500', 'accuracy'),
               ('humaneval', 'HE+', 'pass@1'), ('mbpp', 'MBPP+', 'pass@1'),
               ('arc', 'ARC-C', 'accuracy'), ('mmlu-redux', 'MMLU-Redux', 'accuracy')],
    'private': [('hotpotqa', 'HotpotQA', 'f1'), ('musique', 'MuSiQue', 'f1'),
                ('qasper', 'QASPER', 'f1')],
}
UNITS = dict(scores='percent', latency_s='GPU-seconds per example',
             payload_KiB='bytes / 1024 per example',
             Avg='equal-weight benchmark mean; null until all benchmarks are present')


def jsonl_lines(path):
    """Split only on LF, never Unicode separators inside valid JSON strings."""
    with Path(path).open(encoding='utf-8', newline='\n') as stream:
        return stream.readlines()


def identity(config):
    module, entry = config['recipe'].split(':')
    method = config.get('display_name', module.split('.')[1] if entry == 'Recipe' else entry)
    benchmark = config.get('options', {}).get('benchmark')
    setting = config.get('setting', 'private' if benchmark in {'hotpotqa', 'musique', 'qasper'} else 'shared')
    models = tuple(dict.fromkeys(spec['model'] for spec in config['agents'].values()))
    return method, setting, models, config.get('seed', 0)


def table_row(config, summaries):
    method, setting, models, seed = identity(config)
    tasks = {}
    for summary in summaries:
        for name, stats in summary['tasks'].items():
            if name in tasks:
                raise ValueError(f'Duplicate benchmark in table row: {name}')
            tasks[name] = stats
    values, primary = {}, []
    missing = []
    for benchmark, label, metric in COLUMNS[setting]:
        stats = tasks.get(benchmark)
        if stats is None:
            missing.append(benchmark)
        else:
            primary.append(stats[metric] * 100)
        for key in (('em', 'f1') if setting == 'private' else (metric,)):
            column = f'{label} {key.upper()}' if setting == 'private' else label
            values[column] = stats[key] * 100 if stats else None
    costs = [s.get('runtime', {}) for s in summaries]
    measured = sum(r.get('examples', 0) for r in costs)
    def weighted(key, scale):
        if not measured or any(r.get('examples', 0) and key not in r for r in costs):
            return None
        return sum(r.get(key, 0) * r.get('examples', 0) for r in costs) / measured / scale
    return dict(method=method, setting=setting, models=list(models), seed=seed,
                **values, Avg=sum(primary) / len(primary) if not missing else None,
                latency_s=weighted('mean_latency_ms', 1000),
                payload_KiB=weighted('mean_communication_bytes', 1024),
                scored_samples=sum(tasks[b]['count'] for b, _, _ in COLUMNS[setting] if b in tasks),
                measured_samples=measured, missing_benchmarks=missing)


def write_summary(output, summary):
    """Write atomically; existing raw statistics keep their original units."""
    path = Path(output) / 'summary.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    return summary


def suite_summary(output, results, configs):
    groups = defaultdict(list)
    for name, summary in results.items():
        groups[identity(configs[name])].append((configs[name], summary))
    table = [table_row(items[0][0], [s for _, s in items]) for items in groups.values()]
    return write_summary(output, dict(table=table, units=UNITS, results=results))


def merge_workers(output, workspace, workers, config, *, wall_seconds=None, defer_scoring=False):
    """Validate complete outputs before deleting the exclusively owned worker workspace.

    Failed merges retain all workers for recovery. No GPU-count multiplication is
    added: each batch retains the device count of its own evaluation config.
    """
    from .runner import rescore
    output, workspace = Path(output), Path(workspace)
    if workspace.resolve().parent != output.resolve() or workspace.name != '.workers':
        raise ValueError('Worker workspace must be output/.workers')
    expected = [json.loads(line)['id'] for path in config['data']
                for line in jsonl_lines(path) if line.strip()]
    if len(expected) != len(set(expected)):
        raise ValueError('Evaluation data contains duplicate IDs')
    predictions, batches, logs = [], [], []
    for worker in workers:
        worker = Path(worker)
        if worker.resolve().parent != workspace.resolve():
            raise ValueError('Worker output must be inside the workspace')
        predictions.extend(json.loads(line) for line in jsonl_lines(worker / 'predictions.jsonl'))
        batches.extend(json.loads(line) for line in jsonl_lines(worker / 'batches.jsonl'))
        log = worker.with_suffix('.log')
        if log.exists():
            logs.append(f'[{worker.name}]\n' + log.read_text())
    ids = [r['id'] for r in predictions]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError('Merged predictions have missing, duplicate or unexpected IDs')
    completed = [b for b in batches if b['status'] == 'ok']
    batch_ids = [i for b in completed for i in b['ids']]
    successful = {r['id'] for r in predictions if r['status'] == 'ok'}
    if (len(batch_ids) != len(set(batch_ids)) or set(batch_ids) != successful
            or any(b['size'] != len(b['ids']) or not b.get('runtime') for b in completed)):
        raise ValueError('Batch accounting does not match successful predictions')
    order = {key: i for i, key in enumerate(expected)}
    predictions.sort(key=lambda r: order[r['id']])
    for name, rows in [('predictions.jsonl', predictions), ('batches.jsonl', batches)]:
        temporary = output / (name + '.tmp')
        with temporary.open('w') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        temporary.replace(output / name)
    (output / 'run.json').write_text(json.dumps(dict(config=config, limit=None,
        parallel_workers=len(workers), wall_seconds=wall_seconds), indent=2) + '\n')
    if logs:
        (output / 'workers.log').write_text('\n'.join(logs))
    if defer_scoring:
        return None
    scored = ([json.loads(line) for worker in workers for line in jsonl_lines(Path(worker) / 'scores.jsonl')]
              if all((Path(worker) / 'scores.jsonl').exists() for worker in workers) else None)
    summary = rescore(output, scored_rows=scored)
    shutil.rmtree(workspace)
    return summary
