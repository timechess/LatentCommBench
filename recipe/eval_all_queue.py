"""Calibrate then evaluate table methods, serial runs with parallel GPU workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

from latentcommbench.config import load_config, save_config
from latentcommbench.eval.runner import evaluation_runs, rescore
from latentcommbench.eval.batch import records
from latentcommbench.eval.report import jsonl_lines, merge_workers, suite_summary
from recipe.calibration import prepare, prepare_kite_run

CONFIGS = ['recipe/baselines/config.yaml', 'recipe/baselines/text.yaml',
           'recipe/baselines/shared-4b.yaml',
           'recipe/baselines/text-draft-4b-1.7b.yaml'] + [
    f'recipe/{method}/config.yaml' for method in
    ('LatentMAS', 'KITE', 'KVComm', 'CacheBack')]
ENV = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
           OMP_NUM_THREADS='4', PYTORCH_ALLOC_CONF='expandable_segments:True')






def child(command, gpu, log):
    with log.open('a') as stream:
        subprocess.run([sys.executable, *command], check=True, stdout=stream, stderr=subprocess.STDOUT,
                       env=ENV | {'CUDA_VISIBLE_DEVICES': str(gpu)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-batch-tokens', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', help='Override evaluation seeds, keeping calibration fixed')
    parser.add_argument('--settings', nargs='+', choices=('shared','private'), help='Restrict evaluation settings')
    parser.add_argument('--auto-gpus', action='store_true', help='Use GPUs currently consuming at most 20 GiB')
    parser.add_argument('--checkpoint-stage', help='Override trained-method checkpoint stage')
    parser.add_argument('--methods', nargs='+', help='Only run these method names, e.g. LatentMAS')
    parser.add_argument('--score-workers', type=int, default=8)
    parser.add_argument('--configs', nargs='+', default=CONFIGS,
                        help='Recipe suites to evaluate (defaults to the main table suites)')
    args = parser.parse_args(argv)
    if args.auto_gpus:
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                       '--format=csv,noheader,nounits'], text=True)
        args.gpus = [int(a) for a,b in (line.split(',') for line in raw.splitlines()) if int(b) <= 20480]
    if not args.gpus or len(args.gpus) != len(set(args.gpus)):
        parser.error('Specify distinct available GPUs (automatic selection requires <=20 GiB used)')
    root = args.output
    root.mkdir(parents=True, exist_ok=args.resume)
    jobs, blocked = {}, {}
    for source in args.configs:
        suite = load_config(source)
        if args.seeds:
            if 'matrix' not in suite or len(set(args.seeds)) != len(args.seeds):
                parser.error('--seeds requires matrix suites and distinct seeds')
            suite['matrix']['seeds'] = dict.fromkeys(suite['matrix']['settings'], args.seeds)
        if args.checkpoint_stage and suite.get('matrix', {}).get('checkpoint'):
            suite['matrix']['stage'] = args.checkpoint_stage
        for name, config in evaluation_runs(suite).items():
            if args.settings and config['setting'] not in args.settings:
                continue
            method = config['recipe'].split('.')[1]
            if method == 'baselines':
                method = config['recipe'].split(':')[-1]
            if args.methods and method not in args.methods:
                continue
            key = f'{method}/{name}'
            if key in jobs or key in blocked:
                raise ValueError(f'Duplicate evaluation: {key}')
            missing = [p for p in config.get('checkpoints', {}).values() if not Path(p).is_file()]
            if missing:
                blocked[key] = dict(reason='missing_checkpoint', paths=missing)
                continue
            for path in config['data']:
                if not Path(path).is_file():
                    raise FileNotFoundError(path)
            config.update(batch_size=args.batch_size, max_batch_tokens=args.max_batch_tokens)
            jobs[key] = config
    if not jobs and not blocked:
        parser.error('No evaluations selected. Use --configs with the desired evaluation suites.')
    if args.methods and (root/'blocked.json').exists():
        previous = json.loads((root/'blocked.json').read_text())
        blocked = {key: value for key, value in previous.items()
                   if key.split('/')[0] not in args.methods} | blocked
    (root/'blocked.json').write_text(json.dumps(blocked, indent=2)+'\n')
    print(json.dumps(dict(started=datetime.now().astimezone().isoformat(), gpus=args.gpus,
                          evaluations=len(jobs), blocked=len(blocked))), flush=True)
    status_path = root/'status.json'
    def status(**values):
        status_path.write_text(json.dumps(values, indent=2)+'\n')
    summary_path = root / 'summary.json'
    results = json.loads(summary_path.read_text())['results'] if args.resume and summary_path.exists() else {}
    if args.resume:
        for key, config in jobs.items():
            saved = root / key / 'summary.json'
            if key not in results and saved.exists():
                run = json.loads((saved.parent / 'run.json').read_text())
                if run['config'] != config:
                    raise ValueError(f'Cannot reuse completed evaluation with changed config: {key}')
                results[key] = json.loads(saved.read_text())
    configs = {}
    for key in results:
        run = json.loads((root / key / 'run.json').read_text())
        if key in jobs and run['config'] != jobs[key]:
            raise ValueError(f'Completed result uses a different evaluation protocol/config: {key}')
        configs[key] = run['config']
    scoring = ThreadPoolExecutor(max_workers=1)
    pending = {}
    def score_job(folder, workspace):
        result = rescore(folder, score_workers=args.score_workers)
        shutil.rmtree(workspace)
        return result
    def harvest(wait=False):
        for key, future in list(pending.items()):
            if wait or future.done():
                results[key] = future.result()
                configs[key] = jobs[key]
                suite_summary(root, results, configs)
                del pending[key]
                print(json.dumps(dict(completed=key, phase='scored', table=results[key]['table'])), flush=True)
    try:
        selected = {key.split('/')[0] for key in jobs}
        kite = []
        if 'KITE' in selected:
            seen = set()
            for key, config in jobs.items():
                if key.split('/')[0] == 'KITE' and config['calibration'] not in seen:
                    kite.append(prepare_kite_run(config))
                    seen.add(config['calibration'])
        kv = prepare('KVComm', samples=1) if 'KVComm' in selected else []
        lanes = [[] for _ in args.gpus]
        # Separate KITE model calibrations; short KVComm jobs precede the second.
        if kite:
            lanes[0].append(('KITE', *kite[0]))
        lanes[-1].extend(('KVComm', *job) for job in kv)
        for job in kite[1:]:
            lanes[-1].append(('KITE', *job))
        def calibrations(gpu, jobs):
            for method, config_path, output in jobs:
                config = load_config(config_path)
                if output.exists():
                    report = json.loads(output.read_text())
                    if report.get('calibration_scope') == config['calibration_scope']:
                        print(f'Reusing calibration: {output}', flush=True)
                        continue
                command = ['-m', f'recipe.{method}.calibrate', str(config_path), str(output)]
                if method == 'KVComm':
                    command += ['--samples', '1', '--ratio', '0.5', '--alpha', '0.8']
                print(f'Calibrating {output} on GPU {gpu}', flush=True)
                child(command, gpu, output.with_suffix('.log'))
                print(f'Calibrated {output}', flush=True)
        status(phase='calibration', gpus=args.gpus, evaluations=len(jobs), blocked=len(blocked))
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(calibrations, gpu, lane) for gpu, lane in zip(args.gpus, lanes)]
            for future in futures:
                future.result()
        for index, (key, config) in enumerate(jobs.items(), 1):
            harvest()
            if key in results:
                continue
            started = time.time()
            status(phase='evaluation', current=key, index=index, total=len(jobs), started=started, pending_scoring=list(pending))
            folder = root/key
            workspace = folder/'.workers'
            workspace.mkdir(parents=True, exist_ok=args.resume)
            gpus = args.gpus
            workers = [workspace/f'worker-{rank}' for rank in range(len(gpus))]
            # Claims are ephemeral; completed predictions are durable. Rebuild a
            # snapshot before each launch so abandoned claims never strand work.
            claims = workspace/'claims'
            if claims.exists():
                shutil.rmtree(claims)
            claims.mkdir()
            owners = {}
            for worker in workers:
                batch_rows = records(worker/'batches.jsonl', repair=True)
                accounted = {sample for batch in batch_rows if batch['status'] == 'ok'
                             for sample in batch['ids']}
                prediction_path = worker/'predictions.jsonl'
                saved_rows = records(prediction_path, repair=True)
                durable = [row for row in saved_rows
                           if row['status'] == 'not_applicable'
                           or (row['status'] == 'ok' and row['id'] in accounted)]
                if len(durable) != len(saved_rows):
                    prediction_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = prediction_path.with_suffix('.jsonl.tmp')
                    with temporary.open('w') as stream:
                        for row in durable:
                            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                    temporary.replace(prediction_path)
                for row in durable:
                    if row['id'] in owners:
                        raise ValueError(f'Duplicate resumed prediction {row["id"]}: '
                                         f'{owners[row["id"]]} and {worker}')
                    owners[row['id']] = str(worker)
            completed_path = workspace/'completed.json'
            completed_path.write_text(json.dumps(sorted(owners))+'\n')
            with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
                futures = []
                for rank, gpu in enumerate(gpus):
                    worker = deepcopy(config)
                    worker['defer_scoring'] = True
                    worker['claim_directory'] = str(claims.resolve())
                    worker['claim_completed'] = str(completed_path.resolve())
                    config_path = workspace/f'worker-{rank}.yaml'
                    save_config(config_path, worker)
                    destination = workers[rank]
                    command = ['-m', 'latentcommbench.eval.runner', 'run', str(config_path), str(destination)]
                    if args.resume and destination.exists():
                        command.append('--resume')
                    futures.append(pool.submit(child,
                        command,
                        gpu, destination.with_suffix('.log')))
                for future in futures:
                    future.result()
            is_code = config['options']['benchmark'] in ('humaneval', 'mbpp')
            result = merge_workers(folder, workspace, workers, config, wall_seconds=time.time()-started,
                                   defer_scoring=is_code)
            if is_code:
                pending[key] = scoring.submit(score_job, folder, workspace)
                print(json.dumps(dict(inference_complete=key, phase='cpu_scoring',
                                      workers=args.score_workers, wall_seconds=time.time()-started)), flush=True)
            else:
                results[key] = result
                configs[key] = config
                suite_summary(root, results, configs)
                print(json.dumps(dict(completed=key, index=index, total=len(jobs),
                                      wall_seconds=time.time()-started, table=result['table'])), flush=True)
        status(phase='scoring', pending_scoring=list(pending), completed=len(results))
        harvest(wait=True)
        status(phase='complete_available', completed=len(results), blocked=len(blocked))
    except BaseException as error:
        status(phase='failed', error=repr(error), completed=len(results), blocked=len(blocked))
        raise
    finally:
        scoring.shutdown(wait=True)


if __name__ == '__main__':
    main()
