"""Prepare model-wide KITE or per-benchmark KVComm calibration, optionally run it."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import subprocess
import sys

from latentcommbench.config import load_config, save_config
from latentcommbench.data import read
from latentcommbench.eval.runner import evaluation_runs


def examples(config):
    senders = tuple(name for name in config['agents'] if name != 'receiver')
    rows = list(read(config['calibration_data'], senders=senders))
    protocol = config.get('calibration_protocol', {})
    if not rows:
        raise ValueError('Calibration requires at least one example')
    if protocol.get('source') != 'evaluation_inputs' and any(
            row.metadata['split'] != 'train' for row in rows):
        raise ValueError('Use training data or explicitly declared evaluation-input calibration')
    benchmark = config.get('calibration_scope', {}).get('benchmark')
    if benchmark and any(row.metadata['benchmark'] != benchmark for row in rows):
        raise ValueError('Calibration examples must match the configured benchmark')
    if protocol.get('source') == 'evaluation_inputs' and any(row.target for row in rows):
        raise ValueError('Evaluation-input calibration files must omit reference answers')
    return rows


def prepare(method, *, samples, setting=None, benchmark=None):
    if method == 'KITE':
        return prepare_kite(setting=setting)
    suite = load_config(f'recipe/{method}/config.yaml')
    if setting:
        if setting not in suite['matrix']['settings']:
            raise ValueError(f'{method} does not evaluate {setting}')
        suite['matrix']['settings'] = [setting]
    prepared = []
    for config in evaluation_runs(suite).values():
        scope = config['calibration_scope']
        if benchmark and scope['benchmark'] != benchmark:
            continue
        source = Path(config['data'][0])
        rows = [json.loads(line) for line in source.open()]
        picked = random.Random(scope['seed']).sample(rows, min(samples, len(rows)))
        if not picked:
            raise ValueError(f'Empty calibration source: {source}')
        data = Path('data/calibration') / scope['setting'] / scope['pair'] / f"{scope['benchmark']}-s{scope['seed']}.jsonl"
        data.parent.mkdir(parents=True, exist_ok=True)
        with data.open('w') as stream:
            for row in picked:
                stream.write(json.dumps(dict(id=row['id'], inputs=row['inputs'], target={},
                                             metadata=row['metadata']), ensure_ascii=False)+'\n')
        output = Path(config.pop('calibration'))
        config['calibration_data'] = str(data)
        config['calibration_protocol'] = dict(source='evaluation_inputs', source_path=str(source),
            samples=len(picked), seed=scope['seed'], references_removed=True,
            retained_in_evaluation=True, selection='uniform_without_replacement')
        path = output.with_suffix('.yaml')
        save_config(path, config)
        prepared.append((path, output))
    if not prepared:
        raise ValueError('No matching benchmark')
    return prepared


def prepare_kite(*, setting=None):
    from huggingface_hub import hf_hub_download
    raw = Path('data/raw/medqa/train.jsonl')
    if not raw.exists():
        downloaded = hf_hub_download('GBaker/MedQA-USMLE-4-options',
            'phrases_no_exclude_train.jsonl', repo_type='dataset',
            revision='0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18')
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(Path(downloaded).read_bytes())
    medical = []
    for index, row in enumerate(map(json.loads, raw.open())):
        medical.append(dict(id=f'train/medqa/{index}',
            inputs=dict(question=row['question'], choices=row['options']), target={},
            metadata=dict(benchmark='medqa', split='train')))
    math = list(map(json.loads, Path('data/eval/gsm8k/train.jsonl').open()))
    rng = random.Random(42)
    selected = rng.sample(medical, 300) + rng.sample(math, 50)
    data = Path('data/calibration/KITE/medqa300-gsm8k50-s42.jsonl')
    data.parent.mkdir(parents=True, exist_ok=True)
    with data.open('w') as stream:
        for row in selected:
            # Prompts pick the answer format from inputs['benchmark']; the calibration config sets none.
            inputs = dict(row['inputs'], benchmark=row['metadata']['benchmark'])
            stream.write(json.dumps(dict(id=row['id'], inputs=inputs, target={},
                                         metadata=row['metadata']), ensure_ascii=False)+'\n')
    sizes = ['1.7B'] if setting == 'shared' else ['4B'] if setting == 'private' else ['1.7B', '4B']
    prepared = []
    for size in sizes:
        config = deepcopy(load_config('recipe/KITE/calibration.yaml'))
        for spec in config['agents'].values():
            spec['model'] = f'models/Qwen3-{size}'
        config['calibration_scope'] = dict(model=f'Qwen3-{size}', seed=42,
                                          protocol='model-wide-medqa300-gsm8k50')
        config['calibration_protocol'] = dict(source='training_inputs',
            medqa_samples=300, gsm8k_samples=50, seed=42, references_removed=True,
            medqa_repo='GBaker/MedQA-USMLE-4-options',
            medqa_revision='0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18',
            note='Paper specifies pool composition; exact published example IDs unavailable')
        config['calibration_data'] = str(data)
        output = Path(f'outputs/KITE/calibration/{size}-s42.json')
        path = output.with_suffix('.yaml')
        save_config(path, config)
        prepared.append((path, output))
    return prepared



def prepare_kite_run(config):
    """Materialize model-wide KITE calibration for an expanded evaluation run."""
    config = deepcopy(config)
    output = Path(config.pop('calibration'))
    scope = config['calibration_scope']
    config['seed'] = scope['seed']
    config['options']['seed'] = scope['seed']
    data = Path('data/calibration/KITE/medqa300-gsm8k50-s42.jsonl')
    if not data.exists():
        # Reuse the canonical data construction; its returned Qwen configs are irrelevant here.
        prepare_kite()
    config.pop('data', None)
    for key in ('warmup', 'batch_size', 'max_batch_tokens', 'qa_answer_line',
                'setting', 'domain', 'domain_reference', 'protocol'):
        config.pop(key, None)
    config['options'] = dict(config['options'], benchmark=None, selected=[0])
    config['calibration_data'] = str(data)
    config['calibration_protocol'] = dict(
        source='training_inputs', medqa_samples=300, gsm8k_samples=50, seed=scope['seed'],
        references_removed=True, medqa_repo='GBaker/MedQA-USMLE-4-options',
        medqa_revision='0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18',
        note='Paper specifies pool composition; exact published example IDs unavailable')
    path = output.with_suffix('.yaml')
    save_config(path, config)
    return path, output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['KITE', 'KVComm'])
    parser.add_argument('--samples', type=int, help='KVComm sample count (default 1); KITE uses fixed 300+50')
    parser.add_argument('--setting', choices=['shared', 'private'])
    parser.add_argument('--benchmark')
    parser.add_argument('--run', action='store_true', help='Run calibration after preparing inputs/configs')
    args = parser.parse_args()
    if args.method == 'KITE' and (args.samples is not None or args.benchmark):
        parser.error('KITE uses model-wide 300 MedQA + 50 GSM8K calibration, not a benchmark/sample override')
    args.samples = 1 if args.samples is None else args.samples
    if args.samples < 1:
        parser.error('--samples must be positive')
    for config, output in prepare(args.method, samples=args.samples, setting=args.setting, benchmark=args.benchmark):
        print(f'{config} -> {output}', flush=True)
        if args.run:
            command = [sys.executable, '-m', f'recipe.{args.method}.calibrate', str(config), str(output)]
            if args.method == 'KVComm':
                command += ['--samples', str(args.samples), '--ratio', '0.5', '--alpha', '0.8']
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
