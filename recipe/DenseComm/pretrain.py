"""One-command DenseComm Phase-I (cache reconstruction) pretraining."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from latentcommbench.config import load_config, save_config

ROOT = Path(__file__).resolve().parents[2]


def conversation(row, index):
    messages = []
    for message in row.get('conversations') or []:
        role = {'human': 'user', 'gpt': 'assistant'}.get(message.get('from'), message.get('from'))
        text = message.get('value')
        if role not in ('system', 'user', 'assistant') or not isinstance(text, str):
            raise ValueError('Unsupported conversation message')
        if text.strip():
            messages.append(dict(role=role, content=text))
    if len(messages) < 2 or messages[-1]['role'] != 'assistant' or messages[-2]['role'] != 'user':
        raise ValueError('A conversation must end in a user/assistant pair')
    return dict(id=f'openhermes/{index}',
                inputs=dict(question=messages[-2]['content'], messages=messages[:-1], benchmark='openhermes'),
                metadata=dict(benchmark='openhermes', source_id=f'openhermes/{index}', source_split='train',
                              instruction_source=str(row.get('source') or 'unknown'),
                              category=str(row.get('category') or 'unknown')))


def prepare(data):
    """Write the first N valid histories as train and the next distinct ones as validation."""
    target = ROOT / data['prepared']
    if (target / 'manifest.json').exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    raw = json.loads((ROOT / data['source']).read_text())
    limit = {'train': data['train_examples'], 'validation': data['validation_examples']}
    counts, seen = dict.fromkeys(limit, 0), set()
    with (target / 'train.jsonl').open('w') as train, (target / 'validation.jsonl').open('w') as validation:
        streams = dict(train=train, validation=validation)
        for index, entry in enumerate(raw):
            try:
                row = conversation(entry, index)
            except ValueError:
                continue
            fingerprint = hashlib.sha256(json.dumps(row['inputs']['messages'], sort_keys=True).encode()).hexdigest()
            # Train takes the first N valid histories; validation only takes histories unseen in train.
            if counts['train'] < limit['train']:
                split = 'train'
            elif fingerprint not in seen:
                split = 'validation'
            else:
                continue
            seen.add(fingerprint)
            row['metadata']['split'] = split
            row['id'] = f'{split}/{row["id"]}'
            row['target'] = {}  # Phase I supervises caches, not answer tokens.
            streams[split].write(json.dumps(row, ensure_ascii=False) + '\n')
            counts[split] += 1
            if counts['validation'] == limit['validation']:
                break
    if counts != limit:
        raise ValueError(f'OpenHermes yielded {counts}, expected {limit}')
    (target / 'manifest.json').write_text(json.dumps(counts))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('pretrain.yaml'))
    parser.add_argument('--gpus')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true', help='Two-update smoke run')
    args = parser.parse_args()
    config = load_config(args.config)
    runtime = config.pop('runtime')
    gpus = args.gpus or runtime['gpus']
    data = prepare(config.pop('data'))
    root = config.pop('output')['root']
    output = args.output or ROOT / root / datetime.now().strftime('%Y%m%d-%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    config['training_data'], config['validation_data'] = str(data / 'train.jsonl'), str(data / 'validation.jsonl')
    save_config(output / 'config.yaml', config)
    world = len(gpus.split(','))
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={world}',
           '-m', 'recipe.DenseComm.train', 'stage', str(output / 'config.yaml'), str(output / 'train')]
    if args.check:
        cmd.append('--check')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, PYTHONUNBUFFERED='1',
               TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS=str(runtime.get('omp_threads', 4)),
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    if runtime.get('nccl_p2p_disable', False):
        env['NCCL_P2P_DISABLE'] = '1'
    print(f'Log: {output}/train.log', flush=True)
    with (output / 'train.log').open('w') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
