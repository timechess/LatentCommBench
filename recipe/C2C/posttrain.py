"""C2C shared-input post-training from a completed C2C pretraining checkpoint."""
import json
import math
from pathlib import Path

from latentcommbench.config import load_config
from recipe.posttrain import main


def resolve_checkpoint(config):
    """Newest completed pretraining run whose model pair matches this config."""
    names = {role: Path(config['model'][role]).name for role in ('sender', 'receiver')}
    found = []
    for path in Path('outputs/pretraining/C2C').glob('**/best'):
        saved = path / 'config.yaml'
        done = path.parent / 'completed.json'
        if (done.exists() and not json.loads(done.read_text()).get('check')
                and saved.exists() and (path / 'projector_0.pt').exists()):
            origin = load_config(saved).get('model', {})
            if all(Path(origin.get(role, '')).name == names[role] for role in names):
                found.append(path)
    return max(found, key=lambda p: p.stat().st_mtime) if found else 'outputs/pretraining/C2C/NO_COMPLETED_MATCHING_CHECKPOINT'


def steps(n_train, settings, world):
    # The native loader ends every epoch with a partial update.
    accumulation = settings['effective_batch'] // (world * settings['micro_batch'])
    total = math.ceil(math.ceil(n_train / world) / settings['micro_batch'] / accumulation) * settings['epochs']
    return total, total


def check(config, checkpoint, source, pools):
    layers = json.loads(Path(config['model']['receiver'], 'config.json').read_text())['num_hidden_layers']
    for i in range(layers):
        if not (checkpoint / f'projector_{i}.pt').exists():
            raise FileNotFoundError(f'Missing native C2C projector_{i}.pt in {checkpoint}')


def prepare(config, output, checkpoint, source, args, world, total):
    settings = config['training']
    settings['gradient_accumulation'] = settings['effective_batch'] // (world * settings['micro_batch'])
    config['posttraining_checkpoint'] = str(checkpoint)
    config['data'] = {'shared_train': str(source / 'train.jsonl'), 'shared_validation': str(source / 'validation.jsonl')}
    config['output']['directory'] = str(output)
    config['runtime']['check'] = args.check
    if args.check:
        settings.update(micro_batch=1, gradient_accumulation=1)
        config['output'].update(eval_steps=1)
    return ['-m', 'recipe.C2C.pretrain', '--worker', str(output / 'config.yaml')]


if __name__ == '__main__':
    main('C2C', receiver_model=None, steps=steps, check=check,
         dependencies=lambda c, checkpoint: [checkpoint], prepare=prepare, resolve_checkpoint=resolve_checkpoint)
