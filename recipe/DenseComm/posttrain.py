"""DenseComm shared-input post-training: answer training from the Phase I checkpoint."""
import math

from recipe.posttrain import main, resolve_best


def steps(n_train, settings, world):
    task = math.ceil(n_train * settings['epochs'] / settings['effective_batch'])
    return task, task


def prepare(config, output, checkpoint, source, args, world, total):
    config['training_data'] = str(source / 'train.jsonl')
    config['validation_data'] = str(source / 'validation.jsonl')
    config['training']['max_steps'] = total
    config['checkpoints'] = {'align': str(checkpoint)}
    worker = ['-m', 'recipe.DenseComm.train', 'stage', str(output / 'config.yaml'), str(output / 'train')]
    return worker + ['--check'] if args.check else worker


if __name__ == '__main__':
    main('DenseComm', receiver_model=lambda c: c['agents']['receiver'], steps=steps,
         dependencies=lambda c, checkpoint: [checkpoint], prepare=prepare,
         resolve_checkpoint=lambda c: resolve_best('DenseComm', c, 'final.pt'))
