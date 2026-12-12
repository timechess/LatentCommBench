"""Mode-1 causal audit: matched/matched'/zero/gaussian/swap on three datasets, plus teacher-forced KL (exp. A)."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import zlib

import torch

from latentcommbench.config import load_config
from latentcommbench.eval.metrics import score
from latentcommbench.eval.runner import build, evaluation_runs
from recipe.diagnostics.continuous_states.common import write
from . import plan
from .intervention import CONDITIONS, METHODS, SWAP, transform
from .measure import kl_tokens, summarize
from .replay import Forced, capture, replay

FORCED = ('matched', 'zero', 'gaussian', 'swap')


def configure(args):
    """Main-experiment configuration (shared setting) of the method; benchmark is switched per dataset."""
    source = args.suite or f'recipe/{args.method}/config.yaml'
    suite = load_config(source)
    if suite['recipe'].split('.')[1] != args.method:
        raise ValueError('Evaluation suite does not match --method')
    config = next(c for c in evaluation_runs(suite).values()
                  if c['setting'] == 'shared' and c['options']['benchmark'] == 'arc')
    for spec in config['agents'].values():
        spec['device'] = args.device
    config.update(batch_size=args.batch_size, max_batch_tokens=0)
    config['options']['max_new_tokens'] = args.max_new_tokens
    if args.method in ('C2C', 'DenseComm', 'DraftKV'):
        link = next(iter(config['checkpoints']))
        checkpoint = Path(args.checkpoint or config['checkpoints'][link])
        if not checkpoint.is_file():
            raise FileNotFoundError(f'{args.method} checkpoint is unavailable: {checkpoint}')
        config['checkpoints'][link] = str(checkpoint.resolve())
    elif args.checkpoint:
        raise ValueError('Training-free methods do not take a checkpoint')
    return config


def condition_seed(seed, condition):
    return zlib.crc32(f'{seed}:{condition}'.encode())


def message_for(method, state, condition, rows, seed, layers=None):
    return transform(state.message, condition, state.ids, rows, seed=seed, swap=SWAP.get(method, 'travel'),
                     latent_masks=state.latent_masks, layers=layers)


def forced_floor(manager, method, tasks, state, y, valid, seed, generator):
    """Matched teacher-forced pass with the batch rows shuffled: pure numerical noise."""
    perm = torch.randperm(len(tasks), generator=generator).tolist()
    inverse = torch.argsort(torch.tensor(perm)).tolist()
    shuffled = state.select(perm)
    out = replay(manager, method, [tasks[i] for i in perm], shuffled, shuffled.message, seed=seed,
                 forced=(y[perm], valid[perm]))
    return Forced(out.first[inverse], out.hidden[inverse])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='questions per dataset for calibration; 0 keeps 256/128/128')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--suite', type=Path, help='Use evaluation.yaml from recipe.train_shared')
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--skip-kl', action='store_true')
    args = parser.parse_args()
    if int(os.environ.get('DIAGNOSTIC_WORLD', '1')) != 1:
        raise RuntimeError('Sharding is unsupported here: donors and the paired metrics need one process per method')
    config = configure(args)
    sizes ={k: min(v, args.limit) for k, v in plan.SIZES.items()} if args.limit else plan.SIZES
    data = plan.select(args.seed, sizes)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    manager = build(config)
    receiver = manager.agents['receiver']
    head = receiver.model.lm_head
    generator = torch.Generator().manual_seed(args.seed)
    seeds = {c: condition_seed(args.seed, c) for c in CONDITIONS}
    layout, started = {}, perf_counter()
    with (args.output / 'predictions.jsonl').open('w') as predictions, \
         (args.output / 'kl.jsonl').open('w') as kl_file, (args.output / 'batches.jsonl').open('w') as batch_file, \
         (args.output / 'drafts.jsonl').open('w') as drafts:
        for dataset, examples in data.items():
            manager.benchmark = dataset
            ordered = plan.order(manager, examples)
            donors = plan.donor_map(ordered)
            groups = plan.batches(ordered, args.batch_size)
            layout[dataset] = dict(ids=[ex.task.id for ex in ordered], donors=donors,
                                   batches=[[ex.task.id for ex in g] for g in groups])
            for index, group in enumerate(groups):
                tasks, ids = [ex.task for ex in group], [ex.task.id for ex in group]
                rows = plan.donor_rows(group, donors)
                state = capture(manager, args.method, tasks)
                runs = {}
                for condition in CONDITIONS:
                    message = message_for(args.method, state, condition, rows, args.seed)
                    texts, y, valid = replay(manager, args.method, tasks, state, message, seed=seeds[condition])
                    runs[condition] = (y, valid)
                    for ex, text, y_row, ok in zip(group, texts, y, valid, strict=True):
                        extra = dict(token_ids=y_row[ok].tolist()) if condition == 'matched' else {}
                        predictions.write(json.dumps(dict(
                            id=ex.task.id, dataset=dataset, condition=condition, prediction=text,
                            accuracy=score(ex, text)['accuracy'], batch=index, **extra), ensure_ascii=False) + '\n')
                if state.draft_ids is not None:
                    for sample, row, ok in zip(ids, state.draft_ids, state.draft_mask):
                        drafts.write(json.dumps(dict(id=sample, text=receiver.tokenizer.decode(row[ok]))) + '\n')
                batch_file.write(json.dumps(dict(
                    dataset=dataset, batch=index, ids=ids, donor_ids=[ids[r] for r in rows],
                    message_tokens=state.message.tensors['mask'].sum(-1).tolist(),
                    elapsed_s=perf_counter() - started)) + '\n')
                if not args.skip_kl:
                    y, valid = runs['matched']
                    forced = {c: replay(manager, args.method, tasks, state,
                                        message_for(args.method, state, c, rows, args.seed),
                                        seed=seeds['matched'], forced=(y, valid)) for c in FORCED}
                    forced['floor'] = forced_floor(manager, args.method, tasks, state, y, valid,
                                                   seeds['matched'], generator)
                    for condition in (*FORCED[1:], 'floor'):
                        kl = kl_tokens(head, forced['matched'], forced[condition])
                        for sample, row in zip(ids, summarize(kl, valid, receiver.tokenizer, y), strict=True):
                            kl_file.write(json.dumps(dict(id=sample, dataset=dataset, condition=condition, **row)) + '\n')
                for handle in (predictions, kl_file, batch_file, drafts):
                    handle.flush()
                print(json.dumps(dict(dataset=dataset, batch=index + 1, batches=len(groups),
                                      elapsed_s=perf_counter() - started)), flush=True)
                del state, runs
    write(args.output / 'run.json', dict(
        config=config, arguments=vars(args), sizes=sizes, layout=layout, condition_seeds=seeds,
        elapsed_s=perf_counter() - started,
        notes=dict(
            order='per dataset, ascending receiver-prompt token length, ties by id; adjacent pairs swap donors',
            swap=SWAP.get(args.method, 'latent ordinal slots'),
            kl='temperature 0.6 softmax, no top-p; floor = matched pass with shuffled batch rows')))


if __name__ == '__main__':
    main()
