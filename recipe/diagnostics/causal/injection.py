"""Experiment B driver: injection statistics and per-layer swap KL on a finished run.py directory."""
import argparse
import json
from pathlib import Path

import torch

from latentcommbench.eval.runner import build
from .follow import examples_by_id
from .intervention import SWAP, transform
from .measure import kl_tokens, summarize
from .probe import Probe
from .replay import capture, replay

INJECTED = ('C2C', 'DenseComm', 'DraftKV')


def analyse_batch(manager, method, tasks, state, y, valid, rows, *, seed):
    """Probe statistics at fixed U plus single-layer swap KL for one batch; returns (probe rows, swap rows)."""
    receiver = manager.agents['receiver']
    probe = Probe(manager, method, state, valid, seed=seed)
    layers, static = probe.layers(), probe.static()
    if len({source for _, source in layers}) != len(layers):
        raise ValueError('Two receiver layers share one source layer; single-layer swap is ambiguous')
    with probe:
        reference = replay(manager, method, tasks, state, state.message, seed=0, forced=(y, valid),
                           around=probe.around)
    swaps = []
    for layer, source in layers:
        if method == 'C2C' and not any(static[layer].values()):
            continue  # both gates closed: the layer injects nothing, so its swap KL is exactly zero
        message = transform(state.message, 'swap', state.ids, rows, seed=seed, swap=SWAP[method], layers={source})
        forced = replay(manager, method, tasks, state, message, seed=0, forced=(y, valid))
        kl = kl_tokens(receiver.model.lm_head, reference, forced)
        for sample, row in zip(state.ids, summarize(kl, valid, receiver.tokenizer, y), strict=True):
            swaps.append(dict(id=sample, layer=layer, **row))
    return probe, swaps


def responses(audit, ids, pad):
    """Matched responses saved by run.py as padded token ids and a validity mask."""
    saved = {}
    for line in (audit / 'predictions.jsonl').open():
        row = json.loads(line)
        if row['condition'] == 'matched':
            saved[row['id']] = row['token_ids']
    width = max(len(saved[i]) for i in ids)
    y = torch.tensor([saved[i] + [pad] * (width - len(saved[i])) for i in ids])
    valid = torch.tensor([[True] * len(saved[i]) + [False] * (width - len(saved[i])) for i in ids])
    return y, valid


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path, help='finished run.py output of C2C, DenseComm or DraftKV')
    parser.add_argument('--device', default=None, help='override the device stored in run.json')
    args = parser.parse_args()
    run = json.loads((args.audit / 'run.json').read_text())
    method, seed = run['arguments']['method'], run['arguments']['seed']
    if method not in INJECTED:
        raise ValueError('Experiment B covers the learned interfaces only')
    config = run['config']
    if args.device:
        for spec in config['agents'].values():
            spec['device'] = args.device
    manager = build(config)
    receiver = manager.agents['receiver']
    examples = examples_by_id()
    static = None
    with (args.audit / 'injection.jsonl').open('x') as probe_file, (args.audit / 'layer_swap.jsonl').open('x') as swap_file:
        for dataset, entry in run['layout'].items():
            manager.benchmark = dataset
            for index, ids in enumerate(entry['batches']):
                tasks = [examples[i].task for i in ids]
                rows = [ids.index(entry['donors'][i]) for i in ids]
                y, valid = responses(args.audit, ids, receiver.tokenizer.pad_token_id)
                y, valid = y.to(receiver.device), valid.to(receiver.device)
                state = capture(manager, method, tasks)
                probe, swaps = analyse_batch(manager, method, tasks, state, y, valid, rows, seed=seed)
                static = static or probe.static()
                for row in probe.records():
                    probe_file.write(json.dumps(dict(dataset=dataset, **row)) + '\n')
                for row in swaps:
                    swap_file.write(json.dumps(dict(dataset=dataset, **row)) + '\n')
                probe_file.flush()
                swap_file.flush()
                print(json.dumps(dict(dataset=dataset, batch=index + 1, batches=len(entry['batches']),
                                      max_recompute_error=max(probe.errors.values()))), flush=True)
    (args.audit / 'static.json').write_text(json.dumps(static, indent=2) + '\n')


if __name__ == '__main__':
    main()
