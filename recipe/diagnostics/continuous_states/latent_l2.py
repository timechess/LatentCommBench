"""ARC-C: per-sample, per-step L2 between batch=1 and batch=8 latent recurrence."""
import json
from types import MethodType

import torch

from latentcommbench.eval.runner import build
from .common import parser, setup, write
from .normalization import normalize


@torch.inference_mode()
def trace(manager, tasks, *, decode=False):
    originals = []
    vectors, hidden, steps = [], [], []
    original_answer = manager.answer
    for name, agent in manager.agents.items():
        if name == 'receiver':
            continue
        original = agent.step
        originals.append((agent, original))
        def step(this, _original=original, _name=name, **kwargs):
            latent = kwargs.get('phase') == 'latent'
            if latent:
                vectors.append(kwargs['inputs_embeds'].detach().float().cpu().clone()[:, 0])
                steps.append(_name)
            result = _original(**kwargs)
            if latent:
                hidden.append(this.hidden.detach().float().cpu().clone()[:, 0])
            return result
        agent.step = MethodType(step, agent)
    if not decode:
        manager.answer = lambda *a, **k: [''] * len(tasks)
    try:
        predictions = manager.run(tasks)
    finally:
        manager.answer = original_answer
        for agent, original in originals:
            agent.step = original
    expected = 3 * manager.latent_steps
    if len(vectors) != expected or len(hidden) != expected:
        raise RuntimeError(f'Expected {expected} latent steps, found {len(vectors)}, {len(hidden)}')
    result = (torch.stack(vectors, 1), torch.stack(hidden, 1), steps)
    return (*result, predictions) if decode else result


@torch.inference_mode()
def main():
    args = parser(__doc__).parse_args()
    # Full groups are essential: never silently call a final smaller batch "8".
    if args.samples == 0 or args.samples % 8:
        raise ValueError('--samples must be a positive multiple of 8 (default 32)')
    args.shard_unit = 8
    config, examples = setup(args)
    manager = build(config)
    with (args.output / 'distances.jsonl').open('w') as stream:
        for offset in range(0, len(examples), 8):
            items = examples[offset:offset + 8]
            refs = [trace(manager, [ex.task]) for ex in items]
            batch, hidden, names = trace(manager, [ex.task for ex in items])
            reference = torch.cat([r[0] for r in refs])
            reference_hidden = torch.cat([r[1] for r in refs])
            delta = (batch - reference).norm(dim=-1)
            hdelta = (hidden - reference_hidden).norm(dim=-1)
            relative = delta / reference.norm(dim=-1).clamp_min(1e-12)
            cosine = torch.nn.functional.cosine_similarity(hidden, reference_hidden, dim=-1).clamp(-1, 1)
            for row, ex in enumerate(items):
                for step, name in enumerate(names):
                    stream.write(json.dumps(dict(id=ex.task.id, step=step + 1, agent=name,
                        agent_step=step % manager.latent_steps + 1, l2=float(delta[row, step]),
                        relative_l2=float(relative[row, step]), hidden_l2=float(hdelta[row, step]),
                        reference_hidden_norm=float(reference_hidden[row, step].norm()),
                        batch_hidden_norm=float(hidden[row, step].norm()),
                        hidden_cosine_similarity=float(cosine[row, step]))) + '\n')
            stream.flush()
            print(json.dumps(dict(completed=offset + 8, total=len(examples))), flush=True)
    summary = dict(method=args.method, batches=[1, 8],
          selected_layer=getattr(manager, 'layer', None),
          hidden_definition='final normalized hidden after each latent forward',
          grouping='fixed seeded sample order; groups of 8; no length sorting; no text generation')
    records = [json.loads(line) for line in (args.output / 'distances.jsonl').read_text().splitlines()]
    normalize(records, summary)
    (args.output / 'distances.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    write(args.output / 'summary.json', summary)


if __name__ == '__main__':
    main()
