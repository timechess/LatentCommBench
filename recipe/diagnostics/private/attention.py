"""KVComm question-token attention to supporting and distractor documents on HotpotQA."""
import argparse
from pathlib import Path
import json

import torch

from latentcommbench.eval.runner import build
from .common import config_for, select_ratio, examples, write
from .evidence import Gold, RAW, annotate, public_annotation, CATEGORIES, RECEIVER


def fractions(mass):
    evidence = mass[0] + mass[1]
    return dict(zip(CATEGORIES, mass)) | dict(evidence_mass=evidence,
        support_within_evidence=mass[0] / evidence if evidence > 0 else None,
        distractor_within_evidence=mass[1] / evidence if evidence > 0 else None)


class QueryAttention:
    """Observe actual SDPA Q/K and masks; only recompute the diagnostic softmax."""
    def __init__(self, manager, annotation, query_scope='question'):
        self.manager, self.annotation = manager, annotation
        self.query_scope = query_scope
        self.pending, self.sums, self.counts = {}, {}, {}
        self.handles = []

    def __enter__(self):
        receiver = self.manager.agents['receiver']
        bridge = self.manager.bridges['select']
        depth = receiver.model.config.num_hidden_layers
        if receiver.model.config.model_type != 'qwen3' or bridge.mapping != list(range(depth)):
            raise ValueError('This diagnostic requires same-depth Qwen3 senders and receiver')
        source_labels = [row['labels'] for row in self.annotation['senders'].values()]
        self.labels = {}
        for layer in range(depth):
            prefix = sum(source_labels, []) if layer in bridge.selected else source_labels[0][:1]
            if len(prefix) != receiver.cache.get_seq_length(layer):
                raise ValueError(f'Layer {layer}: evidence provenance differs from actual cache length')
            self.labels[layer] = torch.tensor(prefix + [RECEIVER] * self.annotation['receiver']['prompt_tokens'],
                                              device=receiver.device, dtype=torch.long)
        for layer in receiver.model.model.layers:
            attn = layer.self_attn
            self.handles.append(attn.register_forward_pre_hook(self.pre, with_kwargs=True))
            self.handles.append(attn.q_norm.register_forward_hook(self.q_hook(attn.layer_idx)))
            self.handles.append(attn.register_forward_hook(self.post, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def pre(self, module, args, kwargs):
        hidden = kwargs.get('hidden_states', args[0] if args else None)
        if hidden.shape[0] != 1 or hidden.shape[1] != self.annotation['receiver']['prompt_tokens']:
            raise ValueError('Attention query must be one complete unpadded receiver prompt')
        if module.sliding_window is not None:
            raise ValueError('Sliding-window attention is not implemented in this observer')
        self.pending[module.layer_idx] = dict(mask=kwargs.get('attention_mask'),
                                              angles=kwargs['position_embeddings'])

    def q_hook(self, index):
        def capture(module, args, output):
            self.pending[index]['q'] = output.transpose(1, 2)
        return capture

    def post(self, module, args, kwargs, output):
        index = module.layer_idx
        item = self.pending.pop(index)
        q = item['q']
        cos, sin = item['angles']
        first, second = q.chunk(2, -1)
        q = q * cos.unsqueeze(1) + torch.cat((-second, first), -1) * sin.unsqueeze(1)
        key = kwargs['past_key_values'].layers[index].keys
        labels = self.labels[index]
        if len(labels) != key.shape[-2]:
            raise ValueError('Observed key length differs from token labels')
        selected = (self.annotation['receiver']['query_indices'] if self.query_scope == 'question'
                    else list(range(q.shape[-2])))
        total = q.new_zeros(4, dtype=torch.float32)
        heads, kvheads = q.shape[1], key.shape[1]
        # Chunk queries to keep attention instrumentation memory bounded on long prompts.
        for start in range(0, len(selected), 16):
            positions = torch.tensor(selected[start:start + 16], device=q.device)
            query = q.index_select(-2, positions).reshape(1, kvheads, heads // kvheads, len(positions), -1)
            logits = torch.einsum('bhgqd,bhkd->bhgqk', query.float(), key.float()) * module.scaling
            mask = item['mask']
            if mask is not None:
                mask = mask.index_select(-2, positions)[..., :key.shape[-2]].unsqueeze(2)
                logits = logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else logits + mask.float()
            else:
                past = len(labels) - q.shape[-2]
                allowed = torch.arange(len(labels), device=q.device)[None] <= past + positions[:, None]
                logits.masked_fill_(~allowed[None, None, None], -torch.inf)
            probabilities = logits.softmax(-1)
            for category in range(4):
                # Sum keys by category, average query heads within KV groups and KV
                # heads, then sum question query tokens. Counts are saved separately.
                total[category] += (probabilities * (labels == category)[None, None, None, None])\
                    .sum(-1).mean((0, 1, 2)).sum()
        self.sums[index], self.counts[index] = total, len(selected)

    def result(self):
        result = []
        for i in sorted(self.sums):
            mass = (self.sums[i] / self.counts[i]).cpu().tolist()
            if abs(sum(mass) - 1) > 1e-5:
                raise ValueError(f'Layer {i}: attention mass does not sum to one')
            result.append(dict(layer=i, retained=i in self.manager.bridges['select'].selected,
                               query_tokens=self.counts[i], **fractions(mass)))
        return result


@torch.inference_mode()
def collect(manager, example, annotation, scope='question'):
    manager.reset()
    try:
        manager.prepare_evidence([example.task])
        with QueryAttention(manager, annotation, scope) as probe:
            manager.prepare('receiver', [example.task], skip_logits=True)
        return probe.result()
    finally:
        manager.reset()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--samples', type=int, default=32, help='0: all HotpotQA evaluation examples')
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--query-scope', choices=['question', 'prompt'], default='question')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    configs, selections = {}, {}
    for ratio in (.5, 1.):
        config = config_for('KVComm', args.device, 1)
        selections[ratio], calibration = select_ratio(config, ratio)
        configs[ratio] = config
    items = examples(configs[.5], args.samples)
    gold = Gold(args.raw)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'run.json', dict(configs=configs, arguments=vars(args), ids=[e.task.id for e in items],
          support_definition='document-level official supporting_facts titles', query_scope=args.query_scope,
          attention='actual SDPA trajectory; diagnostic FP32 QK softmax; no backend substitution'))
    write(args.output / 'calibration.json', calibration)
    manager = build(configs[.5])
    totals = {ratio: {} for ratio in configs}
    with (args.output / 'annotations.jsonl').open('w') as annotations, \
         (args.output / 'attention.jsonl').open('w') as records:
        for number, ex in enumerate(items, 1):
            annotation = annotate(manager, ex.task, gold.supporting_titles(ex.task))
            annotations.write(json.dumps(public_annotation(annotation), ensure_ascii=False) + '\n')
            for ratio in configs:
                manager.bridges['select'].selected = set(selections[ratio]['actual_layers'])
                layers = collect(manager, ex, annotation, args.query_scope)
                records.write(json.dumps(dict(id=ex.task.id, ratio=ratio, layers=layers)) + '\n')
                for row in layers:
                    aggregate = totals[ratio].setdefault(row['layer'], dict(sum=[0.] * 4, count=0,
                                                                          sample_sum=[0.] * 4, retained=row['retained']))
                    for i, key in enumerate(CATEGORIES):
                        aggregate['sum'][i] += row[key] * row['query_tokens']
                        aggregate['sample_sum'][i] += row[key]
                    aggregate['count'] += row['query_tokens']
            records.flush()
            annotations.flush()
            print(json.dumps(dict(completed=number, total=len(items))), flush=True)
    results = []
    for ratio, layers in totals.items():
        for layer, row in layers.items():
            results.append(dict(ratio=ratio, layer=layer, retained=row['retained'], query_tokens=row['count'],
                                **fractions([v / row['count'] for v in row['sum']]),
                                sample_mean=fractions([v / len(items) for v in row['sample_sum']])))
    write(args.output / 'summary.json', dict(method='KVComm', samples=len(items), selections=selections,
          query_scope=args.query_scope, layers=results,
          aggregation='question-token-weighted mean; equal-sample mean additionally supplied',
          zero_evidence='conditional ratios are null where support+distractor attention mass is zero',
          latency='Not measured: attention observation only, no final answer generation'))


if __name__ == '__main__':
    main()
