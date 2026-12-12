"""Fixed TextMAS output: single full-sequence forward at batch 1 versus 8."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, default=Path(
        'outputs/diagnostics/continuous_states/batch-sensitivity/TextMAS'))
    parser.add_argument('--output', type=Path, default=Path(
        'outputs/diagnostics/continuous_states/text-hidden-batch'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sample-id')
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = json.loads((args.source / 'run.json').read_text())['config']
    spec = config['agents']['receiver']
    with (args.source / 'predictions.jsonl').open() as stream:
        row = next(json.loads(line) for line in stream
                   if args.sample_id is None or json.loads(line)['id'] == args.sample_id)
    text = row['batch1']['prediction']
    tokenizer = AutoTokenizer.from_pretrained(spec['model'])
    tokens = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to(args.device)
    if tokens.shape[1] == 0:
        raise ValueError('Empty trajectory')
    args.output.mkdir(parents=True, exist_ok=False)
    model = AutoModelForCausalLM.from_pretrained(spec['model'],
        dtype=getattr(torch, spec['dtype']), attn_implementation='sdpa').to(args.device).eval()

    def forward(batch):
        ids = tokens.repeat(batch, 1)
        hidden = model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(ids.shape[1], device=args.device)[None].expand(batch, -1),
            use_cache=False, return_dict=True).last_hidden_state
        return hidden.float().cpu()

    reference = forward(1)[0]
    batched = forward(8)
    hidden = batched[0]
    norms = reference.norm(dim=-1)
    if (norms == 0).any():
        raise ValueError('Zero reference norm')
    l2 = (hidden-reference).norm(dim=-1)
    relative = l2 / norms
    cosine = torch.nn.functional.cosine_similarity(hidden, reference, dim=-1).clamp(-1, 1)
    metrics = dict(l2=l2, relative_l2=relative, cosine_distance=1-cosine)
    summary = dict(sample_id=row['id'], model=spec['model'], dtype=spec['dtype'],
        backend='sdpa', batches=[1, 8], tokens=tokens.shape[1],
        input='Saved batch=1 TextMAS final output, retokenized without special tokens or prompt; eight identical copies',
        computation='One causal full-sequence forward per batch size; no generation, no KV reuse, no padding',
        hidden='Final normalized last-layer hidden state at every input token',
        normalization='Per-token L2 difference divided by batch=1 same-token hidden norm; equal-token average',
        batch_copy_max_abs=float((batched-batched[:1]).abs().max()),
        metrics={key: dict(mean=float(v.mean()), median=float(v.median()),
                         p95=float(torch.quantile(v, .95)), maximum=float(v.max()))
                 for key, v in metrics.items()},
        reference_hidden_norm_mean=float(norms.mean()))
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (args.output/'trajectory.json').write_text(json.dumps(dict(id=row['id'], text=text,
        token_ids=tokens[0].cpu().tolist()), ensure_ascii=False, indent=2)+'\n')
    with (args.output/'per_token.jsonl').open('w') as stream:
        for i, token_id in enumerate(tokens[0].tolist()):
            record = dict(position=i, token_id=token_id, token=tokenizer.convert_ids_to_tokens(token_id),
                reference_hidden_norm=float(norms[i]), **{key:float(v[i]) for key,v in metrics.items()})
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
