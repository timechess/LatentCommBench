"""Cache sender-only drafts for shared post-training; never expose targets."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from latentcommbench.core import Task
from latentcommbench.core.prompts import fusion
from recipe.posttrain import digest


def specification(data, config, max_new_tokens=512):
    sender = config['agents']['sender']
    template = sender.get('options', {}).get('chat_template_kwargs', {})
    return dict(model=sender['model'], chat_template_kwargs=template,
                max_new_tokens=max_new_tokens, temperature=0,
                prompt_style='reasoning' if config['options'].get('mc_training') else 'unified',
                sources={split: digest(Path(data) / f'{split}.jsonl') for split in ('train', 'validation')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--queue-db', type=Path, help='Coordinator-owned shared work queue')
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('posttrain.yaml'))
    args = p.parse_args()
    from latentcommbench.config import load_config
    config = load_config(args.config)
    args.data = args.data or Path(config['shared_data'])
    args.output = args.output or Path(config['options']['draft_cache'])
    import torch
    from latentcommbench.eval.runner import build
    args.output.mkdir(parents=True, exist_ok=True)
    spec = specification(args.data, config, args.max_new_tokens)
    spec_path = args.output/'spec.json'
    if spec_path.exists():
        previous = json.loads(spec_path.read_text())
        if 'chat_template_kwargs' not in previous and 'enable_thinking' in previous:
            previous['chat_template_kwargs'] = {'enable_thinking': previous['enable_thinking']}
        if any(previous.get(k) != spec[k] for k in ('model', 'chat_template_kwargs', 'max_new_tokens', 'temperature', 'prompt_style')):
            raise ValueError('Draft generation settings differ; use a new output directory')
    if not args.queue_db:
        spec_path.write_text(json.dumps(spec, indent=2))
    manager = build(dict(recipe='recipe.baselines.recipe:Single', agents={'receiver': dict(
        model=spec['model'], device='cuda:0', dtype='bfloat16',
        options={'chat_template_kwargs': spec['chat_template_kwargs']})},
        options={'workflow': 'fusion'}))
    agent = manager.agents['receiver']
    eos = agent.model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    pending = []
    for split in ('train','validation'):
        dest = args.output/f'{split}.jsonl'
        existing = [json.loads(l) for l in dest.open()] if dest.exists() else []
        done = {r['id'] for r in existing}
        for line in (args.data/f'{split}.jsonl').open():
            row = json.loads(line)
            if row['id'] not in done:
                pending.append((split, row['id'], row['inputs']))
    start = time.time()
    queue = None
    if args.queue_db:
        import sqlite3, os
        from .draft_queue import claim, save
        queue = sqlite3.connect(args.queue_db, timeout=60)
        owner = str(os.getpid())
    def batches():
        if queue is not None:
            while batch := claim(queue, owner, args.batch_size):
                yield batch
        else:
            for offset in range(0, len(pending), args.batch_size):
                yield pending[offset:offset+args.batch_size]
    done = 0
    for batch in batches():
        if config['options'].get('mc_training'):
            from recipe.DraftKV.mc import prompt
            prompts = [prompt(Task(key, inputs), sender=True) for _,key,inputs in batch]
        else:
            prompts = [fusion(Task(key, inputs), inputs['benchmark']) for _,key,inputs in batch]
        agent.reset()
        ids = agent.prompt(prompts)
        prompt_ids = [row[mask].tolist() for row,mask in zip(ids, agent.input_mask.bool())]
        with torch.inference_mode():
            agent.step(input_ids=ids)
            texts = agent.generate(max_new_tokens=args.max_new_tokens, temperature=0, compact=True)
        completed_rows = []
        for (split,key,inputs), prompt, prompt_tokens, text, tokens, mask in zip(batch,prompts,prompt_ids,texts,agent.generated_ids,agent.generated_mask):
            row = dict(id=key, input_sha256=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest(),
                       prompt=prompt, prompt_ids=prompt_tokens, draft_ids=tokens[mask].tolist(), text=text,
                       terminated=bool(torch.isin(tokens[mask],tokens.new_tensor(eos)).any()))
            if queue is None:
                with (args.output/f'{split}.jsonl').open('a') as f:
                    f.write(json.dumps(row,ensure_ascii=False)+'\n')
            completed_rows.append(row)
        if queue is not None:
            save(queue, owner, completed_rows)
        done += len(batch)
        elapsed = time.time()-start
        progress = dict(completed_this_run=done,total_this_run=len(pending),elapsed_seconds=elapsed,
                        eta_seconds=elapsed/done*(len(pending)-done))
        if queue is None:
            (args.output/'progress.json').write_text(json.dumps(progress,indent=2))
        else:
            progress['queue_completed'], progress['queue_total'] = queue.execute(
                'SELECT count(result),count(*) FROM tasks').fetchone()
        print(json.dumps(progress),flush=True)
    if queue is not None:
        queue.close()
        return
    summary = {}
    for split in ('train','validation'):
        rows = [json.loads(l) for l in (args.output/f'{split}.jsonl').open()]
        expected = {json.loads(l)['id'] for l in (args.data/f'{split}.jsonl').open()}
        assert len(rows)==len(expected) and {r['id'] for r in rows}==expected
        summary[split] = dict(count=len(rows),terminated=sum(r['terminated'] for r in rows),sha256=digest(args.output/f'{split}.jsonl'))
    (args.output/'manifest.json').write_text(json.dumps(dict(status='complete',spec=spec,splits=summary),indent=2))
    print('Draft generation complete',flush=True)

if __name__ == '__main__':
    main()
