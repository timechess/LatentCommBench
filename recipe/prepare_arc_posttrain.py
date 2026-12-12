"""Prepare ARC-only receiver-guided targets and official Draft-KV sender drafts."""
from concurrent.futures import ThreadPoolExecutor
import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from latentcommbench.config import load_config, save_config

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1', help='Two distinct GPU indices')
    parser.add_argument('--traces-only', action='store_true',
                        help='Generate receiver-guided ARC traces on one GPU and defer Draft-KV drafts')
    parser.add_argument('--dense-config', type=Path, default=Path('recipe/DenseComm/posttrain.yaml'))
    parser.add_argument('--draft-config', type=Path, default=Path('recipe/DraftKV/posttrain.yaml'))
    parser.add_argument('--source', type=Path, default=Path('data/posttrain/arc-official'))
    parser.add_argument('--output', type=Path,
                        help='Receiver-guided trace directory; defaults to DenseComm shared_data')
    args=parser.parse_args()
    gpus=args.gpus.split(',')
    expected_gpus = 1 if args.traces_only else 2
    if len(gpus)!=expected_gpus or len(set(gpus))!=len(gpus) or not all(g.isdigit() for g in gpus):
        parser.error('Specify one GPU for --traces-only, otherwise two distinct GPU indices')
    dense_config=load_config(args.dense_config)
    draft_config=load_config(args.draft_config)
    source=args.source
    root=args.output or Path(dense_config['shared_data'])
    if not (source/'manifest.json').is_file():
        from recipe.DraftKV.mc import prepare
        prepare(source)
    root.mkdir(parents=True,exist_ok=True)
    work=root/'.workers';work.mkdir(exist_ok=True)
    config=dense_config
    config.update(training_data=str(source/'train.jsonl'),validation_data=str(source/'validation.jsonl'))
    save_config(work/'config.yaml',config)
    started=time.time()
    def wait_for_gpu(gpu):
        while True:
            raw=subprocess.check_output([
                'nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True)
            observed={int(index.strip()):(int(used.strip()),int(util.strip()))
                      for index,used,util in (line.split(',') for line in raw.splitlines())}
            used,util=observed[int(gpu)]
            if used<=4096 and util<=10:return
            print(f'GPU {gpu} busy ({used} MiB, {util}%); retrying in 10s',flush=True)
            time.sleep(10)
    def run(command,gpu,log):
        wait_for_gpu(gpu)
        with log.open('a') as f:
            subprocess.run([sys.executable,'-u',*command],check=True,stdout=f,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',
                    TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True'))
    cache=Path(draft_config['options']['draft_cache'])
    cache.mkdir(parents=True,exist_ok=True)
    from recipe.DraftKV.prepare_drafts import specification
    spec=specification(source,draft_config)
    spec_path=cache/'spec.json'
    if spec_path.exists():
        previous=json.loads(spec_path.read_text())
        if 'chat_template_kwargs' not in previous and 'enable_thinking' in previous:
            previous['chat_template_kwargs']={'enable_thinking':previous['enable_thinking']}
        if any(previous.get(k)!=spec[k] for k in ('model','chat_template_kwargs','max_new_tokens','temperature','prompt_style')):
            raise ValueError('Draft cache uses a different generation protocol')
    # The coordinator owns this file; queue workers only read/validate it.
    spec_path.write_text(json.dumps(spec,indent=2)+'\n')
    queue=cache/'.queue.sqlite'
    from recipe.DraftKV.draft_queue import initialize, export
    initialize(queue,source,cache)
    def drafts(gpu):
        run(['-m','recipe.DraftKV.prepare_drafts','--data',str(source),'--output',str(cache),
             '--batch-size','16','--queue-db',str(queue),'--config',str(args.draft_config)],gpu,root/f'drafts-gpu-{gpu}.log')
    def traces():
        if (root/'manifest.json').exists() and json.loads((root/'manifest.json').read_text()).get('status') == 'complete':
            action = 'done' if args.traces_only else 'joining drafts immediately'
            print(f'Reusing completed ARC traces; GPU {gpus[0]} {action}',flush=True)
            import shutil
            shutil.rmtree(work, ignore_errors=True)
            if not args.traces_only:
                drafts(gpus[0])
            return
        for split in ['train','validation']:
            run(['-m','recipe.DenseComm.train','traces',str(work/'config.yaml'),str(work/f'{split}.jsonl'),
                 '--split',split,'--batch-size','16'],gpus[0],root/'traces.log')
        counts={};rejections=[]
        for split in ['train','validation']:
            originals=[json.loads(l) for l in (source/f'{split}.jsonl').open()]
            rows={r['id']:r for r in map(json.loads,(work/f'{split}.jsonl').open())}
            rejected=[json.loads(l) for l in (work/f'{split}.rejected.jsonl').open()]
            rejections.extend(dict(r,split=split) for r in rejected)
            selected=[rows[r['id']] for r in originals if r['id'] in rows]
            for r in originals:
                if r['id'] in rows:assert rows[r['id']]['inputs']==r['inputs']
            counts[split]=len(selected)
            (root/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
        from collections import Counter
        rejection_counts=dict(Counter(r['reason'] for r in rejections))
        receiver=config['agents']['receiver']
        (root/'manifest.json').write_text(json.dumps(dict(status='complete',source=str(source),counts=counts,rejection_counts=rejection_counts,
            model=receiver['model'],chat_template_kwargs=receiver.get('options',{}).get('chat_template_kwargs',{}),
            temperature=0,max_new_tokens=config['training']['answer_tokens']-16,
            gold_guidance='final option only; training inputs unchanged',
            validation_policy='exclude wrong/missing/truncated traces in both splits; no answer-only fallback'),indent=2))
        import shutil
        shutil.rmtree(work)
        action = 'draft generation deferred' if args.traces_only else 'joining draft generation'
        print(f'GPU {gpus[0]}: traces complete; {action}',flush=True)
        if not args.traces_only:
            drafts(gpus[0])
    try:
        if args.traces_only:
            (root/'status.json').write_text(json.dumps(dict(status='generating_traces',started=started,
                workers={gpus[0]:Path(config['agents']['receiver']['model']).name+' guided ARC traces'})))
            traces()
            (root/'status.json').write_text(json.dumps(dict(status='traces_complete',seconds=time.time()-started)))
            return
        (root/'status.json').write_text(json.dumps(dict(status='generating',started=started,
            workers={gpus[0]:Path(config['agents']['receiver']['model']).name+' guided ARC traces',
                     gpus[1]:Path(draft_config['agents']['sender']['model']).name+' unguided DraftKV drafts'})))
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(traces),pool.submit(drafts,gpus[1])]
            for job in jobs:job.result()
        export(queue,cache)
        from recipe.DraftKV.prepare_drafts import digest
        summary={}
        for split in ['train','validation']:
            rows=[json.loads(l) for l in (cache/f'{split}.jsonl').open()]
            expected={json.loads(l)['id'] for l in (source/f'{split}.jsonl').open()}
            assert len(rows)==len(expected) and {r['id'] for r in rows}==expected
            summary[split]=dict(count=len(rows),terminated=sum(r['terminated'] for r in rows),sha256=digest(cache/f'{split}.jsonl'))
        (cache/'manifest.json').write_text(json.dumps(dict(status='complete',spec=json.loads((cache/'spec.json').read_text()),splits=summary),indent=2))
        queue.unlink()
        (root/'status.json').write_text(json.dumps(dict(status='complete',seconds=time.time()-started)))
    except BaseException as error:
        (root/'status.json').write_text(json.dumps(dict(status='failed',error=repr(error))))
        raise


if __name__=='__main__':main()
