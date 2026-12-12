"""Joint ARC-C hidden drift and answer flips from the same batch=1/8 forwards."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil

from .common import write


def summarize(rows, method):
    if len({r['id'] for r in rows}) != len(rows) or not rows:
        raise ValueError('Duplicate or empty sample set')
    valid = [r for r in rows if r['batch1']['answer'] is not None and r['batch8']['answer'] is not None]
    flips = [r for r in valid if r['batch1']['answer'] != r['batch8']['answer']]
    return dict(method=method, benchmark='ARC-C', samples=len(rows), seed=42, batches=[1,8],
        valid_answer_pairs=len(valid), answer_flips=len(flips),
        answer_flip_rate=len(flips)/len(valid) if valid else None,
        batch1_parse_failures=sum(r['batch1']['answer'] is None for r in rows),
        batch8_parse_failures=sum(r['batch8']['answer'] is None for r in rows),
        answer_or_parse_status_changes=sum(r['batch1']['answer'] != r['batch8']['answer'] for r in rows),
        definition='Flip compares parsed final options among pairs with two valid answers; '
                   'Parse failures are counted separately. Raw text differences are not flips.',
        decoding=dict(mode='greedy',temperature=0.0,top_p=1.0),
        scope='End-to-end batch sensitivity: full method workflow and final decoding; '
              'greedy argmax at every text generation step, including all TextMAS senders')


def worker(args):
    import torch
    from latentcommbench.eval.runner import build
    from latentcommbench.eval.metrics import choice
    from .common import setup
    from .latent_l2 import trace
    from .normalization import normalize
    args.shard_unit=8
    args.greedy=True
    config, examples=setup(args)
    manager=build(config)
    records=[]
    latent_records=[]
    with torch.inference_mode(), (args.output/'predictions.jsonl').open('w') as stream:
        for offset in range(0,len(examples),8):
            group=examples[offset:offset+8]
            if len(group)!=8:
                raise ValueError('Require complete groups of eight')
            if args.method == 'TextMAS':
                singleton=[manager.run([ex.task])[0] for ex in group]
                batched=manager.run([ex.task for ex in group])
            else:
                refs=[trace(manager,[ex.task],decode=True) for ex in group]
                _, hidden, names, batched=trace(manager,[ex.task for ex in group],decode=True)
                singleton=[ref[3][0] for ref in refs]
                reference=torch.cat([ref[1] for ref in refs])
                assert all(ref[2] == names for ref in refs)
                delta=(hidden-reference).norm(dim=-1)
                ref_norm=reference.norm(dim=-1)
                batch_norm=hidden.norm(dim=-1)
                cosine=torch.nn.functional.cosine_similarity(hidden,reference,dim=-1).clamp(-1,1)
                for row,ex in enumerate(group):
                    for t,name in enumerate(names):
                        latent_records.append(dict(id=ex.task.id,step=t+1,agent=name,agent_step=t%40+1,
                            hidden_l2=float(delta[row,t]),reference_hidden_norm=float(ref_norm[row,t]),
                            batch_hidden_norm=float(batch_norm[row,t]),hidden_cosine_similarity=float(cosine[row,t])))
            for ex,one,eight in zip(group,singleton,batched,strict=True):
                row=dict(id=ex.task.id)
                for key,text in [('batch1',one),('batch8',eight)]:
                    row[key]=dict(prediction=text,answer=choice(text,ex.task.inputs.get('choices','ABCD')))
                records.append(row)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            stream.flush()
            print(json.dumps(dict(completed=len(records),total=len(examples))),flush=True)
    summary=summarize(records,args.method)
    if latent_records:
        summary['latent_states']=normalize(latent_records,dict(method=args.method,batches=[1,8],
            selected_layer=getattr(manager,'layer',None),hidden_definition='last-layer final normalized hidden after each latent forward'))
        (args.output/'distances.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in latent_records))
    write(args.output/'summary.json',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs=2,default=[0,1])
    p.add_argument('--worker',action='store_true')
    p.add_argument('--method',choices=['LatentMAS','KITE','TextMAS'])
    p.add_argument('--samples',type=int,default=128)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--max-new-tokens',type=int,default=2048)
    args=p.parse_args()
    if args.samples<=0 or args.samples%16:
        raise ValueError('Require positive sample count divisible by 16 for two full-group workers')
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    processes=[]
    try:
        write(args.output/'status.json',dict(status='running',pid=os.getpid()))
        reports={}
        for method in ('LatentMAS','KITE','TextMAS'):
            folder=args.output/method;workspace=folder/'.workers';workspace.mkdir(parents=True)
            processes=[];logs=[];started=time.monotonic()
            for rank,gpu in enumerate(args.gpus):
                log=(workspace/f'{rank}.log').open('w');logs.append(log)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),DIAGNOSTIC_RANK=str(rank),DIAGNOSTIC_WORLD='2',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
                cmd=[sys.executable,'-u','-m',__spec__.name,'--worker','--method',method,'--output',str(workspace/str(rank)),
                     '--samples',str(args.samples),'--seed',str(args.seed),'--max-new-tokens',str(args.max_new_tokens)]
                processes.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
            write(args.output/'status.json',dict(status='running',pid=os.getpid(),
                  current=method,samples=args.samples,worker_pids=[p.pid for p in processes]))
            codes=[process.wait() for process in processes]
            for log in logs:log.close()
            if any(codes):raise RuntimeError(f'{method}: worker exit codes {codes}')
            rows=[];runs=[]
            for rank in range(2):
                rows.extend(json.loads(line) for line in (workspace/str(rank)/'predictions.jsonl').read_text().splitlines())
                runs.append(json.loads((workspace/str(rank)/'run.json').read_text()))
            assert len(rows)==args.samples
            report=summarize(rows,method);report['wall_seconds']=time.monotonic()-started
            if method != 'TextMAS':
                from .normalization import normalize
                distances=[json.loads(line) for rank in range(2)
                           for line in (workspace/str(rank)/'distances.jsonl').read_text().splitlines()]
                base=json.loads((workspace/'0'/'summary.json').read_text())['latent_states']
                report['latent_states']=normalize(distances,base)
                assert report['latent_states']['samples']==args.samples
                assert {r['id'] for r in distances}=={r['id'] for r in rows}
                (folder/'distances.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in distances))
            (folder/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
            run=runs[0];run.pop('arguments',None);run['ids']=[key for r in runs for key in r['ids']];run['parallel_workers']=2
            write(folder/'run.json',run);write(folder/'summary.json',report)
            (folder/'run.log').write_text('\n'.join((workspace/f'{rank}.log').read_text() for rank in range(2)))
            shutil.rmtree(workspace);reports[method]=report
            write(args.output/'summary.json',reports)
            print(json.dumps(report),flush=True)
        write(args.output/'status.json',dict(status='complete'))
    except BaseException as exc:
        write(args.output/'status.json',dict(status='failed',error=repr(exc)))
        raise
    finally:
        for process in processes:
            if process.poll() is None:process.terminate();process.wait()


if __name__=='__main__':
    main()
