"""Prepare ARC, train communication modules from scratch, then evaluate their best weights."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from latentcommbench.config import load_config, save_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default='0,1', help='At least two distinct GPU indices')
    parser.add_argument('--methods', nargs='+', choices=('DenseComm','DraftKV','C2C'),
                        default=['DenseComm','DraftKV','C2C'])
    parser.add_argument('--output', type=Path, required=True, help='New training run directory')
    parser.add_argument('--eval-output', type=Path, required=True, help='New evaluation directory')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42], help='Evaluation seeds for each trained checkpoint')
    args = parser.parse_args()
    gpus = args.gpus.split(',')
    if len(gpus)<2 or len(set(gpus))!=len(gpus) or not all(g.isdigit() for g in gpus):
        parser.error('Use at least two distinct GPU indices')
    if args.output.exists() or args.eval_output.exists():
        parser.error('Use new output directories; existing experiments are never overwritten')
    def run(stage, command):
        print(json.dumps(dict(stage=stage,command=[sys.executable,*command])), flush=True)
        if not args.dry_run:
            with (args.output/(stage+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-u',*command],check=True,stdout=log,stderr=subprocess.STDOUT)
    if not args.dry_run:
        args.output.mkdir(parents=True)
    run('prepare-arc',['-m','recipe.prepare_arc_posttrain','--gpus',','.join(gpus[:2])])
    for method in args.methods:
        pre = args.output/method/'pretrain'
        post = args.output/method/'task'
        command = (['-m','recipe.C2C.train','pretrain'] if method=='C2C'
                   else ['-m',f'recipe.{method}.pretrain'])
        gpu_args = ['--gpu',gpus[0]] if method=='DraftKV' else ['--gpus',args.gpus]
        run(method+'-pretrain',command+gpu_args+['--output',str(pre)])
        # DenseComm follows the paper's final-checkpoint protocol; the other methods keep their own rules.
        initial = pre/('best' if method=='C2C' else
                      'stage2_openhermes/train/last.pt' if method=='DraftKV' else 'train/final.pt')
        task_gpu_args = ['--gpu', gpus[0]] if method == 'DraftKV' else ['--gpus', args.gpus]
        if method == 'DraftKV':
            task_gpu_args += ['--reconstruction-data', str(pre/'stage1_reconstruction/data')]
        run(method+'-task',['-m',f'recipe.{method}.posttrain',*task_gpu_args,
            '--checkpoint',str(initial),'--output',str(post)])
        best = post/('train/final.pt' if method=='DenseComm' else
                    'train/best.ckpt' if method=='DraftKV' else 'train/best.pt')
        if method == 'DraftKV' and not best.is_file():
            best = post/'train/last.ckpt'
        if method=='C2C':
            best = post/'best/evaluation.pt'
            if not args.dry_run:
                from recipe.C2C.checkpoint import export_checkpoint
                export_checkpoint(post/'best',best)
        suite = load_config(f'recipe/{method}/config.yaml')
        slot = suite['matrix'].pop('checkpoint')
        suite['matrix'].pop('stage',None)
        suite['matrix']['settings']=['shared']
        suite['checkpoints']={slot:str(best.resolve())}
        config = args.output/method/'evaluation.yaml'
        if not args.dry_run:
            if not best.is_file():raise FileNotFoundError(f'Missing selected best checkpoint: {best}')
            save_config(config,suite)
        run(method+'-eval',['-m','recipe.eval_all_queue','--configs',str(config),
            '--seeds',*map(str,args.seeds),
            '--methods',method,'--settings','shared','--gpus',*gpus,'--output',str(args.eval_output),'--resume'])
    if not args.dry_run:
        save_config(args.output/'completed.json',dict(methods=args.methods,evaluation=str(args.eval_output)))


if __name__=='__main__':main()
