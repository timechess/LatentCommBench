"""Standalone C2C training. No dependency on vendored code or old wrappers."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, random_split
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from latentcommbench.config import load_config, save_config
from .pretrain_data import ChatDataset, Collator, prepare
from .pretrain_model import Model

ROOT = Path(__file__).resolve().parents[2]


def resolve(config):
    for section, keys in [('model', ['receiver', 'sender']),
                          ('data', ['source', 'prepared', 'filter_tokenizer']), ('output', ['root'])]:
        for key in keys:
            path = Path(config[section][key])
            config[section][key] = str(path if path.is_absolute() else ROOT/path)
    return config


def launch(config_path, gpus=None, output=None, check=False, dry_run=False):
    config = resolve(load_config(config_path))
    devices = str(gpus or config['runtime']['gpus'])
    world = len(devices.split(','))
    if len(set(devices.split(','))) != world or not all(d.strip().isdigit() for d in devices.split(',')):
        raise ValueError('GPU list must contain distinct numeric indices')
    if check:
        config['training']['micro_batch'] = 1
        config['training']['gradient_accumulation'] = 1
        config['output']['eval_steps'] = 1
    config['runtime'].update(gpus=devices, check=check)
    folder = Path(output).resolve() if output else Path(config['output']['root']) / datetime.now().strftime('independent-%Y%m%d-%H%M%S-%f')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={world}',
               '-m', 'recipe.C2C.pretrain', '--worker', str(folder/'config.yaml')]
    if dry_run:
        print(json.dumps({'command': command, 'output': str(folder), 'config': config,
                          'effective_batch': world*config['training']['micro_batch']*config['training']['gradient_accumulation']}, indent=2))
        return
    if folder.exists():
        raise FileExistsError(f'Use a new output directory: {folder}')
    prepare(config['data'])
    folder.mkdir(parents=True)
    config['output']['directory'] = str(folder)
    save_config(folder/'config.yaml', config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS=str(config['runtime']['omp_threads']), PYTHONUNBUFFERED='1',
               PYTORCH_ALLOC_CONF='expandable_segments:True', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if config['runtime']['nccl_p2p_disable']:
        env['NCCL_P2P_DISABLE'] = '1'
    print(f'C2C output: {folder}\nLog: {folder / "train.log"}', flush=True)
    with (folder/'train.log').open('w') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        (folder/'launch.json').write_text(json.dumps(dict(pid=process.pid, command=command, gpus=devices), indent=2))
        result = process.wait()
    if result:
        raise RuntimeError(f'Training exited with code {result}; see {folder / "train.log"}')


def seed_all(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def optimizer_for(model, settings):
    gate, weight, other = [], [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (gate if 'gate' in name else weight if 'key_weight' in name or 'value_weight' in name else other).append(parameter)
    return torch.optim.AdamW([{'params': group, 'lr': settings['learning_rate']}
                              for group in (gate, weight, other)], weight_decay=settings['weight_decay'])


def worker(config):
    settings, output = config['training'], Path(config['output']['directory'])
    rank, world, local = (int(os.environ.get(key, default)) for key, default in
                          [('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)])
    cuda = config['runtime'].get('device', 'cuda') == 'cuda'
    if cuda:
        torch.cuda.set_device(local)
    device = torch.device('cuda', local) if cuda else torch.device('cpu')
    seed_all(settings['seed'], settings['deterministic'])
    if world > 1:
        dist.init_process_group('nccl' if cuda else 'gloo')
    torch.autograd.set_detect_anomaly(settings.get('detect_anomaly', False))
    tokenizer = AutoTokenizer.from_pretrained(config['model']['receiver'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = getattr(torch, config['model']['dtype'])
    receiver = AutoModelForCausalLM.from_pretrained(config['model']['receiver'], dtype=dtype,
                    attn_implementation=config['model']['attention'])
    sender = AutoModelForCausalLM.from_pretrained(config['model']['sender'], dtype=dtype,
                    attn_implementation=config['model']['attention'])
    sender_tokenizer = AutoTokenizer.from_pretrained(config['model']['sender'])
    if sender_tokenizer.pad_token is None:
        sender_tokenizer.pad_token = sender_tokenizer.eos_token
    alignment = dict(config['model'].get('alignment', {}))
    alignment.setdefault('enabled', tokenizer.get_vocab() != sender_tokenizer.get_vocab())
    alignment.setdefault('strategy', 'first')
    alignment.setdefault('receiver_chat_template_kwargs',
                         config['model'].get('receiver_chat_template_kwargs', {}))
    alignment.setdefault('sender_chat_template_kwargs',
                         config['model'].get('sender_chat_template_kwargs', {}))
    if not alignment['enabled'] and tokenizer.get_vocab() != sender_tokenizer.get_vocab():
        raise ValueError('Different C2C tokenizers require model.alignment.enabled=true')
    model = Model(receiver, sender, config['model']['projector'], settings['checkpoint_projectors'],
                  config['model'].get('mapping', 'last_aligned')).to(device).eval()
    if config.get('posttraining_checkpoint'):
        checkpoint = Path(config['posttraining_checkpoint'])
        for i, projector in enumerate(model.projector_list):
            projector.load_state_dict(torch.load(checkpoint/f'projector_{i}.pt', map_location=device, weights_only=True), strict=True)
    if world > 1:
        model = DDP(model, device_ids=[local] if cuda else None,
                    output_device=local if cuda else None, find_unused_parameters=True)
    bare = model.module if world > 1 else model
    if config['data'].get('shared_train'):
        from recipe.C2C.posttrain_data import SharedDataset
        train_set = SharedDataset(config['data']['shared_train'], tokenizer, sender_tokenizer,
                                  settings, alignment)
        eval_set = SharedDataset(config['data']['shared_validation'], tokenizer, sender_tokenizer,
                                 settings, alignment)
    else:
        if alignment['enabled']:
            from .pretrain_data import AlignedChatDataset
            dataset = AlignedChatDataset(config['data']['prepared'], tokenizer,
                                         sender_tokenizer, alignment, max_length=settings['max_length'])
        else:
            dataset = ChatDataset(config['data']['prepared'], tokenizer,
                                  alignment['receiver_chat_template_kwargs'], settings['max_length'])
        train_size = int(len(dataset)*config['data']['train_ratio'])
        train_set, eval_set = random_split(dataset, [train_size, len(dataset)-train_size])
    check = config['runtime'].get('check', False)
    if check:
        train_set = torch.utils.data.Subset(train_set, range(min(8*world, len(train_set))))
        eval_set = torch.utils.data.Subset(eval_set, range(min(2*world, len(eval_set))))
    samplers = [DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=shuffle,
                 seed=settings['seed']) if world > 1 else None for ds, shuffle in [(train_set, True), (eval_set, False)]]
    loaders = [DataLoader(ds, batch_size=settings['micro_batch'], sampler=sampler,
               shuffle=shuffle and sampler is None,
               collate_fn=Collator(tokenizer.pad_token_id, settings['max_length'],
                                   sender_tokenizer.pad_token_id))
               for ds, sampler, shuffle in zip((train_set, eval_set), samplers, (True, False))]
    train_loader, eval_loader = loaders
    accumulation = settings['gradient_accumulation']
    total_steps = math.ceil(len(train_loader)/accumulation)*settings['epochs']
    # Anneal gate temperature over the actual update count (post-training keeps it fixed).
    for projector in bare.projector_list:
        projector.anneal_steps = total_steps
    optimizer = optimizer_for(model, settings)
    scheduler = get_scheduler(settings['scheduler'], optimizer, num_warmup_steps=int(settings['warmup_ratio']*total_steps),
                              num_training_steps=total_steps)
    writer = SummaryWriter(str(output/'tensorboard')) if rank == 0 else None
    started = time.time()
    def log(values, step):
        if rank == 0:
            row = dict(time=time.time(), seconds=time.time()-started, step=step, **values)
            with (output/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            for key, value in values.items():
                if isinstance(value, (float, int)):
                    writer.add_scalar(key, value, step)
            writer.flush()
            print(json.dumps(row), flush=True)

    def loss_for(batch):
        return model(**{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in batch.items()}).loss

    def evaluate():
        model.eval()
        # Preserve the previous Python-double reduction, without synchronizing
        # CUDA once for every validation microbatch.
        total = torch.zeros((), device=device, dtype=torch.float64)
        with torch.no_grad():
            for batch in eval_loader:
                total.add_(loss_for(batch).detach())
        value = (total / max(1, len(eval_loader))).float().reshape(1)
        if world > 1:
            dist.all_reduce(value, op=dist.ReduceOp.AVG)
        model.train()
        return value.item()

    def save_best_weights():
        if rank == 0:
            path = output/'best'
            path.mkdir(exist_ok=True)
            for i, projector in enumerate(bare.projector_list):
                torch.save(projector.state_dict(), path/f'projector_{i}.pt')
            mapping = {0: {1: {i: [[source, i]] for i, source in enumerate(bare.mapping)}}}
            (path/'projector_config.json').write_text(json.dumps(mapping, indent=2))
            save_config(path/'config.yaml', config)
        if world > 1:
            dist.barrier()

    if rank == 0:
        (output/'run.json').write_text(json.dumps(dict(train_examples=len(train_set), validation_examples=len(eval_set),
             total_steps=total_steps, effective_batch=world*settings['micro_batch']*accumulation,
             trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
             check=check), indent=2))
    best_loss = float('inf')

    def validate(metric, step, epoch, batch_index):
        nonlocal best_loss
        value = evaluate()
        log({metric: value}, step)
        if math.isfinite(value) and value < best_loss:
            best_loss = value
            save_best_weights()
            if rank == 0:
                best = output/'best'
                (best/'selection.json').write_text(json.dumps(
                    dict(metric='validation_loss', value=value, step=step)))
                # The evaluator consumes the unified bridge checkpoint. Keep the
                # upstream per-layer projectors as the source of truth and export
                # their exact tensors after every newly selected best checkpoint.
                from .checkpoint import export_checkpoint
                evaluation = best/'evaluation.pt'
                evaluation.unlink(missing_ok=True)
                export_checkpoint(best, evaluation)
        return value

    step = 0
    try:
        for epoch in range(settings['epochs']):
            if samplers[0] is not None:
                samplers[0].set_epoch(epoch)
            model.train()
            optimizer.zero_grad()
            window = torch.zeros((), device=device, dtype=torch.float64)
            epoch_loss = torch.zeros_like(window)
            micro_count = 0
            for batch_index, batch in enumerate(train_loader):
                accumulating = ((batch_index+1) % accumulation != 0
                                and batch_index+1 != len(train_loader))
                with model.no_sync() if world > 1 and accumulating else nullcontext():
                    loss = loss_for(batch)
                    value = loss.detach()
                    start_window = batch_index // accumulation * accumulation
                    divisor = min(accumulation, len(train_loader)-start_window)
                    (loss/divisor).backward()
                window.add_(value)
                epoch_loss.add_(value)
                micro_count += 1
                if accumulating and batch_index+1 != len(train_loader):
                    continue
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                       settings['max_grad_norm'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                for projector in bare.projector_list:
                    if not config['data'].get('shared_train'):
                        projector.update_temperature(step)
                if rank == 0:
                    mean_loss, grad_norm = torch.stack((window / micro_count, norm.double())).cpu().tolist()
                    log({'train/loss': mean_loss, 'train/lr': scheduler.get_last_lr()[0],
                         'train/grad_norm': grad_norm, 'train/epoch': epoch+(batch_index+1)/len(train_loader)}, step)
                window.zero_()
                micro_count = 0
                if step % config['output']['eval_steps'] == 0:
                    validate('eval/loss', step, epoch, batch_index)
                if check and step >= 2:
                    break
            validate('eval/epoch_loss', step, epoch, batch_index)
            if rank == 0:
                log({'train/epoch_avg_loss': (epoch_loss/(batch_index+1)).item()}, step)
            if check:
                break
        if rank == 0:
            (output/'completed.json').write_text(json.dumps(dict(step=step, check=check, finished_at=time.time())))
    finally:
        if writer:
            writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path, required=True)
    worker(load_config(parser.parse_args().worker))
