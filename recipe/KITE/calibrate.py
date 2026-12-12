"""Choose a model-wide key layer using receiver trajectory MSE on MedQA+GSM8K."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch

from latentcommbench.config import load_config
from latentcommbench.core.cost import Cost
from latentcommbench.eval.runner import build
from recipe.KITE.recipe import KeyLayer, KeyLayerAgent
from recipe.calibration import examples as calibration_examples


def trajectory(agent, prompt, budget, tokens=None):
    states, generated = [], []
    with agent.capture():
        agent.prefill(prompt)
        eos = agent.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        for i in range(len(tokens) if tokens is not None else budget):
            states.append(agent.hidden.float().clone())
            token = tokens[i] if tokens is not None else agent.logits.argmax(-1)
            generated.append(token)
            if tokens is None and int(token.item()) in eos:
                break
            if i + 1 < (len(tokens) if tokens is not None else budget):
                agent.step(input_ids=token, phase='calibration')
    return torch.cat(states, 1), generated


def reference_trajectory(agent, prompt, budget):
    """Greedy reference, with EOS included and a separate valid mask per sample."""
    states, tokens, masks = [], [], []
    with agent.capture():
        agent.prefill(prompt)
        eos = agent.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        active = torch.ones(agent.logits.shape[0], dtype=torch.bool, device=agent.device)
        for i in range(budget):
            states.append(agent.hidden.float().clone())
            token = agent.logits.argmax(-1)
            tokens.append(token)
            masks.append(active.clone())
            active = active & ~torch.isin(token[:, 0], torch.tensor(eos, device=agent.device, dtype=torch.long))
            if not active.any() or i + 1 == budget:
                break
            agent.decode_mask = active
            agent.step(input_ids=token, phase='calibration')
    agent.decode_mask = None
    return torch.cat(states, 1), torch.cat(tokens, 1), torch.stack(masks, 1)


def forced_trajectory(agent, prompt, tokens, valid):
    """Two forwards: prompt predicts token 0; tokens[:-1] predict tokens[1:]."""
    with agent.capture():
        agent.prefill(prompt)
        first = agent.hidden.float().clone()
    if tokens.shape[1] == 1:
        return first
    captured = []
    def capture_all(module, inputs, output):
        captured.append(output.float().clone())
    handle = agent.model.model.norm.register_forward_hook(capture_all)
    try:
        agent.input_mask = valid[:, :-1]
        agent.step(input_ids=tokens[:, :-1], phase='calibration')
    finally:
        handle.remove()
    return torch.cat([first, captured[0]], 1)


def reference_batch(manager, items, budget):
    manager.reset()
    for agent in manager.agents.values():
        agent.batched = True
    names = list(manager.agents)
    tasks = [ex.task for ex in items]
    for index, name in enumerate(names[:-1]):
        agent = manager.agents[name]
        with agent.capture():
            manager.prepare(name, tasks)
            for _ in range(manager.latent_steps):
                aligned = manager.bridges['relay'].align(agent.hidden)
                agent.emit('bridge_compute', flops=2 * aligned.numel() * aligned.shape[-1])
                agent.step(inputs_embeds=aligned, phase='latent')
        manager.communicate(name, names[index + 1], 'relay', kind='kv', operation='kv')
    full = manager.agents[names[-2]].send('kv')
    prompt = manager.prompt(tasks, 'receiver')
    truth, tokens, valid = reference_trajectory(manager.agents['receiver'], prompt, budget)
    return full, prompt, truth, tokens, valid


def calibrate(config, budget=128, observer=None, *, batch_size=4, progress=None):
    reference_config = deepcopy(config)
    reference_config.pop('calibration', None)
    reference_config['recipe'] = 'recipe.LatentMAS.recipe:Recipe'
    reference_config['options'].pop('selected', None)
    for spec in reference_config['agents'].values():
        spec.pop('class', None)
    manager = build(reference_config, observer)
    receiver = manager.agents['receiver']
    probe = KeyLayerAgent(receiver.model, receiver.tokenizer, name='probe', observer=observer,
                          chat_template_kwargs=receiver.chat_template_kwargs)
    layers = receiver.model.config.num_hidden_layers
    scores = torch.zeros(layers, dtype=torch.float64)
    ids = []
    examples = calibration_examples(config)
    signature = dict(config=config, budget=budget, batch_size=batch_size, implementation='batched-teacher-forcing-v1')
    if progress and progress.exists():
        saved = json.loads(progress.read_text())
        if saved['signature'] != signature or saved['ids'] != [ex.task.id for ex in examples[:len(saved['ids'])]]:
            raise ValueError('Calibration progress does not match current configuration/data order')
        ids, scores = saved['ids'], torch.tensor(saved['score_sums'], dtype=torch.float64)
    started, initial = perf_counter(), len(ids)

    def compute(items):
        full, prompt, truth, tokens, valid = reference_batch(manager, items, budget)
        values = torch.empty(layers, len(items), device=receiver.device)
        for layer in range(layers):
            probe.reset()
            probe.batched = True
            probe.receive(KeyLayer(layer)(full, sender=receiver, receiver=probe), operation='kv')
            states = forced_trajectory(probe, prompt, tokens, valid)
            # Average tokens within each example, then weight every example equally.
            values[layer] = ((states - truth).square().mean(-1) * valid).sum(-1) / valid.sum(-1)
        return values.double().sum(-1).cpu()

    def execute(items):
        nonlocal scores
        oom = False
        try:
            values = compute(items)
        except torch.OutOfMemoryError:
            if len(items) == 1:
                raise
            oom = True
        if oom:
            manager.reset()
            probe.reset()
            torch.cuda.empty_cache()
            split = len(items) // 2
            execute(items[:split])
            execute(items[split:])
            return
        scores += values
        ids.extend(ex.task.id for ex in items)
        if progress:
            progress.parent.mkdir(parents=True, exist_ok=True)
            temporary = progress.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(signature=signature, ids=ids, score_sums=scores.tolist()))+'\n')
            temporary.replace(progress)
        elapsed = perf_counter() - started
        print(json.dumps(dict(calibration=len(ids), total=len(examples), batch_size=len(items),
            elapsed_seconds=elapsed, eta_seconds=elapsed / (len(ids)-initial) * (len(examples)-len(ids)))), flush=True)

    with torch.inference_mode():
        for offset in range(len(ids), len(examples), batch_size):
            execute(examples[offset:offset+batch_size])
    scores /= len(ids)
    return dict(selected=[int(scores.argmin())], scores=scores.tolist(), ids=ids,
                metric='teacher_forced_hidden_mse', trajectory_tokens=budget, config=config,
                implementation='batched-teacher-forcing-v1', batch_size=batch_size,
                calibration_scope=config.get('calibration_scope'),
                calibration_protocol=config.get('calibration_protocol'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trajectory-tokens', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.trajectory_tokens < 1:
        parser.error('Batch size and trajectory tokens must be positive')
    started = perf_counter()
    config = load_config(args.config)
    torch.manual_seed(config.get('seed', 42))
    cost = Cost([s.get('device', 'cuda:0') for s in config['agents'].values()], started=started)
    ledger = args.output.with_suffix('.cost.jsonl')
    status = 'failed'
    try:
        cost.enter('calibration')
        progress = args.output.with_suffix('.progress.json')
        result = calibrate(config, args.trajectory_tokens, cost, batch_size=args.batch_size, progress=progress)
        result['cost_ledger'] = str(ledger)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        progress.unlink(missing_ok=True)
        status = 'complete'
    finally:
        cost.save(ledger, status=status, metadata=dict(config=config))


if __name__ == '__main__':
    main()
