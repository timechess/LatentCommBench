"""Draft-position, pre-RoPE KV read through a signed gated side-attention branch."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from latentcommbench.core import Bridge, Manager, Message
from latentcommbench.core.training import TrainingMixin
from latentcommbench.core.workflows import sampling_seeds
from .reconstruction import SYSTEM, USER
from .stage3 import OfficialStage3Mixin


RECONSTRUCTION_PROMPT = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': USER}]


def reconstruction_message(text, source_id):
    index = source_id.rsplit('/', 1)[-1]
    key = sha256(f'draft_kv_openhermes_reconstruction:42:{index}'.encode()).hexdigest()[:12].upper()
    return text.replace('\r\n', '\n').replace('\r', '\n').strip() + f'\n\nTransmission key: DRAFT-KV-KEY-{key}'


class Projection(Bridge):
    placement = 'receiver'

    def __init__(self, source, target, source_layers, target_layers):
        super().__init__()
        if not source_layers or len(source_layers) != len(target_layers):
            raise ValueError('DraftKV requires paired nonempty communication layer lists')
        self.mapping = dict(zip(target_layers, source_layers))
        self.heads, self.dim = target.num_key_value_heads, target.head_dim
        self.paths = nn.ModuleDict({str(i): nn.ModuleList([
            nn.Linear(source.num_key_value_heads * source.head_dim, self.heads * self.dim, bias=False)
            for _ in range(2)]) for i in target_layers})
        self.gates = nn.ParameterDict({str(i): nn.Parameter(torch.zeros(self.heads)) for i in target_layers})
        for path in self.paths.values():
            for linear in path:
                nn.init.xavier_uniform_(linear.weight)

    def forward(self, message, *, sender, receiver):
        output = {'mask': message.tensors['mask'].to(receiver.device)}
        flops = 0
        for target, source in self.mapping.items():
            for kind, linear in zip(('key', 'value'), self.paths[str(target)]):
                x = message.tensors[f'{kind}.{source}'].to(linear.weight).transpose(1, 2).flatten(2)
                output[f'{kind}.{target}'] = linear(x).reshape(*x.shape[:2], self.heads, self.dim).transpose(1, 2)
                flops += 2 * x.numel() * linear.out_features
        return Message(output, info={'cost': {'flops': flops}})


def external_attention(attention, hidden, key, value, mask, gate):
    batch, length, _ = hidden.shape
    dim = attention.head_dim
    query = attention.q_proj(hidden).view(batch, length, -1, dim)
    query = getattr(attention, 'q_norm', nn.Identity())(query).transpose(1, 2)
    key = getattr(attention, 'k_norm', nn.Identity())(key.to(query))
    value = value.to(query)
    repeat = query.shape[1] // key.shape[1]
    key, value = (x.repeat_interleave(repeat, dim=1) for x in (key, value))
    scores = (query @ key.transpose(-1, -2)) * (dim ** -.5)
    scores = scores.masked_fill(~mask[:, None, None].bool(), torch.finfo(scores.dtype).min)
    result = torch.softmax(scores.float(), dim=-1).to(query.dtype) @ value
    result = result * gate.tanh().repeat_interleave(repeat)[None, :, None, None].to(result)
    return attention.o_proj(result.transpose(1, 2).reshape(batch, length, -1))


class Recipe(OfficialStage3Mixin, TrainingMixin, Manager):
    supports_batch = True
    training_bridge = 'draft'

    def __init__(self, agents, *, source_layers, target_layers, official_stage3=False,
                 paper_pretraining=False, draft_cache=None, mc_training=False, **kwargs):
        source, target = next(a for n, a in agents.items() if n != 'receiver'), agents['receiver']
        bridge = Projection(source.model.config, target.model.config, source_layers, target_layers).to(target.device)
        self.mc_training = mc_training
        self.official_stage3 = official_stage3
        self.paper_pretraining = paper_pretraining
        if official_stage3 or paper_pretraining:
            bridge.to(dtype=next(target.model.parameters()).dtype)
            for agent in agents.values():
                agent.model.set_attn_implementation('eager')
            self.training_monitor = 'matched'
        super().__init__(agents, {'draft': bridge}, **kwargs)
        self.donors = {}
        self.cached_drafts = None
        if draft_cache:
            self.cached_drafts = {}
            for split in ('train', 'validation'):
                for line in (Path(draft_cache) / f'{split}.jsonl').open():
                    row = json.loads(line)
                    if row['id'] in self.cached_drafts:
                        raise ValueError('Duplicate cached draft ID')
                    self.cached_drafts[row['id']] = row

    def training_setup(self, train, validation):
        if self.official_stage3:
            self.official_donors(train, validation)
            return
        # Fixed split-local derangements remain unchanged by batch size, shuffling or DDP.
        for split in (train, validation):
            ordered = sorted(split, key=lambda ex: sha256(ex.task.id.encode()).digest())
            if len(ordered) < 2:
                raise ValueError('DraftKV guarded training needs at least two examples per split')
            for i, example in enumerate(ordered):
                self.donors[example.task.id] = ordered[(i + 1) % len(ordered)].task

    def packet(self, tasks, payloads=None, *, purpose='matched', sender_name='sender'):
        sender = self.agents[sender_name]
        sender.reset()
        sender.batched = True
        sender.emit('sample_use', purpose='reconstruction' if payloads is not None else purpose, count=len(tasks))
        if self.mc_training and payloads is None:
            from .mc import prompt
            ids = sender.prompt([prompt(t, sender=True) for t in tasks])
        else:
            ids = sender.prompt(self.prompt(tasks, sender_name))
        context_mask = sender.input_mask.clone()
        with torch.no_grad():
            if payloads is None and self.cached_drafts is not None:
                rows = []
                for task, prompt_ids, prompt_mask in zip(tasks, ids, context_mask):
                    cached = self.cached_drafts[task.id]
                    if cached['prompt_ids'] != prompt_ids[prompt_mask.bool()].tolist():
                        raise ValueError(f'Cached draft prompt differs: {task.id}')
                    rows.append(torch.tensor(cached['draft_ids'], device=sender.device, dtype=torch.long))
                drafts = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=sender.tokenizer.pad_token_id)
                draft_mask = torch.arange(drafts.shape[1], device=sender.device)[None] < torch.tensor(
                    [len(row) for row in rows], device=sender.device)[:, None]
            elif payloads is None:
                sender.step(input_ids=ids)
                sender.generate(max_new_tokens=self.sender_tokens, temperature=0, compact=True)
                drafts, draft_mask = sender.generated_ids, sender.generated_mask
            else:
                rows = [torch.tensor(sender.tokenizer.encode(text, add_special_tokens=False),
                                     device=sender.device) for text in payloads]
                drafts = nn.utils.rnn.pad_sequence(rows, batch_first=True,
                                                   padding_value=sender.tokenizer.pad_token_id)
                draft_mask = torch.arange(drafts.shape[1], device=sender.device)[None] < torch.tensor(
                    [len(row) for row in rows], device=sender.device)[:, None]
            ids = torch.cat((ids, drafts), 1)
            mask = torch.cat((context_mask, draft_mask), 1)
        return self.extract_packet(ids, mask, torch.cat((torch.zeros_like(context_mask), draft_mask), 1),
                                   start=0 if self.official_stage3 else context_mask.shape[1], sender_name=sender_name)

    def extract_packet(self, ids, mask, draft_mask, *, start=0, sender_name='sender'):
        sender = self.agents[sender_name]
        with torch.no_grad():
            captured, handles = {}, []
            try:
                for layer in set(self.bridges['draft'].mapping.values()):
                    attn = sender.model.model.layers[layer].self_attn
                    for kind in ('key', 'value'):
                        def capture(module, args, output, layer=layer, kind=kind):
                            captured[f'{kind}.{layer}'] = output.detach()
                        handles.append(getattr(attn, 'k_proj' if kind == 'key' else 'v_proj').register_forward_hook(capture))
                sender.reset()
                sender.batched = True
                sender.input_mask = mask
                sender.step(input_ids=ids, phase='extraction', skip_logits=True)
            finally:
                for handle in handles:
                    handle.remove()
            for name, tensor in captured.items():
                layer = int(name.split('.')[1])
                tensor = tensor.reshape(*tensor.shape[:2], sender.model.config.num_key_value_heads, -1)
                if name.startswith('key'):
                    tensor = getattr(sender.model.model.layers[layer].self_attn, 'k_norm', nn.Identity())(tensor)
                captured[name] = tensor.transpose(1, 2)
        captured = {name: tensor[:, :, start:] for name, tensor in captured.items()}
        draft_mask = draft_mask[:, start:]
        captured = {name: tensor.masked_fill(~draft_mask[:, None, :, None], 0)
                    for name, tensor in captured.items()}
        packet = self.deliver(Message(captured | {'mask': draft_mask}), sender_name, 'receiver', 'draft')
        sender.reset()
        return packet

    @contextmanager
    def inject(self, packet):
        receiver, bridge = self.agents['receiver'], self.bridges['draft']
        handles = []
        memory = dict(packet.tensors) if packet is not None else {}
        def select_rows(indices):
            for name, tensor in memory.items():
                memory[name] = tensor[indices]
        receiver.cache_row_callbacks.append(select_rows)
        try:
            if packet is not None:
                for layer in bridge.mapping:
                    def add(module, args, kwargs, output, layer=layer):
                        hidden = kwargs.get('hidden_states', args[0] if args else None)
                        delta = external_attention(module, hidden, memory[f'key.{layer}'],
                                                   memory[f'value.{layer}'], memory['mask'],
                                                   bridge.gates[str(layer)])
                        b, q, d = hidden.shape
                        n = memory['mask'].shape[1]
                        qwidth = module.q_proj.out_features
                        receiver.emit('bridge_compute', flops=4 * b * q * d * qwidth + 4 * b * q * n * qwidth)
                        return (output[0] + delta, *output[1:])
                    handles.append(receiver.model.model.layers[layer].self_attn.register_forward_hook(add, with_kwargs=True))
            yield
        finally:
            receiver.cache_row_callbacks.remove(select_rows)
            for handle in handles:
                handle.remove()

    def losses(self, tasks, targets, packet, settings, reconstruction=False, purpose='matched'):
        receiver = self.agents['receiver']
        receiver.reset()
        receiver.batched = True
        prompts = ([RECONSTRUCTION_PROMPT] * len(tasks) if reconstruction
                   else self.prompt(tasks, 'receiver'))
        if self.paper_pretraining:
            from .reconstruction import encode_chat, DraftKVReconstructionCollator, token_reconstruction_stats
            encoded = [encode_chat(receiver.tokenizer, prompt, target) for prompt, target in zip(prompts, targets)]
            pad = DraftKVReconstructionCollator.pad
            ids = pad([row[0] for row in encoded], receiver.tokenizer.pad_token_id).to(receiver.device)
            mask = pad([[1] * len(row[0]) for row in encoded], 0).to(receiver.device)
            labels = pad([[-100] * row[1] + row[2] for row in encoded], -100).to(receiver.device)
            with self.inject(packet):
                out = receiver.forward(input_ids=ids, attention_mask=mask, use_cache=False,
                                       logits_to_keep=0, phase=purpose)
            stats = token_reconstruction_stats(out.logits, labels)
            return stats['mean'], stats['sum'].sum() / stats['count'].sum()
        ids = receiver.prompt(prompts)
        mask = receiver.input_mask.clone()
        from latentcommbench.core.training import encode_target
        if settings.get('task_loss_scope') == 'answer_tokens':
            raise ValueError('Retired answer-span objective; use option classification or full_response')
        answers = [encode_target(receiver.tokenizer, t, settings['answer_tokens']) for t in targets]
        width = max(map(len, answers))
        labels = torch.tensor([row + [-100] * (width - len(row)) for row in answers],
                              device=receiver.device)
        # Loss masking must not remove the rationale from teacher-forcing inputs.
        tokens = torch.tensor([row + [receiver.tokenizer.pad_token_id] * (width - len(row))
                               for row in answers], device=receiver.device)
        valid = torch.arange(width, device=receiver.device)[None] < torch.tensor(
            [len(row) for row in answers], device=receiver.device)[:, None]
        receiver.emit('supervision', purpose='reconstruction' if reconstruction else purpose,
                      tokens=int((labels != -100).sum()))
        input_ids = torch.cat((ids, tokens[:, :-1]), 1)
        receiver.input_mask = torch.cat((mask, valid[:, :-1]), 1)
        with self.inject(packet):
            if self.official_stage3:
                out = receiver.forward(input_ids=input_ids, attention_mask=receiver.input_mask,
                    position_ids=(receiver.input_mask.long().cumsum(-1) - 1).clamp_min(0),
                    use_cache=False, logits_to_keep=width, phase=purpose)
            else:
                out = receiver.step(input_ids=input_ids, logits_to_keep=width, phase=purpose)
        loss = F.cross_entropy(out.logits.float().transpose(1, 2), labels, reduction='none').sum(-1)
        counts = (labels != -100).sum(-1)
        return loss / counts, loss.sum() / counts.sum()

    def option_loss(self, tasks, answers, packet):
        from .mc import receiver_ids, classification
        receiver = self.agents['receiver']
        receiver.reset()
        receiver.batched = True
        ids = receiver_ids(receiver, tasks)
        mask = receiver.input_mask
        with self.inject(packet):
            out = receiver.forward(input_ids=ids, attention_mask=mask,
                position_ids=(mask.long().cumsum(-1)-1).clamp_min(0),
                use_cache=False, logits_to_keep=1, phase='option_classification')
        return classification(out.logits[:, -1], receiver.tokenizer, tasks, answers)

    def option_training_loss(self, examples, settings):
        """Official Stage-3 objective: option-logit CE plus deranged no-harm guard."""
        tasks = [ex.task for ex in examples]
        answers = [ex.target['answer'] for ex in examples]
        with torch.no_grad():
            zero, _ = self.option_loss(tasks, answers, None)
        packet = self.packet(tasks)
        matched, accuracy = self.option_loss(tasks, answers, packet)
        result = {}
        if settings.get('validating'):
            result['accuracy'] = accuracy.mean()
        del packet
        deranged = self.packet([self.donors[t.id] for t in tasks], purpose='deranged')
        mismatch, _ = self.option_loss(tasks, answers, deranged)
        guard = (mismatch - zero.detach() - .1).relu().mean()
        return dict(total=matched.mean() + .1 * guard,
                    matched=matched.mean(), guard=guard,
                    zero=zero.mean(), deranged=mismatch.mean(), **result)

    def training_loss(self, examples, settings):
        if (settings['stage'] == 1 or settings.get('reconstruction_replay')) and all(
                'draftkv_record' in ex.metadata for ex in examples):
            return self.official_replay_loss(examples, settings)
        if self.mc_training and settings['stage'] == 3 and not settings.get('reconstruction_replay'):
            return self.option_training_loss(examples, settings)
        tasks = [ex.task for ex in examples]
        targets = [ex.target.get('response', ex.target.get('answers', [''])[0]) for ex in examples]
        stage = settings['stage']
        reconstruct = stage == 1 or settings.get('reconstruction_replay', False)
        if reconstruct:
            # Prepared pools already store the keyed message. Rebuilding it would append a second key.
            targets = [ex.metadata.get('message') or reconstruction_message(text, ex.task.id)
                       for text, ex in zip(targets, examples)]
        if self.official_stage3 and not reconstruct:
            with torch.no_grad():
                baseline, _ = self.losses(tasks, targets, None, settings, purpose='receiver_only')
        packet = self.packet(tasks, targets if reconstruct else None)
        matched, token_mean = self.losses(tasks, targets, packet, settings, reconstruct)
        if reconstruct or stage == 2:
            return {'total': token_mean, 'matched': matched.mean()}
        deranged = self.packet([self.donors[ex.task.id] for ex in examples], purpose='deranged')
        mismatch, _ = self.losses(tasks, targets, deranged, settings, purpose='deranged')
        if not self.official_stage3:
            with torch.no_grad():
                baseline, _ = self.losses(tasks, targets, None, settings, purpose='receiver_only')
        guard = (mismatch - baseline.detach() - .1).relu().mean()
        return {'total': matched.mean() + .1 * guard, 'matched': matched.mean(), 'guard': guard,
                'deranged': mismatch.mean(), 'zero': baseline.mean()}

    def forward(self, task):
        tasks = task if isinstance(task, list) else [task]
        packet = self.packet(tasks)
        receiver = self.agents['receiver']
        receiver.batched = True
        with self.inject(packet):
            self.prepare('receiver', tasks)
            answer = receiver.generate(max_new_tokens=self.max_new_tokens, compact=True, **self.decoding,
                                       seeds=sampling_seeds(tasks, self.seed, 'receiver'))
        return answer if isinstance(task, list) else answer[0]
