"""CacheBack: receiver-query scoring, support correction and continuous-row handoff."""

from fractions import Fraction

import torch

from latentcommbench.core import Bridge, Manager, Message
from .selection import capture_scores


def norm_matching(hidden, target_norm):
    """Upstream Qwen rollout: match norms without applying an alignment matrix."""
    return hidden / hidden.norm(dim=-1, keepdim=True).clamp_min(1e-6) * target_norm.to(hidden)


def selection_budget(length, ratio=4, keep_ratio=None):
    """Resolve exact ceiling budgets for integer compression or a retained fraction."""
    if type(ratio) is not int or ratio < 1:
        raise ValueError('compression must be a positive integer')
    if keep_ratio is None:
        return (length + ratio - 1) // ratio
    if type(keep_ratio) not in (int, float) or not 0 < keep_ratio <= 1:
        raise ValueError('keep_ratio must be in (0, 1]')
    fraction = Fraction(str(keep_ratio))
    numerator, denominator = fraction.numerator, fraction.denominator
    return (length * numerator + denominator - 1) // denominator


def select_positions(scores, prompt_length, latent_steps, ratio=4, *, keep_ratio=None):
    """First position + latent rows, then width-16 spans; stable earlier-span ties."""
    length = len(scores)
    if type(ratio) is not int or ratio < 1:
        raise ValueError('compression must be a positive integer')
    if type(latent_steps) is not int or latent_steps < 0:
        raise ValueError('latent_steps must be a nonnegative integer')
    if prompt_length < 1 or prompt_length + latent_steps != length:
        raise ValueError('scores must cover the prompt and latent tail')
    budget = selection_budget(length, ratio, keep_ratio)
    if budget < 1 + latent_steps:
        raise ValueError('budget must cover the first source position and the latent tail')
    if not bool(torch.isfinite(scores).all()):
        raise RuntimeError('CacheBack produced non-finite scores')
    selected = {0, *range(prompt_length, length)}
    scores = scores.clone()
    scores[0] = scores.max()
    spans = list(range(0, length, 16))
    means = torch.stack([scores[start:start + 16].mean() for start in spans]).tolist()
    spans.sort(key=lambda start: (-means[start // 16], start))
    for start in spans:
        remaining = budget - len(selected)
        if remaining <= 0:
            break
        candidates = [i for i in range(start, min(start + 16, length)) if i not in selected]
        if len(candidates) > remaining:
            peak = start + int(scores[start:start + 16].argmax())
            left = min(range(len(candidates) - remaining + 1), key=lambda i: (
                abs((candidates[i] + candidates[i + remaining - 1]) / 2 - peak),
                candidates[i + remaining - 1] - candidates[i], candidates[i]))
            candidates = candidates[left:left + remaining]
        selected.update(candidates)
    return torch.tensor(sorted(selected), device=scores.device)


class Recipe(Manager):
    private_sender_instruction = 'qa'
    supports_batch = True

    def __init__(self, agents, *, compression=4, latent_steps=40, keep_ratio=None,
                 score_layers=None, **kwargs):
        if len({id(a.model) for a in agents.values()}) != 1:
            raise ValueError('CacheBack continuous rows require the same model')
        if type(compression) is not int or compression < 1:
            raise ValueError('compression must be a positive integer')
        if type(latent_steps) is not int or latent_steps < 0:
            raise ValueError('latent_steps must be a nonnegative integer')
        selection_budget(1, compression, keep_ratio)
        super().__init__(agents, {'rows': Bridge()}, **kwargs)
        self.compression, self.latent_steps = compression, latent_steps
        embedding = agents['receiver'].model.get_input_embeddings()
        self.target_norm = (torch.linalg.vector_norm(embedding.weight.detach(), dim=-1,
                            dtype=torch.float32).mean() if latent_steps else None)
        self.keep_ratio = keep_ratio
        self.selects = keep_ratio < 1 if keep_ratio is not None else compression > 1
        self.score_layers = None if score_layers is None else tuple(score_layers)

    @torch.no_grad()
    def forward(self, task):
        tasks = task if isinstance(task, list) else [task]
        receiver = self.agents['receiver']
        receiver.batched = True
        messages = [self.sender_message(name, tasks) for name in self.agents if name != 'receiver']
        lengths = sum(message.tensors['mask'].sum(-1) for message in messages)
        receiver_lengths = lengths.new_tensor([
            len(receiver.tokenizer.encode(receiver.render(text), add_special_tokens=False))
            for text in self.prompt(tasks, 'receiver')])
        if bool((lengths + receiver_lengths + self.max_new_tokens >
                 receiver.model.config.max_position_embeddings).any()):
            raise ValueError('Combined sender messages plus receiver prompt/output exceed context limit')
        # Re-encode all selected continuous rows in sender order, then the question.
        receiver.input_mask = torch.cat([m.tensors['mask'] for m in messages], dim=1)
        receiver.step(inputs_embeds=torch.cat([m.tensors['embeds'] for m in messages], dim=1), skip_logits=True)
        self.prepare('receiver', tasks)
        answer = self.answer()
        return answer if isinstance(task, list) else answer[0]

    def sender_message(self, name, tasks):
        sender = self.agents[name]
        sender.batched = True
        ids = sender.prompt(self.prompt(tasks, name))
        prompt_mask = sender.input_mask.clone()
        lengths = prompt_mask.sum(-1) + self.latent_steps
        budgets = selection_budget(lengths, self.compression, self.keep_ratio)
        if bool((budgets < 1 + self.latent_steps).any()):
            raise ValueError('budget must cover the first source position and the latent tail')
        if bool((lengths > sender.model.config.max_position_embeddings).any()):
            raise ValueError('sender state exceeds the model context limit')
        embedding = sender.model.get_input_embeddings()
        rows = [embedding(ids)]
        with sender.capture():
            sender.step(input_ids=ids, skip_logits=True)
            for _ in range(self.latent_steps):
                row = norm_matching(sender.hidden, self.target_norm)
                rows.append(row)
                sender.emit('bridge_compute', flops=4 * row.numel())
                sender.step(inputs_embeds=row, phase='latent')
        rows = torch.cat(rows, 1)
        source_mask = sender.cache_mask.clone()
        scores = None
        if self.selects:
            # Receiver feedback is used only for selection, after query-blind rollout.
            query_ids = sender.encode([item.inputs['question'] for item in tasks])
            query_mask = sender.input_mask.clone()
            sender.input_mask = None
            if self.observer is not None:
                size = sum(len(t.inputs['question'].encode()) for t in tasks)
                self.observer(dict(kind='communication', source='receiver', target=name, link='request',
                                   source_payload_bytes=size, transformed_payload_bytes=size,
                                   communication_payload_bytes=size))
            scores = (capture_scores(sender, query_ids, query_mask)
                      if self.score_layers is None
                      else capture_scores(sender, query_ids, query_mask, self.score_layers))
        selected_rows = []
        for i in range(len(tasks)):
            source_rows = rows[i, source_mask[i]]
            indices = (select_positions(scores[i], int(prompt_mask[i].sum()),
                                        self.latent_steps, self.compression, keep_ratio=self.keep_ratio)
                       if scores is not None else torch.arange(len(source_rows), device=rows.device))
            self.observe_selection(name, tasks[i], indices, int(prompt_mask[i].sum()),
                                   self.latent_steps)
            selected_rows.append(source_rows[indices])
        payload = torch.nn.utils.rnn.pad_sequence(selected_rows, batch_first=True, padding_side='left')
        lengths = torch.tensor([len(row) for row in selected_rows], device=payload.device)
        mask = torch.arange(payload.shape[1], device=payload.device)[None] >= payload.shape[1] - lengths[:, None]
        message = self.deliver(Message({'embeds': payload, 'mask': mask}), name, 'receiver', 'rows')
        sender.reset()
        return message

    def observe_selection(self, sender, task, indices, prompt_length, latent_steps):
        """Optional diagnostic hook over the exact positions used for the outgoing message."""
        return None
