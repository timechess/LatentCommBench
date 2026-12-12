"""Single-key-layer relay and layer-aligned latent injection (KITE §4)."""

import torch
from transformers import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from latentcommbench.core import Agent, Bridge, Manager, Message
from latentcommbench.core.kv import concatenate


class KeyLayerAgent(Agent):
    def reset(self):
        super().reset()
        self.layer_masks = None

    def receive(self, message, *, operation):
        if operation != 'kv':
            return super().receive(message, operation=operation)
        message = message.to(self.device)
        selected = int(message.info['layer'])
        key, value = (message.tensors[f'{kind}.{selected}'] for kind in ('key', 'value'))
        self.cache = DynamicCache([(key if i == selected else key[..., :0, :],
                                    value if i == selected else value[..., :0, :])
                                   for i in range(self.model.config.num_hidden_layers)])
        mask = message.tensors['mask']
        self.cache_mask = mask
        empty = mask[:, :0]
        self.layer_masks = [mask if i == selected else empty
                            for i in range(self.model.config.num_hidden_layers)]
        self.logits = None

    def select_cache_rows(self, indices):
        super().select_cache_rows(indices)
        selected = {id(mask): mask[indices] for mask in self.layer_masks}
        self.layer_masks = [selected[id(mask)] for mask in self.layer_masks]

    def _forward(self, *, input_ids=None, inputs_embeds=None, past_key_values=None,
                 attention_mask=None, position_ids=None, logits_to_keep=1,
                 start_layer=0, skip_logits=False, **kwargs):
        backbone = self.model.model
        hidden = backbone.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, width = hidden.shape[:2]
        cache = past_key_values if past_key_values is not None else DynamicCache()
        if self.layer_masks is None:
            empty = torch.zeros(batch, 0, dtype=torch.bool, device=self.device)
            self.layer_masks = [empty] * len(backbone.layers)
        current = (attention_mask[:, -width:].bool() if attention_mask is not None else
                   torch.ones(batch, width, dtype=torch.bool, device=self.device))
        if position_ids is None:
            offset = self.cache_mask.sum(-1) if self.cache_mask is not None else 0
            position_ids = torch.arange(width, device=self.device)[None] + offset
        angles = backbone.rotary_emb(hidden, position_ids)
        prepared = {}
        for i in range(start_layer, len(backbone.layers)):
            previous = self.layer_masks[i]
            group = id(previous)
            if group not in prepared:
                valid = torch.cat((previous, current), -1)
                causal = torch.arange(valid.shape[1], device=self.device)[None] <= (
                    previous.shape[1] + torch.arange(width, device=self.device)[:, None])
                allowed = causal[None, None] & valid[:, None, None]
                mask = torch.zeros(allowed.shape, dtype=hidden.dtype, device=self.device)
                mask.masked_fill_(~allowed, torch.finfo(hidden.dtype).min)
                prepared[group] = valid, mask
            valid, mask = prepared[group]
            hidden = backbone.layers[i](hidden, attention_mask=mask, position_ids=position_ids,
                                        past_key_values=cache, use_cache=True, position_embeddings=angles)
            self.layer_masks[i] = valid
        hidden = backbone.norm(hidden)
        if skip_logits:
            return CausalLMOutputWithPast(logits=hidden.new_empty((batch, 0, 0)), past_key_values=cache)
        selected = hidden if logits_to_keep == 0 else hidden[:, -logits_to_keep:]
        return CausalLMOutputWithPast(logits=self.model.lm_head(selected), past_key_values=cache)


class KeyLayer(Bridge):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, message, *, sender, receiver):
        return Message({name: value for name, value in message.tensors.items()
                        if name in ('mask', f'key.{self.layer}', f'value.{self.layer}')},
                       info={'layer': self.layer})


class Recipe(Manager):
    supports_batch = True

    def __init__(self, agents, *, selected, latent_steps=20, **kwargs):
        if len(selected) != 1:
            raise ValueError('KITE requires one calibrated key layer')
        self.layer = selected[0]
        if len({id(a.model) for a in agents.values()}) != 1:
            raise ValueError('KITE requires the same model for all agents')
        self.latent_steps = latent_steps
        super().__init__(agents, {'relay': KeyLayer(self.layer)}, **kwargs)

    def forward(self, task):
        if self.workflow == 'information':
            return self.information(task)
        tasks = task if isinstance(task, list) else [task]
        for agent in self.agents.values():
            agent.batched = True
        names = list(self.agents)
        for index, name in enumerate(names):
            agent = self.agents[name]
            with agent.capture():
                self.prepare(name, tasks, skip_logits=index != len(names) - 1)
                if index == len(names) - 1:
                    answer = self.answer(name)
                    return answer if isinstance(task, list) else answer[0]
                for _ in range(self.latent_steps):
                    agent.step(inputs_embeds=agent.hidden, start_layer=self.layer, phase='latent')
            self.communicate(name, names[index + 1], 'relay', kind='kv', operation='kv',
                             layers=[self.layer], release_sender=True)

    def information(self, task):
        tasks = task if isinstance(task, list) else [task]
        for agent in self.agents.values():
            agent.batched = True
        messages = []
        for name, sender in self.agents.items():
            if name == 'receiver':
                continue
            with sender.capture():
                self.prepare(name, tasks, skip_logits=True)
                for _ in range(self.latent_steps):
                    sender.step(inputs_embeds=sender.hidden, start_layer=self.layer, phase='latent')
            messages.append(self.deliver(sender.send('kv', layers=[self.layer]), name, 'receiver', 'relay'))
            sender.reset()
        self.agents['receiver'].receive(concatenate(messages), operation='kv')
        self.prepare('receiver', tasks)
        answer = self.answer()
        return answer if isinstance(task, list) else answer[0]
