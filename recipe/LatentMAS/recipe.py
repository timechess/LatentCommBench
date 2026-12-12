"""Latent recurrence and cumulative KV relay (Gen-Verse/LatentMAS)."""

import torch

from latentcommbench.core import Agent, Bridge, Manager
from latentcommbench.core.kv import concatenate


class LatentAgent(Agent):
    """Dense-cache mask validation and HF-compatible masked position placeholders."""
    def _forward(self, **inputs):
        mask = inputs.get('attention_mask')
        positions = inputs.get('position_ids')
        values = inputs.get('input_ids', inputs.get('inputs_embeds'))
        if mask is not None and mask.ndim == 2:
            width = values.shape[1]
            cache = inputs.get('past_key_values')
            past = cache.get_seq_length() if cache is not None else 0
            if mask.shape != (values.shape[0], past + width):
                raise ValueError('LatentMAS attention mask must cover the complete KV cache and current input')
            if positions is not None:
                inputs['position_ids'] = positions.masked_fill(~mask[:, -width:].bool(), 1)
        return super()._forward(**inputs)


class Realignment(Bridge):
    def __init__(self, model):
        super().__init__()
        with torch.no_grad():
            embedding = model.get_input_embeddings().weight.float()
            output = model.get_output_embeddings().weight.float()
            gram = output.T @ output
            gram.diagonal().add_(1e-5)
            self.register_buffer(
                "matrix", torch.linalg.solve(gram, output.T @ embedding)
            )
            self.register_buffer("target_norm", embedding.norm(dim=1).mean())

    def align(self, hidden):
        aligned = hidden.float() @ self.matrix
        return (
            aligned
            * (self.target_norm / aligned.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        ).to(hidden.dtype)


class Recipe(Manager):
    """Shared-model sequential collaboration and private-evidence transfer; also a simple
    ordered two-agent chain.
    
    The sender captures final normalized hidden states. Each latent step realigns the
    hidden vector using a fixed transformation derived from model embedding weights,
    rescales its norm and feeds it back as an input embedding. After the configured
    number of steps, the full cumulative KV cache is relayed to the next agent. Only the
    final agent generates text.
    
    Bridge key: relay. All agents must share the same model instance. Identical
    model/device/dtype specs allow the loader to share that instance. This
    implementation does not translate caches across different model architectures or
    tokenizers."""
    supports_batch = True

    def __init__(self, agents, *, latent_steps=10, **kwargs):
        models = {id(a.model) for a in agents.values()}
        if len(models) != 1:
            raise ValueError(
                "LatentMAS KV relay requires agents sharing the same model"
            )
        super().__init__(
            agents, {"relay": Realignment(next(iter(agents.values())).model)}, **kwargs
        )
        self.latent_steps = latent_steps

    def forward(self, task):
        if self.workflow == 'sequential':
            from .sequential import forward
            return forward(self, task)
        if self.workflow == 'information':
            return self.information(task)
        raise ValueError(f'LatentMAS implements sequential and information workflows, not {self.workflow}')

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
                    aligned = self.bridges['relay'].align(sender.hidden)
                    sender.emit('bridge_compute', flops=2 * aligned.numel() * aligned.shape[-1])
                    sender.step(inputs_embeds=aligned, phase='latent')
            messages.append(self.deliver(sender.send('kv'), name, 'receiver', 'relay'))
            sender.reset()
        self.agents['receiver'].receive(concatenate(messages), operation='kv')
        # The receiver owns concatenated storage; release the original sender KV views.
        messages.clear()
        self.prepare('receiver', tasks)
        answer = self.answer()
        return answer if isinstance(task, list) else answer[0]
