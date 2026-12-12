"""Full-layer KVComm control: rephase independent sender keys to global positions."""
import torch

from latentcommbench.core import Message
from recipe.KVComm.recipe import Recipe as KVComm


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def rephase(key, old_angles, new_angles, valid):
    old_cos, old_sin = (x.float()[:, None] for x in old_angles)
    new_cos, new_sin = (x.float()[:, None] for x in new_angles)
    value = key.float()
    content = (value * old_cos - rotate_half(value) * old_sin) / (old_cos.square() + old_sin.square())
    shifted = content * new_cos + rotate_half(content) * new_sin
    return torch.where(valid[:, None, :, None], shifted.to(key.dtype), key)


class Recipe(KVComm):
    def prepare_evidence(self, task):
        depth = self.agents['receiver'].model.config.num_hidden_layers
        if self.bridges['select'].selected != set(range(depth)):
            raise ValueError('Position alignment control requires all layers')
        offset = None

        def align(module, args, kwargs, message):
            nonlocal offset
            sender = kwargs['sender']
            if sender.model.model.rotary_emb.rope_type != 'default':
                raise ValueError('This control supports fixed-frequency Qwen3 RoPE only')
            mask = message.tensors['mask'].bool()
            lengths = mask.sum(-1)
            if offset is None:
                offset = lengths
                return message  # Do not round-trip the unshifted first sender.
            local = (mask.long().cumsum(-1) - 1).clamp_min(0)
            rotary = sender.model.model.rotary_emb
            dummy = torch.empty(1, device=mask.device, dtype=torch.float32)
            old = rotary(dummy, local)
            new = rotary(dummy, local + offset[:, None])
            tensors = dict(message.tensors)
            for name, key in message.tensors.items():
                if name.startswith('key.'):
                    tensors[name] = rephase(key, old, new, mask)
            offset = offset + lengths
            return Message(tensors, text=message.text, info=dict(message.info))

        handle = self.bridges['select'].register_forward_hook(align, with_kwargs=True)
        try:
            return super().prepare_evidence(task)
        finally:
            handle.remove()
