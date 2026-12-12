"""Condition operators on a sender message: identity, zero, norm-matched Gaussian, donor swap."""
from hashlib import sha256

import torch

from latentcommbench.core import Message

METHODS = ('LatentMAS', 'KITE', 'C2C', 'DenseComm', 'DraftKV')
CONDITIONS = ('matched', 'matched_prime', 'zero', 'gaussian', 'swap')
# How a swap treats masks: the donor message and mask travel together, only slots are copied under
# the recipient's mask (C2C), or donor tokens are re-aligned by token position under the recipient's mask.
SWAP = {'C2C': 'slot', 'DenseComm': 'travel', 'DraftKV': 'travel'}


def random_seed(seed, sample_id, tensor_name):
    text = f'message-intervention\0{seed}\0{sample_id}\0{tensor_name}'
    return int.from_bytes(sha256(text.encode()).digest()[:8], 'little') % (2**63 - 1)


def gaussian_like(original, seed, sample_id, name):
    """Gaussian directions per layer/KV head/token, rescaled to the original L2 norm (FP32 math)."""
    generator = torch.Generator(device=original.device)
    generator.manual_seed(random_seed(seed, sample_id, name))
    noise = torch.randn(original.shape, device=original.device, dtype=torch.float32, generator=generator)
    scale = original.float().norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return noise * scale


def replace_selected(value, selected, mode, ids, seed, name, donors=None):
    """Zero/Gaussian/ordinal-swap on selected [B,S] slots of [B,H,S,D]; every other slot is untouched."""
    result = value.clone()
    for row, sample_id in enumerate(ids):
        indices = selected[row].nonzero(as_tuple=True)[0]
        original = value[row].index_select(1, indices)
        if mode == 'zero':
            new = torch.zeros_like(original)
        elif mode == 'gaussian':
            new = gaussian_like(original, seed, sample_id, name).to(value.dtype)
        elif mode == 'swap':
            donor_indices = selected[donors[row]].nonzero(as_tuple=True)[0]
            if len(indices) != len(donor_indices):
                raise ValueError('Latent exchange requires equal numbers of latent slots')
            new = value[donors[row]].index_select(1, donor_indices)
        else:
            raise ValueError(f'Unknown intervention: {mode}')
        result[row].index_copy_(1, indices, new)
    return result


def swap_by_slot(value, mask, donors):
    """Donor rows with their invalid slots zeroed; the recipient's mask stays in force."""
    return value.masked_fill(~mask[:, None, :, None], 0)[donors]


def swap_by_position(value, mask, donors):
    """Donor token p lands on the recipient's p-th valid slot; surplus is dropped, shortfall stays zero."""
    result = torch.zeros_like(value)
    for row, donor in enumerate(donors.tolist()):
        dst = mask[row].nonzero(as_tuple=True)[0]
        src = mask[donor].nonzero(as_tuple=True)[0]
        n = min(len(dst), len(src))
        result[row].index_copy_(1, dst[:n], value[donor].index_select(1, src[:n]))
    return result


def transform(message, mode, ids, donors, *, seed, swap='travel', latent_masks=None, layers=None):
    """Return a changed copy of ``message``; ``matched`` conditions are the identity operator.

    latent_masks {layer: [B,S] bool}: only those slots change (LatentMAS/KITE).
    layers: restrict to these source layers (per-layer swap); a travelling mask cannot move
    for one layer, so such swaps fall back to position alignment under the recipient mask.
    """
    if mode not in CONDITIONS:
        raise ValueError(mode)
    if mode in ('matched', 'matched_prime'):
        return message
    if mode == 'swap':
        if donors is None:
            raise ValueError('swap needs donor rows')
        donors = torch.as_tensor(donors, dtype=torch.long)
    output = dict(message.tensors)
    mask = message.tensors.get('mask')
    names = [n for n in message.tensors if n.startswith(('key.', 'value.'))
             and (layers is None or int(n.split('.')[1]) in layers)]
    if mode == 'swap' and latent_masks is None and swap == 'travel' and layers is None:
        for name, value in message.tensors.items():
            output[name] = value[donors.to(value.device)]
    else:
        for name in names:
            value = message.tensors[name]
            if latent_masks is not None:
                selected = latent_masks[int(name.split('.')[1])].to(value.device).bool()
                output[name] = replace_selected(value, selected, mode, ids, seed, name, donors)
            elif mode == 'swap':
                row_mask = mask.to(value.device).bool()
                move = swap_by_slot if swap == 'slot' else swap_by_position
                output[name] = move(value, row_mask, donors.to(value.device))
            else:
                output[name] = replace_selected(value, mask.to(value.device).bool(), mode, ids, seed, name)
    return Message(output, text=message.text, info=dict(message.info))
