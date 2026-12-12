from transformers import DynamicCache

from .types import Message


def export(cache, layers=None, start=0, end=None):
    """Export selected native-cache layers as tensor views.
    
    Args:
        cache (DynamicCache): Transformers DynamicCache with populated layers.
        layers (Iterable[int] | None): Iterable of source layer IDs; None exports all layers.
        start (int): First token position, inclusive.
        end (int | None): Last token position, exclusive; None keeps the suffix.
    
    Returns:
        result (Message): ``key.i`` / ``value.i`` tensors in [B,Hkv,S,Dh] layout.
    
    No device transfer, clone, detach or positional re-encoding occurs. Masks
    are attached by Agent.send, not by this low-level helper."""
    layers = range(len(cache.layers)) if layers is None else layers
    return Message(
        {
            f"{kind}.{i}": getattr(cache.layers[i], attr)[..., start:end, :]
            for i in layers
            for kind, attr in (("key", "keys"), ("value", "values"))
        }
    )


def install(message):
    """Create a native cache container from contiguous receiver-layer tensors.
    
    Args:
        message (Message): Key/value pairs indexed from zero with no missing layer.
    
    Returns:
        result (DynamicCache): New container referencing the payload tensors.
    
    Raises:
        ValueError: Layer indices are not contiguous.
    
    This does not align tokenizers, change RoPE, or build sparse attention masks.
    A new container prevents container-level sharing, not tensor-storage aliasing."""
    indices = sorted(
        int(k.split(".")[1]) for k in message.tensors if k.startswith("key.")
    )
    if indices != list(range(len(indices))):
        raise ValueError("Receiving KV requires a contiguous set of receiver layers")
    return DynamicCache(
        [(message.tensors[f"key.{i}"], message.tensors[f"value.{i}"]) for i in indices]
    )


def concatenate(messages):
    """Fan in independent cache segments without rerotating their local RoPE keys.

    Masks retain per-sender padding; receiver positions count only valid tokens.
    Sparse layers may contribute zero rows from later senders (one shared sink).
    """
    import torch
    if not messages:
        raise ValueError('At least one sender message is required')
    keys = set(messages[0].tensors)
    if any(set(message.tensors) != keys or message.info != messages[0].info for message in messages):
        raise ValueError('Sender messages must use the same layer layout')
    tensors, masks = {}, {}
    for key in messages[0].tensors:
        values = [message.tensors[key] for message in messages]
        if key == 'mask' or key.startswith('mask.'):
            identity = tuple(id(value) for value in values)
            if identity not in masks:
                masks[identity] = torch.cat(values, dim=-1)
            tensors[key] = masks[identity]
        elif key.startswith(('key.', 'value.')):
            tensors[key] = torch.cat(values, dim=-2)
        else:
            raise ValueError(f'Unexpected KV tensor: {key}')
    return Message(tensors, info=dict(messages[0].info))
