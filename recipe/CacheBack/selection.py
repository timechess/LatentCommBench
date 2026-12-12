"""Batched adaptation of upstream CacheBack's FP32 support capture.

Adapted from agentcacheback/cacheback (c9cbefa), Apache-2.0; see LICENSE.upstream.
The original attention backend still computes model outputs. Scoring separately
reduces unpadded query/key rows in chunks on a private cache.
"""

from contextvars import ContextVar
from copy import deepcopy
from importlib import import_module
from threading import RLock

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from torch.nn import functional as F
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

_IMPLEMENTATION = 'latentcommbench_cacheback_capture'
_ACTIVE = ContextVar('cacheback_capture', default=None)
_LOCK = RLock()


def pool(values):
    length = values.shape[-1]
    return F.max_pool1d(values.reshape(-1, 1, length), 7, stride=1, padding=3).reshape(values.shape)


class SupportFold:
    """Upstream p=2 moments, reduced over request rows and summed over layers."""

    def __init__(self, memory, rows, device):
        self.memory, self.rows = memory, rows
        self.future = torch.ones(rows, rows, dtype=torch.bool, device=device).triu(1)
        self.votes = self.energy = self.row_energy = None
        self.heads = 1

    @staticmethod
    def add(total, value):
        return value if total is None else total + value

    def __call__(self, query, key, scaling):
        if key.shape[2] != self.memory + self.rows or query.shape[2] != self.rows:
            raise RuntimeError('CacheBack scoring requires the entire sender cache')
        heads, kv_heads = query.shape[1], key.shape[1]
        groups = heads // kv_heads
        key_t = key[:, :, None].expand(-1, -1, groups, -1, -1).flatten(1, 2).transpose(2, 3)
        rowsum = row_energy = None
        for start in range(0, self.rows, 256):
            end = min(start + 256, self.rows)
            logits = (torch.matmul(query[:, :, start:end], key_t) * scaling)[0]
            logits[..., self.memory:].masked_fill_(self.future[start:end], float('-inf'))
            weights = torch.softmax(logits, dim=-1, dtype=torch.float32)[..., :self.memory]
            self.votes = self.add(self.votes, weights.sum(dim=(0, 1)))
            grouped = weights.view(kv_heads, groups, end - start, self.memory).mean(1)
            rowsum = self.add(rowsum, grouped.sum(1))
            row_energy = self.add(row_energy, (pool(grouped) * 256.0).square().sum((0, 1)))
        self.heads = heads
        self.energy = self.add(self.energy, (pool(rowsum / self.rows) * 256.0).square().sum(0))
        self.row_energy = self.add(self.row_energy, row_energy / self.rows)

    def scores(self):
        if self.votes is None:
            raise RuntimeError('CacheBack needs at least one global attention layer')
        tiny = torch.finfo(torch.float32).tiny
        ratio = (self.row_energy / self.energy.clamp_min(tiny)).clamp_min(tiny)
        ratio = torch.where((self.row_energy == 0) & (self.energy == 0), 1.0, ratio)
        result = pool(self.votes / (self.heads * self.rows)) * ratio.square()
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError('CacheBack produced non-finite scores')
        return result


def _mask(*args, **kwargs):
    return _ACTIVE.get()['mask'](*args, **kwargs)


def _attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    state = _ACTIVE.get()
    backend = state['attention']
    if backend is None:
        backend = import_module(module.__class__.__module__).eager_attention_forward
    result = backend(module, query, key, value, attention_mask,
                     scaling=scaling, dropout=dropout, **kwargs)
    index = module.layer_idx
    state['seen'].append(index)
    if state['global'][index]:
        for i, fold in enumerate(state['folds']):
            qmask, kmask = state['query_mask'][i], state['mask_rows'][i]
            fold(query[i:i + 1, :, qmask], key[i:i + 1, :, kmask], scaling)
    return result[0], None


ALL_ATTENTION_FUNCTIONS.register(_IMPLEMENTATION, _attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(_IMPLEMENTATION, _mask)


@torch.no_grad()
def capture_scores(sender, query_ids, query_mask, layers=None):
    """Score each example without changing the sender cache, masks or logits."""
    model = sender.model
    if layers is not None:
        layers = tuple(layers)
        if (not layers or any(type(index) is not int for index in layers)
                or len(set(layers)) != len(layers)
                or min(layers) < 0 or max(layers) >= model.config.num_hidden_layers):
            raise ValueError('CacheBack score layers must be unique valid zero-based indices')
        layers = set(layers)
    source_mask = sender.cache_mask
    mask = torch.cat((source_mask, query_mask), dim=1)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -query_ids.shape[1]:]
    if bool((mask.sum(-1) > model.config.max_position_embeddings).any()):
        raise ValueError('sender state plus request exceeds the model context limit')
    if bool((query_mask.sum(-1) == 0).any()):
        raise ValueError('CacheBack request must contain at least one token')
    folds = [SupportFold(int(s.sum()), int(q.sum()), query_ids.device)
             for s, q in zip(source_mask, query_mask)]
    types = getattr(model.config, 'layer_types', None) or ['full'] * model.config.num_hidden_layers
    with _LOCK:
        implementation = model.config._attn_implementation
        configs = {id(module.config): module.config for module in model.modules()
                   if hasattr(module, 'config')}
        snapshot = [(config, config._attn_implementation) for config in configs.values()]
        state = dict(folds=folds, query_mask=query_mask, mask_rows=mask, seen=[],
                     attention=None if implementation == 'eager' else ALL_ATTENTION_FUNCTIONS[implementation],
                     mask=ALL_MASK_ATTENTION_FUNCTIONS[implementation])
        state['global'] = [
            'sliding' not in str(t) and 'chunked' not in str(t)
            and (layers is None or index in layers)
            for index, t in enumerate(types)
        ]
        token = _ACTIVE.set(state)
        try:
            model.set_attn_implementation(_IMPLEMENTATION)
            # DynamicLayer appends with torch.cat; independent containers can share
            # the unchanged prefix tensors. Other cache implementations may mutate storage.
            cache = (DynamicCache([(layer.keys, layer.values) for layer in sender.cache.layers])
                     if all(type(layer) is DynamicLayer for layer in sender.cache.layers)
                     else deepcopy(sender.cache))
            sender.forward(input_ids=query_ids, past_key_values=cache,
                           attention_mask=mask, position_ids=positions, use_cache=True,
                           skip_logits=True, phase='selection')
        finally:
            _ACTIVE.reset(token)
            try:
                model.set_attn_implementation(implementation)
            finally:
                for config, previous in snapshot:
                    config._attn_implementation = previous
        if sorted(state['seen']) != list(range(model.config.num_hidden_layers)):
            raise RuntimeError('CacheBack did not capture every attention layer')
    return [fold.scores() for fold in folds]
