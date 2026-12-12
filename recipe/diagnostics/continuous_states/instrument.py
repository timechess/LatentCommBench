"""Track physical cache slots without changing model positions or cache contents.

Hooks belong to one diagnostic run. Qwen3 attention probabilities are reconstructed
from the actual normalized Q projection and cached post-RoPE K in float32. The
model's normal SDPA forward is untouched unless prompt masking is explicitly set.
"""
from types import MethodType

import torch

CATEGORIES = ('previous_prompt', 'previous_latent', 'final_prompt', 'final_output')


def category_mass(probabilities, labels, final_index):
    """Sum key tokens, average query tokens and GQA heads, per sample.

    probabilities: [B, Hkv, queries_per_kv_head, Q, K]. Padding is label -1.
    """
    masks = [((labels >= 0) & (labels < 2 * final_index) & (labels % 2 == 0)),
             ((labels >= 0) & (labels < 2 * final_index) & (labels % 2 == 1)),
             labels == 2 * final_index, labels == 2 * final_index + 1]
    return torch.stack([(probabilities * mask[:, None, None, None, :]).sum(-1)
                        .mean((1, 2, 3)) for mask in masks], -1)


class Instrument:
    def __init__(self, manager, *, mask_previous=False, attention=False):
        self.manager = manager
        self.names = list(manager.agents)
        self.final_index = len(self.names) - 1
        self.labels = {name: {} for name in self.names}
        # False, True ('prompt'), 'prompt', 'latent' or 'all': which previous-agent keys every later agent cannot see.
        self.mask_previous = 'prompt' if mask_previous is True else mask_previous
        if self.mask_previous not in (False, 'prompt', 'latent', 'all'):
            raise ValueError(f'Unknown mask: {mask_previous!r}')
        self.attention = attention
        self.origin = self.size = None  # final agent: original batch row of every cache row (EOS compaction drops rows)
        self.active = None
        self.pending = {}
        self.sums, self.counts = {}, {}
        self.handles = []
        self.restore = []

    def __enter__(self):
        for index, (name, agent) in enumerate(self.manager.agents.items()):
            original = agent.step
            self.restore.append((agent, 'step', original))
            def step(this, _original=original, _name=name, _index=index, **kwargs):
                before = self.active
                self.active = (_name, _index, kwargs.get('phase', 'prefill'))
                try:
                    return _original(**kwargs)
                finally:
                    self.active = before
            agent.step = MethodType(step, agent)
            select = agent.select_cache_rows
            self.restore.append((agent, 'select_cache_rows', select))
            def select_rows(this, indices, _select=select, _name=name):
                _select(indices)
                self.labels[_name] = {i: value[indices] for i, value in self.labels[_name].items()}
                if _name == self.names[-1] and self.origin is not None:
                    self.origin = self.origin[indices]
            agent.select_cache_rows = MethodType(select_rows, agent)
        original = self.manager.communicate
        self.restore.append((self.manager, 'communicate', original))
        def communicate(source, target, link, **kwargs):
            result = original(source, target, link, **kwargs)
            layers = kwargs.get('layers', list(self.labels[source]))
            self.labels[target] = {i: self.labels[source][i] for i in layers}
            return result
        self.manager.communicate = communicate
        model = self.manager.agents['receiver'].model
        if model.config.model_type != 'qwen3':
            raise ValueError('These diagnostics currently support Qwen3 only')
        for layer in model.model.layers:
            attn = layer.self_attn
            self.handles.append(attn.register_forward_pre_hook(self.pre, with_kwargs=True))
            if self.attention:
                self.handles.append(attn.q_norm.register_forward_hook(self.capture_q(attn.layer_idx)))
                self.handles.append(attn.register_forward_hook(self.post, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        for obj, name, original in reversed(self.restore):
            setattr(obj, name, original)

    def pre(self, module, args, kwargs):
        if self.active is None:
            return
        name, index, phase = self.active
        x = kwargs.get('hidden_states', args[0] if args else None)
        batch, width = x.shape[:2]
        cache = kwargs.get('past_key_values')
        past = cache.get_seq_length(module.layer_idx) if cache is not None else 0
        previous = self.labels[name].get(module.layer_idx)
        if previous is None:
            previous = torch.empty(batch, 0, dtype=torch.long, device=x.device)
        if previous.shape != (batch, past):
            raise RuntimeError(f'Cache provenance mismatch: {name} layer {module.layer_idx}: '
                               f'{previous.shape} versus {(batch, past)}')
        # Agent.step has already updated its full valid-token mask. Keep that mask
        # unchanged: it is also the source of original RoPE positions.
        agent = self.manager.agents[name]
        current = agent.cache_mask[:, -width:].bool()
        code = 2 * index + int(phase in ('latent', 'decode'))
        new = torch.full((batch, width), code, device=x.device, dtype=torch.long)
        new.masked_fill_(~current, -1)
        labels = torch.cat((previous, new), -1)
        self.labels[name][module.layer_idx] = labels
        mask = kwargs.get('attention_mask')
        if self.mask_previous:
            blocked = (labels >= 0) & (labels < 2 * index)
            if self.mask_previous != 'all':
                blocked &= labels % 2 == (0 if self.mask_previous == 'prompt' else 1)
            if bool(blocked.any()):
                if mask is None:
                    allowed = (torch.arange(past + width, device=x.device)[None, :] <=
                               past + torch.arange(width, device=x.device)[:, None])
                    allowed = allowed[None, None] & (labels >= 0)[:, None, None, :]
                    mask = torch.zeros(batch, 1, width, past + width, device=x.device, dtype=x.dtype)
                    mask.masked_fill_(~allowed, torch.finfo(x.dtype).min)
                else:
                    mask = mask.clone()
                if mask.dtype == torch.bool:
                    mask = mask & ~blocked[:, None, None, :]
                else:
                    mask = mask.masked_fill(blocked[:, None, None, :], torch.finfo(mask.dtype).min)
                kwargs = dict(kwargs, attention_mask=mask)
        if index == self.final_index and phase == 'prefill':
            self.origin, self.size = torch.arange(batch, device=x.device), batch
        if self.attention and index == self.final_index and phase == 'decode':
            if module.sliding_window is not None:
                raise ValueError('Sliding-window attention requires additional probability masking')
            if width != 1:
                raise ValueError('Attention analysis uses one output token per forward')
            # The query is the fed token. Rows whose fed token is the terminal EOS (or that already stopped)
            # are not queries. A length-capped output's last token is never fed, so it is not observed.
            self.pending[module.layer_idx] = dict(mask=mask, labels=labels, valid=current[:, 0],
                                                  angles=kwargs['position_embeddings'])
        return args, kwargs

    def capture_q(self, layer):
        def capture(module, args, output):
            if layer in self.pending:
                self.pending[layer]['q'] = output.transpose(1, 2)
        return capture

    def post(self, module, args, kwargs, output):
        item = self.pending.pop(module.layer_idx, None)
        if item is None:
            return
        q = item['q']
        cos, sin = item['angles']
        first, second = q.chunk(2, dim=-1)
        q = q * cos.unsqueeze(1) + torch.cat((-second, first), -1) * sin.unsqueeze(1)
        k = kwargs['past_key_values'].layers[module.layer_idx].keys
        batch, heads, queries, dim = q.shape
        kvheads = k.shape[1]
        q = q.reshape(batch, kvheads, heads // kvheads, queries, dim).float()
        logits = torch.einsum('bhgqd,bhkd->bhgqk', q, k.float()) * module.scaling
        mask = item['mask']
        if mask is not None:
            mask = mask[:, :, -queries:, :k.shape[-2]].unsqueeze(2)
            logits = logits.masked_fill(~mask, float('-inf')) if mask.dtype == torch.bool else logits + mask.float()
        logits.masked_fill_((item['labels'] < 0)[:, None, None, None, :], float('-inf'))
        mass = category_mass(logits.softmax(-1), item['labels'], self.final_index)
        i = module.layer_idx
        rows = self.origin[item['valid']]
        if i not in self.sums:
            self.sums[i], self.counts[i] = mass.new_zeros(self.size, 4), mass.new_zeros(self.size)
        self.sums[i].index_add_(0, rows, mass[item['valid']])
        self.counts[i].index_add_(0, rows, torch.ones_like(rows, dtype=mass.dtype))

    def result(self, row=0):
        """Per-layer category masses of one original batch row; empty if it had no output queries."""
        out = []
        for i in sorted(self.sums):
            count = int(self.counts[i][row])
            if not count:
                return []
            mass = self.sums[i][row] / count
            if abs(float(mass.sum()) - 1) > 1e-5:
                raise RuntimeError(f'Attention categories fail to sum to one at layer {i}')
            out.append(dict(layer=i, output_tokens=count, **dict(zip(CATEGORIES, mass.tolist()))))
        return out
