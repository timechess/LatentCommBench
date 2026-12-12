"""Experiment B: injection statistics at fixed receiver inputs U_l (C2C, DenseComm, Draft-KV)."""
from contextlib import contextmanager

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from latentcommbench.core import Message
from recipe.C2C.projector_ops import flatten, modulation
from recipe.DenseComm.recipe import rope, rotate
from recipe.DraftKV.recipe import external_attention
from .intervention import SWAP, transform
from .plan import shifted_rows


class Prefix:
    """Stand-in cache: Qwen3Attention only calls ``update``, so a variant prefix needs nothing else."""
    def __init__(self, keys, values):
        self.keys, self.values = keys, values

    def update(self, key, value, layer_idx):
        return torch.cat((self.keys, key), 2), torch.cat((self.values, value), 2)


def allowed_mask(mask, batch, queries, keys, device):
    """Bool [B,1,Q,K] (True = attend) from whatever mask the model was given."""
    if mask is None:
        return (torch.arange(keys, device=device)[None, :] <= (keys - queries + torch.arange(queries, device=device))[:, None]
                )[None, None].expand(batch, 1, queries, keys).clone()
    return mask.clone() if mask.dtype == torch.bool else mask == 0


def attend(attn, hidden, angles, allowed, keys, values):
    # ``forward`` rather than ``__call__``: production hooks (Draft-KV's branch) must not run in the recomputation.
    out, _ = attn.forward(hidden_states=hidden, position_embeddings=angles, attention_mask=allowed,
                          past_key_values=Prefix(keys, values))
    return out


def message_mass(attn, hidden, angles, allowed, keys, width, chunk=4):
    """Attention probability on the first ``width`` (message) slots, averaged over heads: [B,Q]."""
    batch, queries, _ = hidden.shape
    q = attn.q_norm(attn.q_proj(hidden).view(batch, queries, -1, attn.head_dim)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden).view(batch, queries, -1, attn.head_dim)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *angles)
    keys = torch.cat((keys, k), 2).repeat_interleave(q.shape[1] // k.shape[1], 1)
    out = []
    for s in range(0, batch, chunk):
        scores = (q[s:s + chunk].float() @ keys[s:s + chunk].float().transpose(-1, -2)) * attn.scaling
        probs = scores.masked_fill(~allowed[s:s + chunk], float('-inf')).softmax(-1)
        out.append(probs[..., :width].sum(-1).mean(1))
    return torch.cat(out)


def branch_entropy(attn, hidden, key, mask, chunk=8):
    """Entropy of the Draft-KV branch's own softmax over message slots, averaged over heads: [B,Q]."""
    batch, queries, _ = hidden.shape
    q = attn.q_norm(attn.q_proj(hidden).view(batch, queries, -1, attn.head_dim)).transpose(1, 2)
    key = attn.k_norm(key.to(q)).repeat_interleave(q.shape[1] // key.shape[1], 1)
    out = []
    for s in range(0, batch, chunk):
        scores = (q[s:s + chunk] @ key[s:s + chunk].transpose(-1, -2)) * (attn.head_dim ** -.5)
        scores = scores.masked_fill(~mask[s:s + chunk, None, None].bool(), torch.finfo(scores.dtype).min)
        p = torch.softmax(scores.float(), -1)
        out.append(-(p * p.clamp_min(1e-20).log()).sum(-1).mean(1))
    return torch.cat(out)


def token_mean(x, valid):
    """Mean over valid response tokens: [B,Q] -> [B]."""
    return (x * valid).sum(1) / valid.sum(1).clamp_min(1)


class Probe:
    """Wrap one matched teacher-forced replay: ``with probe: replay(..., around=probe.around)``.

    At every injection layer the receiver input U_l is fixed (taken from the matched forward) and only the
    message is replaced, so differences are attributable to the message alone. Results land in ``stats``.
    """
    def __init__(self, manager, method, state, valid, *, seed, tolerance=.02):
        self.manager, self.method, self.state = manager, method, state
        self.receiver = manager.agents['receiver']
        self.bridge = next(iter(manager.bridges.values()))
        self.tokens = valid[:, :-1].float()
        self.rows = shifted_rows(len(state.ids))
        self.seed, self.tolerance, self.swap = seed, tolerance, SWAP[method]
        self.stats, self.errors, self.native, self.handle = {}, {}, None, None

    def layers(self):
        """[(receiver layer, source layer)] actually injected."""
        b = self.bridge
        if self.method == 'C2C':
            return list(enumerate(b.mapping))
        if self.method == 'DenseComm':
            return list(enumerate(b.layers))
        return [(int(t), s) for t, s in b.mapping.items()]

    def __enter__(self):
        if self.method == 'C2C':
            def grab(module, args, kwargs):
                # Native receiver cache before fusion replaces it.
                self.native = {k: v for k, v in kwargs['receiver'].send('kv').tensors.items() if k != 'mask'}
            self.handle = self.bridge.register_forward_pre_hook(grab, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()

    @contextmanager
    def around(self):
        layers = self.receiver.model.model.layers
        handles = [layers[l].self_attn.register_forward_hook(self.observe(l, s), with_kwargs=True)
                   for l, s in self.layers()]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def observe(self, layer, source):
        def hook(module, args, kwargs, output):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            queries = hidden.shape[1]
            cache = kwargs['past_key_values'].layers[layer]
            keys, values = cache.keys[:, :, :-queries], cache.values[:, :, :-queries]
            allowed = allowed_mask(kwargs.get('attention_mask'), hidden.shape[0], queries,
                                   keys.shape[2] + queries, hidden.device)
            ctx = dict(attn=module, layer=layer, source=source, hidden=hidden,
                       angles=kwargs['position_embeddings'], keys=keys, values=values, allowed=allowed)
            self.stats[layer] = self.measure(ctx, output[0])
        return hook

    def sub(self, source):
        t = self.state.message.tensors
        return Message({n: t[n] for n in ('mask', f'key.{source}', f'value.{source}')})

    def change(self, sub, condition, rows=None):
        return transform(sub, condition, self.state.ids, rows, seed=self.seed, swap=self.swap)

    def dense_kv(self, layer, sub):
        """DenseComm bridge output for one receiver layer: RoPE removed with the sender's, restored with the receiver's."""
        b, source = self.bridge, self.bridge.layers[layer]
        mask = sub.tensors['mask'].to(self.receiver.device)
        path = b.paths[layer]
        key, value = (sub.tensors[f'{k}.{source}'].to(path.w1) for k in ('key', 'value'))
        key = rotate(key, rope(self.manager.agents['sender'], mask), inverse=True)
        key, value = path(key[:, b.groups], value[:, b.groups])
        dtype = self.receiver.model.get_input_embeddings().weight.dtype
        return rotate(key, rope(self.receiver, mask)).to(dtype), value.to(dtype), mask

    def draft_kv(self, layer, source, sub):
        """Draft-KV projected memory (pre-RoPE) for one target layer."""
        b = self.bridge
        out = []
        for kind, linear in zip(('key', 'value'), b.paths[str(layer)]):
            x = sub.tensors[f'{kind}.{source}'].to(linear.weight).transpose(1, 2).flatten(2)
            out.append(linear(x).reshape(*x.shape[:2], b.heads, b.dim).transpose(1, 2))
        return out[0], out[1], sub.tensors['mask'].to(self.receiver.device)

    def prefix(self, ctx, sub):
        """C2C/DenseComm: (keys, values, allowed) of the receiver cache under ``sub``; ``sub=None`` is no message."""
        keys, values, allowed, layer = ctx['keys'], ctx['values'], ctx['allowed'], ctx['layer']
        if self.method == 'C2C':
            fused = {}
            for kind in ('key', 'value'):
                base = self.native[f'{kind}.{layer}']
                if sub is None:
                    fused[kind] = base
                else:
                    path = self.bridge.paths[layer][kind]
                    weight = path.input.weight
                    fused[kind] = path(sub.tensors[f'{kind}.{ctx["source"]}'].to(weight), base.to(weight),
                                       self.bridge.temperature).to(base.dtype)
            width = fused['key'].shape[2]
            return (torch.cat((fused['key'], keys[:, :, width:]), 2),
                    torch.cat((fused['value'], values[:, :, width:]), 2), allowed)
        width = self.state.message.tensors['mask'].shape[1]
        if sub is None:
            return keys[:, :, width:], values[:, :, width:], allowed[..., width:]
        key, value, mask = self.dense_kv(layer, sub)
        changed = allowed.clone()
        changed[..., :width] = mask[:, None, None, :]
        return torch.cat((key, keys[:, :, width:]), 2), torch.cat((value, values[:, :, width:]), 2), changed

    def base(self, ctx):
        """A_l(empty): the attention output with no message, FP32."""
        keys, values, allowed = ((ctx['keys'], ctx['values'], ctx['allowed']) if self.method == 'DraftKV'
                                 else self.prefix(ctx, None))
        return attend(ctx['attn'], ctx['hidden'], ctx['angles'], allowed, keys, values).float()

    def delta(self, ctx, sub, base):
        """Delta_l(m) = A_l(m) - A_l(empty), FP32, at the fixed receiver input."""
        if self.method == 'DraftKV':
            key, value, mask = self.draft_kv(ctx['layer'], ctx['source'], sub)
            gate = self.bridge.gates[str(ctx['layer'])]
            return external_attention(ctx['attn'], ctx['hidden'], key, value, mask, gate).float()
        keys, values, allowed = self.prefix(ctx, sub)
        return attend(ctx['attn'], ctx['hidden'], ctx['angles'], allowed, keys, values).float() - base

    def cosine(self, a, b):
        """Per-question mean over response positions of cos(a, b) [B]; positions where either is zero are skipped, NaN if none."""
        na, nb = a.norm(dim=-1), b.norm(dim=-1)
        weight = self.tokens * ((na > 0) & (nb > 0))
        cos = (a * b).sum(-1) / (na * nb).clamp_min(1e-30)
        total = weight.sum(1)
        return torch.where(total > 0, (cos * weight).sum(1) / total.clamp_min(1), torch.full_like(total, float('nan')))

    def measure(self, ctx, real):
        """Per-question statistics [B] for one layer; raises if the recomputed matched output disagrees with the real one."""
        norm = lambda x: token_mean(x.norm(dim=-1), self.tokens)
        sub = self.sub(ctx['source'])
        base = self.base(ctx)
        matched = self.delta(ctx, sub, base)
        error = ((real.float() - base - matched).norm() / real.float().norm()).item()
        if error > self.tolerance:
            raise RuntimeError(f'Layer {ctx["layer"]}: recomputed attention differs from the real forward ({error:.4f})')
        a0, dm = norm(base), norm(matched)
        cosine = 0
        for rows in self.rows:
            other = self.delta(ctx, self.change(sub, 'swap', rows), base)
            cosine = cosine + self.cosine(matched, other)
        noise = self.change(sub, 'gaussian')
        out = dict(rho=dm / a0, specificity=1 - cosine / len(self.rows),
                   rho_gauss=norm(self.delta(ctx, noise, base)) / a0, base_norm=a0, delta_norm=dm)
        attn, hidden = ctx['attn'], ctx['hidden']
        if self.method == 'DenseComm':
            width = self.state.message.tensors['mask'].shape[1]
            for name, message in (('alpha', sub), ('alpha_gauss', noise)):
                keys, _, allowed = self.prefix(ctx, message)
                out[name] = token_mean(message_mass(attn, hidden, ctx['angles'], allowed, keys, width), self.tokens)
        if self.method == 'DraftKV':
            key, _, mask = self.draft_kv(ctx['layer'], ctx['source'], sub)
            out['entropy'] = token_mean(branch_entropy(attn, hidden, key, mask), self.tokens)
        if self.method == 'C2C':
            mask = sub.tensors['mask'].float()
            for kind in ('key', 'value'):
                path = self.bridge.paths[ctx['layer']][kind]
                weight = path.input.weight
                source = sub.tensors[f'{kind}.{ctx["source"]}'].to(weight)
                local = self.native[f'{kind}.{ctx["layer"]}'].to(weight)
                state = path.common(path.input(torch.cat((flatten(source), flatten(local)), -1)))
                scale = modulation(state, path.scalar).sigmoid().squeeze(-1)
                out[f'modulation_{kind}'] = (scale * mask[:, None]).sum(-1) / mask.sum(-1, keepdim=True).clamp_min(1)
        self.errors[ctx['layer']] = error
        return {name: value.float().cpu() for name, value in out.items()}

    def static(self):
        """Gate values read from the loaded bridge parameters, per injected layer."""
        b, out = self.bridge, {}
        for layer, _ in self.layers():
            if self.method == 'C2C':
                out[layer] = {kind: not b.paths[layer][kind]._gate_closed for kind in ('key', 'value')}
            elif self.method == 'DenseComm':
                out[layer] = dict(gamma=b.paths[layer].gate.sigmoid().tolist())
            else:
                out[layer] = dict(gate=b.gates[str(layer)].tanh().abs().tolist())
        return out

    def records(self):
        """One row per (layer, question); vector-valued statistics become lists."""
        rows = []
        for layer, values in sorted(self.stats.items()):
            for i, sample in enumerate(self.state.ids):
                rows.append(dict(id=sample, layer=layer, **{
                    k: (v[i].tolist() if v.ndim > 1 else float(v[i])) for k, v in values.items()}))
        return rows
