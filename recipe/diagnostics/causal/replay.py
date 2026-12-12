"""Capture a batch's sender-side state once, then re-run only the receiver under any message.

Both phases drive the unchanged production recipe through ``Manager.run``:
* capture stops the run at the sender->receiver boundary and keeps the message;
* replay stubs the sender computation (trained methods) or resumes at the receiver (latent methods).
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace

import torch

from latentcommbench.core import Message
from recipe.diagnostics.continuous_states.instrument import Instrument

LATENT = ('LatentMAS', 'KITE')
_MISSING = object()


class Stop(Exception):
    """Raised inside a production run once the boundary has been recorded."""


@contextmanager
def patched(*items):
    """Temporarily set instance attributes (obj, name, value); restore even on errors."""
    old = [(obj, name, obj.__dict__.get(name, _MISSING)) for obj, name, _ in items]
    for obj, name, value in items:
        setattr(obj, name, value)
    try:
        yield
    finally:
        for obj, name, value in reversed(old):
            if value is _MISSING:
                obj.__dict__.pop(name, None)
            else:
                setattr(obj, name, value)


@dataclass
class State:
    """Sender-side state of one batch. ``message`` is post-bridge for latent methods, pre-bridge otherwise."""
    ids: list
    message: Message
    latent_masks: dict | None = None      # LatentMAS/KITE: {layer: [B,S] bool} of latent slots
    draft_ids: torch.Tensor | None = None  # DraftKV: greedy draft tokens [B,T] and validity
    draft_mask: torch.Tensor | None = None

    def select(self, rows):
        rows = torch.as_tensor(rows, device=self.message.tensors['mask'].device)
        pick = lambda t: None if t is None else t[rows.to(t.device)]
        message = Message({k: v[rows.to(v.device)] for k, v in self.message.tensors.items()},
                          self.message.text, dict(self.message.info))
        masks = None if self.latent_masks is None else {k: pick(v) for k, v in self.latent_masks.items()}
        return replace(self, ids=[self.ids[i] for i in rows.tolist()], message=message,
                       latent_masks=masks, draft_ids=pick(self.draft_ids), draft_mask=pick(self.draft_mask))


@dataclass
class Forced:
    """Teacher-forced receiver outputs: logits at response position 0 and final-norm states for 1..L-1."""
    first: torch.Tensor
    hidden: torch.Tensor


def capture(manager, method, tasks):
    """Run the sender side once and return its State (receiver work is never executed)."""
    sender = manager.agents.get('sender')
    found = {}
    if method in LATENT:
        with Instrument(manager) as tracker:
            deliver = manager.deliver

            def record(message, source, target, link, **kwargs):
                out = deliver(message, source, target, link, **kwargs)
                if target == 'receiver':
                    found['message'] = out
                return out

            def stop(name, task, **kwargs):
                if name != 'receiver':
                    return prepare(name, task, **kwargs)
                found['labels'] = {int(i): v.clone() for i, v in tracker.labels['receiver'].items()}
                raise Stop

            prepare = manager.prepare
            try:
                with patched((manager, 'deliver', record), (manager, 'prepare', stop)):
                    manager.run(tasks)
            except Stop:
                pass
        expected = manager.latent_steps * (len(manager.agents) - 1)
        masks = {i: (v >= 0) & (v % 2 == 1) for i, v in found['labels'].items()}
        if any(not bool((m.sum(-1) == expected).all()) for m in masks.values()):
            raise RuntimeError("The final receiver must hold every previous agent's latent slots")
        return State([t.id for t in tasks], found['message'], masks)

    def stop_deliver(message, *args, **kwargs):
        found['message'] = message
        raise Stop

    items = [(manager, 'deliver', stop_deliver)]
    if method == 'DraftKV':
        generate = sender.generate

        def draft(**kwargs):
            out = generate(**kwargs)
            found['draft'] = (sender.generated_ids.clone(), sender.generated_mask.clone())
            return out
        items.append((sender, 'generate', draft))
    try:
        with patched(*items):
            manager.run(tasks)
    except Stop:
        pass
    ids, mask = found.get('draft', (None, None))
    return State([t.id for t in tasks], found['message'], None, ids, mask)


def forced_run(receiver, response, valid, around=None):
    """Replacement for ``receiver.generate``: teacher-force ``response`` [B,L] and store hidden states.

    ``around`` is an optional context-manager factory wrapped around the response-chunk forward only.
    """
    out = {}

    def generate(**kwargs):
        norms = []
        handle = receiver.model.model.norm.register_forward_hook(lambda m, a, o: norms.append(o))
        try:
            first = receiver.logits[:, -1].float()
            if response.shape[1] > 1:
                with (around() if around is not None else nullcontext()):
                    receiver.step(input_ids=response[:, :-1], phase='decode')
        finally:
            handle.remove()
        hidden = norms[-1] if response.shape[1] > 1 else first.new_empty((len(first), 0, 0))
        out['forced'] = Forced(first, hidden)
        return [''] * len(first)
    return generate, out


def replay(manager, method, tasks, state, message, *, seed, forced=None, around=None):
    """Run the receiver on ``message``. Returns (texts, generated ids, valid) or a Forced object.

    ``forced`` = (response [B,L], valid [B,L]) selects teacher forcing instead of sampling.
    """
    receiver = manager.agents['receiver']
    sender = manager.agents.get('sender')
    kept = {}
    generate = receiver.generate

    def watch(**kwargs):
        text = generate(**kwargs)
        kept['ids'], kept['valid'] = receiver.generated_ids.clone(), receiver.generated_mask.clone()
        return text

    items = [(receiver, 'generate', watch)]
    if forced is not None:
        stub, forced_out = forced_run(receiver, *forced, around=around)
        items = [(receiver, 'generate', stub)]
    if method in LATENT:
        def resume(task):
            for agent in manager.agents.values():
                agent.batched = True
            receiver.receive(message, operation='kv')
            manager.prepare('receiver', task)
            return manager.answer('receiver')
        items.append((manager, 'forward', resume))
    else:
        deliver = manager.deliver
        items.append((manager, 'deliver', lambda _message, *a, **k: deliver(message, *a, **k)))
        if method == 'DraftKV':
            items.append((manager, 'packet', lambda tasks, *a, **k: deliver(message, 'sender', 'receiver', 'draft')))
        else:
            clean = state.message
            items += [(sender, 'step', lambda **k: None), (sender, 'send', lambda kind, **k: clean)]
    old = manager.seed
    manager.seed = seed
    try:
        with patched(*items):
            texts = manager.run(tasks)
    finally:
        manager.seed = old
    return forced_out['forced'] if forced is not None else (texts, kept['ids'], kept['valid'])
