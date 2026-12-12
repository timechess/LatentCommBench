"""Dense heterogeneous cache alignment (arXiv:2606.13594)."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from latentcommbench.core import Bridge, Manager, Message
from latentcommbench.core.training import TrainingMixin, prepare_batch


def positions(mask):
    return (mask.long().cumsum(-1) - 1).clamp_min(0)


def rotate(key, angles, *, inverse=False):
    cos, sin = (x[:, None].to(key) for x in angles)
    half = key.shape[-1] // 2
    turned = torch.cat((-key[..., half:], key[..., :half]), dim=-1)
    if inverse:
        return (key * cos - turned * sin) / (cos.square() + sin.square())
    return key * cos + turned * sin


def rope(agent, mask):
    embedding = agent.model.get_input_embeddings().weight
    return agent.model.model.rotary_emb(embedding.new_empty(1).float(), positions(mask))


def content_start(prompt, text, cursor):
    """Find message content without matching inside a template special token."""
    candidate = cursor
    while True:
        candidate = prompt.find(text, candidate)
        if candidate < 0:
            break
        end = candidate + len(text)
        if end == len(prompt) or prompt[end] == "<":
            return candidate
        candidate += 1
    fallback = prompt.find(text, cursor)
    if fallback < 0:
        raise ValueError("DenseComm chat template does not contain message content in order")
    return fallback


def reconstruction_inputs(agents, texts):
    """Match message-content boundaries inside each model's native chat template."""
    histories = [[{'role': 'user', 'content': text.strip()}] if isinstance(text, str) else text
                 for text in texts]
    batches, ends = [], []
    for agent in agents:
        prompts = [agent.render(history) for history in histories]
        encoded = agent.tokenizer(prompts, add_special_tokens=False,
                                  return_offsets_mapping=True)
        limit = getattr(agent, "max_input_tokens", None)
        rows, boundaries = [], []
        for history, prompt, ids, offsets in zip(histories, prompts, encoded.input_ids,
                                             encoded.offset_mapping):
            rows.append({"input_ids": ids[:limit]})
            boundary, cursor, logical = {}, 0, 0
            for message in history:
                text = message['content'].strip()
                start = content_start(prompt, text, cursor)
                boundary.update({logical + end - start: i for i, (begin, end) in enumerate(offsets[:limit])
                                 if start <= begin < end <= start + len(text)})
                cursor = start + len(text)
                logical += len(text) + 1
            boundaries.append(boundary)
        padded = agent.tokenizer.pad(rows, padding=True, return_tensors="pt")
        batches.append(padded.to(agent.device))
        ends.append([{end: i + padded.input_ids.shape[1] - len(row["input_ids"])
                      for end, i in boundary.items()}
                     for row, boundary in zip(rows, boundaries)])
    matches = []
    for row, (source, target) in enumerate(zip(*ends)):
        masks = [batch.attention_mask[row].bool() for batch in batches]
        ids = [batch.input_ids[row][mask] for batch, mask in zip(batches, masks)]
        if ids[0].shape == ids[1].shape and torch.equal(*ids):
            # Identical tokenization: supervise every position, template tokens included.
            matches.append(tuple(mask.nonzero().squeeze(-1).tolist() for mask in masks))
            continue
        shared = sorted(source.keys() & target.keys())
        if not shared:
            raise ValueError("DenseComm reconstruction has no shared text boundary within the input limit")
        matches.append(([source[end] for end in shared], [target[end] for end in shared]))
    return batches, matches


class HeadMLP(nn.Module):
    """Independent K/V and head MLPs, evaluated with batched matrix products."""

    def __init__(self, heads, source_dim, target_dim, expansion):
        super().__init__()
        hidden = expansion * source_dim
        self.w1 = nn.Parameter(torch.empty(2, heads, source_dim, hidden))
        self.b1 = nn.Parameter(torch.empty(2, heads, 1, hidden))
        self.w2 = nn.Parameter(torch.empty(2, heads, hidden, target_dim))
        self.b2 = nn.Parameter(torch.empty(2, heads, 1, target_dim))
        self.gate = nn.Parameter(torch.zeros(heads))
        for weight, bias, fan in ((self.w1, self.b1, source_dim), (self.w2, self.b2, hidden)):
            nn.init.uniform_(weight, -1 / math.sqrt(fan), 1 / math.sqrt(fan))
            nn.init.uniform_(bias, -1 / math.sqrt(fan), 1 / math.sqrt(fan))

    def forward(self, key, value):
        b, h, n, d = key.shape
        x = torch.stack((key, value)).permute(0, 2, 1, 3, 4).reshape(2, h, b * n, d)
        x = (F.gelu(x @ self.w1 + self.b1) @ self.w2 + self.b2)
        x = x * self.gate.sigmoid()[None, :, None, None]
        return x.reshape(2, h, b, n, -1).permute(0, 2, 1, 3, 4).unbind(0)


class Alignment(Bridge):
    placement = "receiver"

    def __init__(self, source, target, *, expansion=16):
        super().__init__()
        self.groups = [g % source.num_key_value_heads for g in range(target.num_key_value_heads)]
        self.layers = [min(round(i * source.num_hidden_layers / target.num_hidden_layers), source.num_hidden_layers - 1)
                       for i in range(target.num_hidden_layers)]
        self.paths = nn.ModuleList(
            HeadMLP(target.num_key_value_heads, source.head_dim, target.head_dim, expansion)
            for _ in self.layers
        )

    def content(self, message, sender):
        angles = rope(sender, message.tensors["mask"].to(sender.device))
        for layer, path in zip(self.layers, self.paths):
            key, value = (message.tensors[f"{kind}.{layer}"].to(path.w1) for kind in ("key", "value"))
            key = rotate(key, angles, inverse=True)
            key, value = key[:, self.groups], value[:, self.groups]
            # Recompute the 16x hidden activations during backward; retain dense output caches.
            if torch.is_grad_enabled():
                yield checkpoint(path, key, value, use_reentrant=False)
            else:
                yield path(key, value)

    def forward(self, message, *, sender, receiver):
        mask = message.tensors["mask"].to(receiver.device)
        angles = rope(receiver, mask)
        dtype = receiver.model.get_input_embeddings().weight.dtype
        output = {"mask": mask}
        for i, (key, value) in enumerate(self.content(message, sender)):
            output[f"key.{i}"] = rotate(key, angles).to(dtype)
            output[f"value.{i}"] = value.to(dtype)
        b, n = mask.shape
        flops = sum(2 * b * n * (p.w1.numel() + p.w2.numel()) for p in self.paths)
        return Message(output, info={"cost": {"flops": flops}})


class Recipe(TrainingMixin, Manager):
    """Heterogeneous dense-cache translation for shared-input and private-evidence
    communication.
    
    The bridge removes source-key RoPE, applies independent per-layer/per-KV-head MLPs
    to K/V, and restores receiver-key RoPE. Uniform depth mapping selects source layers
    for each receiver layer. Phase I compares native and translated cache content at
    common task-text character boundaries; phase II trains through the receiver’s answer
    generation.
    
    Bridge key: align. Cyclic group routing supports different KV-group counts,
    layer counts and head dimensions. Both models use their native templates.
    Reconstruction ignores template tokens and aligns only common body boundaries;
    tokenizer offsets must be usable. This is not universal cache interoperability."""
    supports_batch = True
    training_bridge = 'align'
    alignment_class = Alignment

    def training_loss(self, examples, settings):
        if settings.get('objective') == 'cache_reconstruction':
            return self.reconstruction_loss(prepare_batch(self, examples))
        return super().training_loss(examples, settings)

    def __init__(self, agents, *, expansion=16, context_mode="aware", **kwargs):
        if context_mode not in ("aware", "unaware", "mixed"):
            raise ValueError("context_mode must be aware, unaware or mixed")
        sender, receiver = next(a for n, a in agents.items() if n != 'receiver'), agents["receiver"]
        bridge = self.alignment_class(sender.model.config, receiver.model.config, expansion=expansion).to(receiver.device)
        super().__init__(agents, {"align": bridge}, **kwargs)
        self.context_mode = context_mode

    def prefill(self, task):
        tasks = task if isinstance(task, list) else [task]
        sender, receiver = self.agents["sender"], self.agents["receiver"]
        sender.batched = receiver.batched = True
        with torch.no_grad():
            sender.step(input_ids=sender.prompt(self.prompt(tasks, "sender")), skip_logits=True)
        self.communicate(
            "sender", "receiver", "align", kind="kv", operation="kv", release_sender=True
        )
        prompts = self.prompt(tasks, "receiver")
        aware = torch.rand(len(tasks)) < .5 if self.context_mode == "mixed" else [self.context_mode == "aware"] * len(tasks)
        prompts = [p if keep else "Answer using the communicated context." for p, keep in zip(prompts, aware)]
        ids = receiver.prompt(prompts)
        # This prefill must retain gradients from the frozen receiver to the adapter.
        receiver.step(input_ids=ids[:, :-1], skip_logits=True)
        return ids[:, -1:]

    def reconstruction_loss(self, tasks):
        sender, receiver = self.agents["sender"], self.agents["receiver"]
        texts = self.prompt(tasks, "sender")
        batches, matches = reconstruction_inputs((sender, receiver), texts)
        with torch.no_grad():
            for agent, batch in zip((sender, receiver), batches):
                agent.input_mask = batch.attention_mask.bool()
                agent.step(input_ids=batch.input_ids)
        angles = rope(receiver, receiver.cache_mask)
        losses = []
        for i, projected in enumerate(self.bridges["align"].content(sender.send("kv"), sender)):
            native = receiver.cache.layers[i]
            targets = (rotate(native.keys.float(), angles, inverse=True), native.values.float())
            for prediction, truth in zip(projected, targets):
                # Eq. 7: squared L2 per token, summed over groups, layers and K/V; averaged over tokens and rows.
                losses.append(torch.stack([
                    (prediction[row, :, source, :] - truth[row, :, target, :]).square().sum() / len(source)
                    for row, (source, target) in enumerate(matches)
                ]).mean())
        loss = torch.stack(losses).sum()
        b, n = sender.cache_mask.shape
        receiver.emit('bridge_compute', flops=sum(
            2 * b * n * (p.w1.numel() + p.w2.numel()) for p in self.bridges['align'].paths))
        return {"total": loss, "recon": loss}

    def forward(self, task):
        self.agents["receiver"].step(input_ids=self.prefill(task))
        answer = self.answer()
        return answer if isinstance(task, list) else answer[0]
