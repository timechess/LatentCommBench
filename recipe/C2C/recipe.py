"""Terminal-layer KV fusion with residual MLPs, head modulation and stochastic gates."""

import torch
from torch import nn

from latentcommbench.core import Bridge, Manager, Message
from .alignment import TokenAligner, layer_mapping


from .projector_ops import Residual, flatten, projection, modulation, gate, fuse


class Path(nn.Module):
    def __init__(
        self, source_dim, target_dim, heads, hidden, intermediate, depth, dropout
    ):
        super().__init__()
        self.input = nn.Linear(source_dim + target_dim, hidden)
        self.common = Residual(hidden, intermediate, dropout)
        self.projection = nn.Sequential(
            *[Residual(hidden, intermediate, dropout) for _ in range(depth - 2)],
            nn.Linear(hidden, target_dim),
        )
        self.scalar = nn.Sequential(
            Residual(hidden, hidden, dropout), nn.Linear(hidden, heads)
        )
        self.gate_logit = nn.Parameter(torch.tensor(0.0))
        self._gate_closed = False

    def train(self, mode=True):
        result = super().train(mode)
        self._gate_closed = not mode and bool(self.gate_logit.detach() <= 0)
        return result

    def forward(self, source, target, temperature):
        if not self.training and self._gate_closed:
            return target
        b, h, n, d = target.shape
        source = flatten(source)
        target_flat = flatten(target)
        hidden = self.common(self.input(torch.cat((source, target_flat), dim=-1)))
        projected = projection(hidden, self.projection, b, h, n, d)
        scalar = modulation(hidden, self.scalar)
        if self.training:
            u = torch.rand(
                b, h, n, 1, device=target.device, dtype=self.gate_logit.dtype
            )
            gate_value = gate(self.gate_logit, temperature, u)
        else:
            gate_value = gate(self.gate_logit, temperature)
        return fuse(target, projected, scalar, gate_value)


class Fusion(Bridge):
    placement = "receiver"

    def __init__(
        self, source, target, *, hidden=1024, intermediate=1024, depth=3, dropout=0.1,
        mapping="last_aligned"
    ):
        super().__init__()
        if depth < 3:
            raise ValueError("C2C depth must be at least 3")
        self.mapping = layer_mapping(target.num_hidden_layers, source.num_hidden_layers, mapping)
        self.paths = nn.ModuleList(
            nn.ModuleDict(
                {
                    kind: Path(
                        source.num_key_value_heads * source.head_dim,
                        target.num_key_value_heads * target.head_dim,
                        target.num_key_value_heads,
                        hidden,
                        intermediate,
                        depth,
                        dropout,
                    )
                    for kind in ("key", "value")
                }
            )
            for _ in self.mapping
        )
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(self, message, *, sender, receiver):
        target = receiver.send("kv")
        output = {}
        message_length = message.tensors["mask"].shape[1]
        for i, paths in enumerate(self.paths):
            for kind, path in paths.items():
                source = message.tensors[f"{kind}.{self.mapping[i]}"].to(
                    path.input.weight
                )
                base = target.tensors[f"{kind}.{i}"]
                current = base[..., -message_length:, :]
                fused = path(source, current.to(path.input.weight), self.temperature).to(base.dtype)
                output[f"{kind}.{i}"] = torch.cat(
                    (base[..., :-message_length, :], fused), dim=-2)
        n = next(iter(output.values())).shape[-2]
        b = next(iter(output.values())).shape[0]
        flops = sum(
            2 * b * n * m.in_features * m.out_features
            for paths in self.paths for path in paths.values()
            if path.training or not path._gate_closed
            for m in path.modules()
            if isinstance(m, nn.Linear)
        )
        if "mask" in target.tensors:
            output["mask"] = target.tensors["mask"]
        return Message(output, info={"cost": {"flops": flops}})


def aligned_prompts(sender, receiver, texts, *, enabled, strategy):
    """Apply upstream C2C section alignment to single or batched conversations."""
    same = sender.tokenizer.get_vocab() == receiver.tokenizer.get_vocab()
    if not enabled:
        if not same:
            raise ValueError("Different C2C tokenizers require alignment_enabled=true")
        ids = receiver.prompt(texts)
        receiver_mask = (receiver.input_mask if receiver.input_mask is not None
                         else torch.ones_like(ids, dtype=torch.bool))
        sender_mask = receiver_mask.to(sender.device)
        sender.batched = receiver.batched = True
        return (ids.to(sender.device), ids, sender_mask, receiver_mask,
                [max(0, ids.shape[1] - 1), 1], [True, False])

    if isinstance(texts, str):
        histories = [[{"role": "user", "content": texts}]]
    elif texts and isinstance(texts[0], dict):
        histories = [texts]
    elif texts and isinstance(texts[0], list):
        histories = texts
    else:
        histories = [[{"role": "user", "content": text}] for text in texts]
    aligner = TokenAligner(
        receiver.tokenizer, sender.tokenizer, strategy=strategy,
        receiver_template_kwargs=receiver.chat_template_kwargs,
        sender_template_kwargs=sender.chat_template_kwargs)
    rows = [aligner.align_chat(history, add_generation_prompt=True) for history in histories]
    section_count = max(len(row['sections']) for row in rows)
    ids = {role: [] for role in ('sender', 'receiver')}
    masks = {role: [] for role in ('sender', 'receiver')}
    lengths, communicates = [], []
    for index in range(section_count):
        flags = [row['sections'][index]['type'] == 'message'
                 for row in rows if index < len(row['sections'])]
        if any(flag != flags[0] for flag in flags):
            raise ValueError('C2C batch has incompatible chat-template sections')
        widths = []
        slices = []
        for row in rows:
            start, end = row['sections'][index]['range'] if index < len(row['sections']) else (0, 0)
            slices.append((row, start, end))
            widths.append(end - start)
        width = max(widths)
        lengths.append(width)
        communicates.append(flags[0])
        for role, agent in (("sender", sender), ("receiver", receiver)):
            ids[role].append(torch.tensor([
                row[f'{role}_ids'][start:end] + [agent.tokenizer.pad_token_id] * (width - end + start)
                for row, start, end in slices], device=agent.device))
            masks[role].append(torch.tensor([
                row[f'{role}_mask'][start:end] + [0] * (width - end + start)
                for row, start, end in slices], dtype=torch.bool, device=agent.device))
            agent.batched = True
    return (torch.cat(ids['sender'], 1), torch.cat(ids['receiver'], 1),
            torch.cat(masks['sender'], 1), torch.cat(masks['receiver'], 1),
            lengths, communicates)


class Recipe(Manager):
    """Shared-input prefill fusion with upstream C2C heterogeneous token alignment.
    Private evidence is unsupported.
    
    Both agents prefill aligned versions of the same input, reserving a final prompt
    token. Terminal-layer mapping connects source and target KV. Residual MLP paths,
    per-head modulation and stochastic gates fuse sender KV with local receiver KV. The
    receiver consumes its reserved suffix after replacement, then decodes.
    
    Bridge key: fuse. Both sides need aligned shared task text. Native chat-template
    segments remain separate and use masked padding; message tokens use the configured
    upstream first/longest one-to-one mapping strategy."""
    supports_private_evidence = False
    supports_batch = True

    def __init__(
        self, agents, *, hidden=1024, intermediate=1024, depth=3, dropout=0.1,
        alignment_enabled=False, alignment_strategy="first", mapping="last_aligned", **kwargs
    ):
        sender, receiver = agents["sender"], agents["receiver"]
        # Separately loaded but identical tokenizers must take the shared-ID path used in training.
        if (sender.tokenizer is not receiver.tokenizer
                and sender.tokenizer.get_vocab() == receiver.tokenizer.get_vocab()):
            sender.tokenizer = receiver.tokenizer
        bridge = Fusion(
            sender.model.config,
            receiver.model.config,
            hidden=hidden,
            intermediate=intermediate,
            depth=depth,
            dropout=dropout,
            mapping=mapping,
        ).to(receiver.device)
        self.alignment_enabled = alignment_enabled
        self.alignment_strategy = alignment_strategy
        super().__init__(agents, {"fuse": bridge}, **kwargs)

    def prefill(self, task):
        tasks = task if isinstance(task, list) else [task]
        if any(t.inputs.get("contexts") for t in tasks):
            raise ValueError("C2C is not applicable to the private-evidence protocol")
        sender, receiver = self.agents["sender"], self.agents["receiver"]
        sender_ids, ids, sender_mask, receiver_mask, lengths, communicates = aligned_prompts(
            sender, receiver, self.prompt(task, "receiver"),
            enabled=self.alignment_enabled, strategy=self.alignment_strategy)
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + length)
        last_communication = max((i for i, flag in enumerate(communicates) if flag), default=-1)
        with torch.no_grad():
            for index, communicate in enumerate(communicates):
                start, end = starts[index], starts[index + 1]
                receiver_end = end - 1 if index == len(communicates) - 1 else end
                if receiver_end > start:
                    receiver.input_mask = receiver_mask[:, start:receiver_end]
                    receiver.step(input_ids=ids[:, start:receiver_end], skip_logits=True)
                if index <= last_communication:
                    sender.input_mask = sender_mask[:, start:end]
                    sender.step(input_ids=sender_ids[:, start:end], skip_logits=True)
                if communicate:
                    self.communicate(
                        "sender", "receiver", "fuse", kind="kv", operation="kv",
                        start=start, end=end,
                        layers=sorted(set(self.bridges["fuse"].mapping)))
        sender.reset()
        return ids[:, -1:]

    def forward(self, task):
        suffix = self.prefill(task)
        self.agents["receiver"].step(input_ids=suffix)
        answer = self.answer()
        return answer[0] if isinstance(answer, list) and not isinstance(task, list) else answer
