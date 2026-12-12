"""Selected KV layers plus attention sinks, with native per-layer position handling."""

from contextlib import ExitStack

import numpy as np
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from latentcommbench.core import Agent, Bridge, Manager, Message
from latentcommbench.core.kv import concatenate


class SparseAgent(Agent):
    def select_cache_rows(self, indices):
        super().select_cache_rows(indices)
        if self.layer_masks is not None:
            masks = {id(mask): mask for mask in self.layer_masks}
            selected = {key: mask[indices] for key, mask in masks.items()}
            self.layer_masks = [selected[id(mask)] for mask in self.layer_masks]

    def reset(self):
        super().reset()
        self.layer_masks = None

    def receive(self, message, *, operation):
        super().receive(message, operation=operation)
        if operation == "kv" and self.batched:
            self.layer_masks = [
                message.tensors[f"mask.{i}"].to(self.device)
                for i in range(len(self.model.model.layers))
            ]

    def __init__(self, *args, shift_back=False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.model.config.model_type not in ("qwen3", "qwen2", "llama"):
            raise ValueError(
                "KVComm currently supports Qwen3, Qwen2 and Llama decoder layers"
            )
        self.shift_back = shift_back

    def _forward(self, **inputs):
        cache = inputs.get('past_key_values')
        # Attention collection is only used by calibration. Keep native recording there.
        if inputs.get('output_attentions') or inputs.get('output_hidden_states'):
            return self._hook_forward(**inputs)
        if cache is None:
            return super()._forward(**inputs)
        backbone = self.model.model
        lengths = [cache.get_seq_length(i) for i in range(len(backbone.layers))]
        if len(set(lengths)) == 1 and not self.batched:
            return super()._forward(**inputs)
        hidden = inputs.get('inputs_embeds')
        if hidden is None:
            hidden = backbone.embed_tokens(inputs['input_ids'])
        batch, q = hidden.shape[:2]
        positions = inputs.get('position_ids')
        if positions is None:
            positions = (torch.arange(q, device=hidden.device) + lengths[0])[None]
        angles = backbone.rotary_emb(hidden, positions)
        global_mask = inputs.get('attention_mask')
        global_query = ((global_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -q:]
                        if self.batched else None)
        valid_masks, prepared = {}, {}
        for i, layer in enumerate(backbone.layers):
            valid = None
            if self.batched:
                valid = global_mask
                if self.layer_masks is not None:
                    previous = self.layer_masks[i]
                    if id(previous) not in valid_masks:
                        valid_masks[id(previous)] = torch.cat((previous, global_mask[:, -q:]), -1)
                    valid = valid_masks[id(previous)]
                    self.layer_masks[i] = valid
            group = lengths[i], id(valid)
            if group not in prepared:
                local_positions = (torch.arange(q, device=hidden.device) +
                                   (lengths[i] if self.shift_back else lengths[0]))[None]
                if valid is not None:
                    key_positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
                    local_positions = key_positions[:, -q:]
                    query_positions = local_positions if self.shift_back else global_query
                    allowed = (key_positions[:, None, :] <= query_positions[:, :, None]) & valid[:, None, :]
                else:
                    keys = torch.arange(lengths[i] + q, device=hidden.device)
                    allowed = keys[None, None, :] <= local_positions[:, :, None]
                mask = torch.zeros(allowed.shape, dtype=hidden.dtype, device=hidden.device)
                mask.masked_fill_(~allowed, torch.finfo(hidden.dtype).min)
                layer_positions = local_positions if self.shift_back else positions
                layer_angles = backbone.rotary_emb(hidden, layer_positions) if self.shift_back else angles
                prepared[group] = mask[:, None], layer_positions, layer_angles
            mask, layer_positions, layer_angles = prepared[group]
            hidden = layer(hidden, attention_mask=mask, position_ids=layer_positions,
                           position_embeddings=layer_angles, past_key_values=cache, use_cache=True)
        hidden = backbone.norm(hidden)
        keep = inputs.get('logits_to_keep', 1)
        logits = (hidden.new_empty((batch, 0, 0)) if inputs.get('skip_logits') else
                  self.model.lm_head(hidden if keep == 0 else hidden[:, -keep:]))
        return CausalLMOutputWithPast(logits=logits, past_key_values=cache)

    def _hook_forward(self, **inputs):
        cache = inputs.get("past_key_values")
        if cache is None:
            return super()._forward(**inputs)
        lengths = [cache.get_seq_length(i) for i in range(len(self.model.model.layers))]
        if len(set(lengths)) == 1 and not self.batched:
            return super()._forward(**inputs)
        q = inputs.get("input_ids", inputs.get("inputs_embeds")).shape[1]
        valid_masks, prepared = {}, {}
        with ExitStack() as stack:
            for i, layer in enumerate(self.model.model.layers):
                valid = None
                if self.batched:
                    valid = inputs["attention_mask"]
                    if self.layer_masks is not None:
                        previous = self.layer_masks[i]
                        if id(previous) not in valid_masks:
                            valid_masks[id(previous)] = torch.cat((previous, valid[:, -q:]), dim=1)
                        valid = valid_masks[id(previous)]
                        self.layer_masks[i] = valid

                def adjust(module, args, kwargs, past=lengths[i], valid=valid):
                    # Default upstream path slices the global causal mask to each
                    # layer's physical KV length. Preserve that behavior, using
                    # unpadded indices so batch companions cannot change the mask.
                    group = (past, id(valid))
                    if group in prepared:
                        kwargs.update(prepared[group])
                        return args, kwargs
                    hidden = args[0]
                    q = hidden.shape[1]
                    positions = torch.arange(q, device=hidden.device) + (
                        past if self.shift_back else lengths[0])
                    keys = torch.arange(past + q, device=hidden.device)
                    mask = torch.zeros(
                        q, past + q, dtype=hidden.dtype, device=hidden.device
                    )
                    mask.masked_fill_(
                        keys[None, :] > positions[:, None],
                        torch.finfo(hidden.dtype).min,
                    )
                    shared = {"attention_mask": mask[None, None]}
                    position_ids = positions[None]
                    if valid is not None:
                        position_ids = (valid.long().cumsum(-1) - 1).clamp_min(0)[
                            :, -q:
                        ]
                        query_positions = (position_ids if self.shift_back else
                            (inputs['attention_mask'].long().cumsum(-1) - 1).clamp_min(0)[:, -q:])
                        key_positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
                        allowed = (key_positions[:, None, :] <= query_positions[:, :, None]) & valid[:, None, :]
                        shared['attention_mask'] = torch.zeros(
                            (hidden.shape[0], 1, q, past + q), dtype=hidden.dtype,
                            device=hidden.device).masked_fill(
                                ~allowed[:, None], torch.finfo(hidden.dtype).min)
                    if self.shift_back:
                        shared["position_ids"] = position_ids
                        shared["position_embeddings"] = self.model.model.rotary_emb(
                            hidden, position_ids
                        )
                    prepared[group] = shared
                    kwargs.update(shared)
                    return args, kwargs

                handle = layer.register_forward_pre_hook(adjust, with_kwargs=True)
                stack.callback(handle.remove)
            return super()._forward(**inputs)


class Selection(Bridge):
    def __init__(self, source_layers, target_layers, selected):
        super().__init__()
        self.mapping = [
            round((i + 0.5) * target_layers / source_layers - 0.5)
            for i in range(source_layers)
        ]
        if sorted(set(self.mapping)) != list(range(target_layers)):
            raise ValueError("KVComm layer mapping must cover every receiver layer")
        self.selected = set(selected) | {0}

    def forward(self, message, *, sender, receiver):
        result = {}
        mask = message.tensors.get("mask")
        sink_mask = mask.any(-1, keepdim=True) if mask is not None else None
        for i, target in enumerate(self.mapping):
            for kind in ("key", "value"):
                tensor = message.tensors[f"{kind}.{i}"]
                if i not in self.selected:
                    if not message.info.get('keep_sink', True):
                        tensor = tensor[..., :0, :]
                    elif mask is None:
                        tensor = tensor[..., :1, :]
                    else:
                        first = mask.long().argmax(-1)[:, None, None, None]
                        tensor = tensor.gather(
                            2, first.expand(-1, tensor.shape[1], 1, tensor.shape[-1])
                        )
                key = f"{kind}.{target}"
                result[key] = (
                    torch.cat((result[key], tensor), dim=-2)
                    if key in result
                    else tensor
                )
            if mask is not None:
                selected_mask = (
                    mask if i in self.selected else sink_mask if message.info.get('keep_sink', True) else sink_mask[:, :0]
                )
                key = f"mask.{target}"
                result[key] = (
                    torch.cat((result[key], selected_mask), dim=-1)
                    if key in result else selected_mask
                )
        if "mask.0" in result:
            result["mask"] = result["mask.0"]
        return Message(result)


def rank_layers(importance, *, alpha=0.8, mu=0.5, sigma=10.0):
    def normalize(values):
        values = np.asarray(values, dtype=np.float32)
        span = values.max() - values.min()
        return (
            np.zeros_like(values)
            if span < 1e-9
            else (values - values.min()) / (span + 1e-9)
        )

    x = np.arange(len(importance), dtype=np.float32)
    gaussian = np.exp(-0.5 * ((x - mu * (len(x) - 1)) / sigma) ** 2)
    scores = alpha * normalize(importance) + (1 - alpha) * normalize(gaussian)
    return np.argsort(scores)[::-1].tolist(), scores.tolist()


class Recipe(Manager):
    """Sparse-layer KV transfer, especially private evidence, with an architecture-specific
    receiver.
    
    Senders independently prefill their evidence. Selected layers concatenate their KV;
    other layers keep only sender 1's first valid token. Layer 0 is always retained.
    SparseAgent reproduces the upstream global-mask left slice for short-cache
    layers, with padding-aware indices in batches. Calibration ranks layers using measured attention importance
    combined with a Gaussian depth prior.
    
    Bridge key: select. Use recipe.KVComm.recipe:SparseAgent, particularly for the
    receiver. The recipe checks head layout and layer mapping coverage. Calibration
    currently requires one-to-one layer counts. Shape checks do not establish quality or
    RoPE compatibility for arbitrary cross-model combinations."""
    supports_batch = True
    private_sender_instruction = 'qa'

    def __init__(self, agents, *, selected, **kwargs):
        sources = [agent.model.config for name, agent in agents.items() if name != 'receiver']
        source, target = sources[0], agents['receiver'].model.config
        if any((c.num_hidden_layers, c.num_key_value_heads, c.head_dim) !=
               (source.num_hidden_layers, source.num_key_value_heads, source.head_dim) for c in sources):
            raise ValueError('KVComm senders must have matching cache layouts')
        if (source.num_key_value_heads, source.head_dim) != (
            target.num_key_value_heads,
            target.head_dim,
        ):
            raise ValueError("KVComm requires matching KV head shapes")
        super().__init__(
            agents,
            {
                "select": Selection(
                    source.num_hidden_layers, target.num_hidden_layers, selected
                )
            },
            **kwargs,
        )

    def prepare_evidence(self, task):
        for agent in self.agents.values():
            agent.batched = isinstance(task, list)
        messages = []
        for index, (name, sender) in enumerate((n, a) for n, a in self.agents.items() if n != 'receiver'):
            self.prepare(name, task, skip_logits=True)
            message = sender.send('kv')
            message.info['keep_sink'] = index == 0
            messages.append(self.deliver(message, name, 'receiver', 'select'))
            sender.reset()
        self.agents['receiver'].receive(concatenate(messages), operation='kv')

    def forward(self, task):
        tasks = task if isinstance(task, list) else [task]
        self.prepare_evidence(tasks)
        self.prepare('receiver', tasks)
        answer = self.answer()
        return answer if isinstance(task, list) else answer[0]
