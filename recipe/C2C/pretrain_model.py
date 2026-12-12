"""Independent implementation of the C2C general-training model.

The supported protocol is one sharer, frozen causal LMs, configurable upstream
layer mapping, optional section-aligned heterogeneous token IDs, and prompt-only
cache fusion (include_response=False).
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import CausalLMOutputWithPast


from .projector_ops import Residual, flatten, gate, fuse
from .alignment import layer_mapping


class MLP(nn.Module):
    def __init__(self, hidden, intermediate, depth, dropout, dtype):
        super().__init__()
        self.blocks = nn.ModuleList([Residual(hidden, intermediate, dropout, dtype) for _ in range(depth)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class Projector(nn.Module):
    def __init__(self, source_dim, target_dim, source_num_heads, target_num_heads,
                 hidden_dim=1024, intermediate_dim=1024, num_layers=3, dropout=0.1,
                 initial_temperature=1.0, final_temperature=0.001, anneal_steps=1929,
                 dtype=torch.bfloat16):
        super().__init__()
        if num_layers < 3:
            raise ValueError('num_layers must be >= 3')
        incoming = source_dim * source_num_heads + target_dim * target_num_heads
        outgoing = target_dim * target_num_heads
        self.key_in = nn.Linear(incoming, hidden_dim, dtype=dtype)
        self.value_in = nn.Linear(incoming, hidden_dim, dtype=dtype)
        self.key_mlp1 = MLP(hidden_dim, intermediate_dim, 1, dropout, dtype)
        self.value_mlp1 = MLP(hidden_dim, intermediate_dim, 1, dropout, dtype)
        self.key_scalar_mlp2 = MLP(hidden_dim, hidden_dim, 1, dropout, dtype)
        self.value_scalar_mlp2 = MLP(hidden_dim, hidden_dim, 1, dropout, dtype)
        self.key_scalar_head = nn.Linear(hidden_dim, target_num_heads, dtype=dtype)
        self.value_scalar_head = nn.Linear(hidden_dim, target_num_heads, dtype=dtype)
        self.key_proj_mlp2 = MLP(hidden_dim, intermediate_dim, num_layers-2, dropout, dtype)
        self.value_proj_mlp2 = MLP(hidden_dim, intermediate_dim, num_layers-2, dropout, dtype)
        self.key_proj_out = nn.Linear(hidden_dim, outgoing, dtype=dtype)
        self.value_proj_out = nn.Linear(hidden_dim, outgoing, dtype=dtype)
        self.key_gate_logit = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.value_gate_logit = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.register_buffer('gate_temperature', torch.tensor(initial_temperature, dtype=dtype))
        self.initial_temperature, self.final_temperature = initial_temperature, final_temperature
        self.anneal_steps = anneal_steps

    def update_temperature(self, step):
        ratio = min(step / self.anneal_steps, 1.0)
        self.gate_temperature.fill_(self.initial_temperature +
                                   (self.final_temperature-self.initial_temperature)*ratio)

    def forward(self, source_kv, target_kv):
        sk, sv = source_kv
        tk, tv = target_kv
        b, heads, n, d = tk.shape
        flat = flatten
        kh = self.key_mlp1(self.key_in(torch.cat((flat(sk), flat(tk)), -1)))
        vh = self.value_mlp1(self.value_in(torch.cat((flat(sv), flat(tv)), -1)))
        kp = self.key_proj_out(self.key_proj_mlp2(kh)).view(b, n, heads, d).transpose(1, 2)
        vp = self.value_proj_out(self.value_proj_mlp2(vh)).view(b, n, heads, d).transpose(1, 2)
        ks = self.key_scalar_head(self.key_scalar_mlp2(kh)).permute(0, 2, 1).unsqueeze(-1)
        vs = self.value_scalar_head(self.value_scalar_mlp2(vh)).permute(0, 2, 1).unsqueeze(-1)
        kg, vg = self.key_gate_logit.view(1, 1, 1, 1), self.value_gate_logit.view(1, 1, 1, 1)
        if self.training:
            u1 = torch.rand(b, heads, n, 1, device=kg.device, dtype=kg.dtype)
            u2 = torch.rand(b, heads, n, 1, device=vg.device, dtype=vg.dtype)
            kg, vg = gate(kg, self.gate_temperature, u1), gate(vg, self.gate_temperature, u2)
        else:
            kg, vg = gate(kg, self.gate_temperature), gate(vg, self.gate_temperature)
        return fuse(tk, kp, ks, kg), fuse(tv, vp, vs, vg)



class Model(nn.Module):
    def __init__(self, receiver, sender, projector_config, checkpoint_projectors=False,
                 mapping="last_aligned"):
        super().__init__()
        self.model_list = nn.ModuleList([receiver.requires_grad_(False), sender.requires_grad_(False)])
        rc, sc = receiver.config, sender.config
        self.mapping = layer_mapping(rc.num_hidden_layers, sc.num_hidden_layers, mapping)
        self.projector_list = nn.ModuleList([
            Projector(source_dim=sc.head_dim, target_dim=rc.head_dim,
                      source_num_heads=sc.num_key_value_heads, target_num_heads=rc.num_key_value_heads,
                      dtype=receiver.dtype, **projector_config) for _ in self.mapping])
        self.checkpoint_projectors = checkpoint_projectors

    @staticmethod
    def prefill_cache(model, inputs):
        # Only KV is consumed here. Bypass the vocabulary head without changing
        # the backbone, masks, positions, cache or RNG used by the original call.
        return model.model(**inputs).past_key_values

    def forward(self, receiver_input_ids, sender_input_ids, receiver_attention_mask,
                sender_attention_mask, receiver_position_ids, sender_position_ids,
                labels, section_lengths, section_communicates):
        receiver, sender = self.model_list
        if len(section_lengths) != len(section_communicates):
            raise ValueError('C2C section lengths and communication flags differ')
        starts = [0]
        for length in section_lengths:
            starts.append(starts[-1] + length)
        base = source = None
        logits = []
        last_communication = max((i for i, flag in enumerate(section_communicates) if flag), default=-1)
        sender_training = sender.training
        sender.eval()
        try:
            for index, communicate in enumerate(section_communicates):
                start, end = starts[index], starts[index + 1]
                receiver_out = receiver(
                    input_ids=receiver_input_ids[:, start:end],
                    attention_mask=receiver_attention_mask[:, :end],
                    position_ids=receiver_position_ids[:, start:end],
                    past_key_values=base, use_cache=True)
                base = receiver_out.past_key_values
                logits.append(receiver_out.logits)
                if index <= last_communication:
                    with torch.no_grad():
                        source = self.prefill_cache(sender, dict(
                            input_ids=sender_input_ids[:, start:end],
                            attention_mask=sender_attention_mask[:, :end],
                            position_ids=sender_position_ids[:, start:end],
                            past_key_values=source, use_cache=True))
                if not communicate:
                    continue
                for layer, (source_layer, projector) in enumerate(zip(self.mapping, self.projector_list)):
                    source_full = (source.layers[source_layer].keys, source.layers[source_layer].values)
                    target_full = (base.layers[layer].keys, base.layers[layer].values)
                    source_kv = tuple(value[..., start:end, :] for value in source_full)
                    target_kv = tuple(value[..., start:end, :] for value in target_full)
                    if self.checkpoint_projectors and torch.is_grad_enabled():
                        key, value = checkpoint(projector, source_kv, target_kv,
                                                use_reentrant=False, preserve_rng_state=True)
                    else:
                        key, value = projector(source_kv, target_kv)
                    base.layers[layer].keys = torch.cat(
                        (target_full[0][..., :start, :], key.to(target_kv[0].dtype)), dim=-2)
                    base.layers[layer].values = torch.cat(
                        (target_full[1][..., :start, :], value.to(target_kv[1].dtype)), dim=-2)
        finally:
            sender.train(sender_training)
        logits = torch.cat(logits, dim=1)
        shifted_logits, shifted_labels = logits[:, :-1].float(), labels[:, 1:]
        loss = F.cross_entropy(shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                               shifted_labels.reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=base)
