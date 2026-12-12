"""Model computation and conversation state; eval.runtime times runs and aggregates emitted events."""

from contextlib import contextmanager
import re

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from . import kv
from .types import Message


class Agent(nn.Module):
    """Frozen Hugging Face decoder with private, mutable conversation state.
    
    Args:
        model (PreTrainedModel): Dense Qwen2, Qwen3 or Llama causal LM. Parameters are frozen and the
            model is placed in evaluation mode; gradients through inputs remain possible.
        tokenizer (PreTrainedTokenizerBase): Matching tokenizer, configured for left padding in batched runs.
        name (str): Role identifier included in observer events.
        observer (Callable | None): Optional callable receiving small event dictionaries.
        chat_template_kwargs (dict | None): Native template arguments, for example
            ``enable_thinking=False`` or a fixed ``date_string``.
    
    Several agents can share read-only model weights, but never mutable cache,
    masks, captured hidden states or decoding state. A single Agent is not safe
    for concurrent conversations. Use Manager.run to enforce reset boundaries.
    Custom execution belongs in ``_forward`` so event accounting stays intact."""

    def __init__(self, model, tokenizer, name="agent", observer=None, *, chat_template_kwargs=None):
        """Freeze model weights and initialize conversation state and an optional observer."""
        super().__init__()
        self.model = model.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.name = name
        self.observer = observer
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.reset()

    @property
    def device(self):
        return self.model.get_input_embeddings().weight.device

    def emit(self, kind, **fields):
        """Metrics only: report an event without computing outputs or controlling decoding."""
        if self.observer is not None:
            self.observer(dict(kind=kind, agent=self.name, **fields))

    def reset(self):
        """State management: clear caches, masks, captured states and text; retain weights."""
        self.batched = False
        self.input_mask = None
        self.cache_mask = None
        self.decode_mask = None
        self.cache = None
        self.logits = None
        self.hidden = None
        self.text = ""
        self.sampling_generators = None
        self.generated_ids = self.generated_mask = None
        self.cache_row_callbacks = []

    def encode(self, text):
        """Input processing: tokenize onto the model device and retain batch padding masks."""
        if isinstance(text, list):
            self.batched = True
            encoded = self.tokenizer(
                text, add_special_tokens=False, padding=True, return_tensors="pt"
            )
            self.input_mask = encoded.attention_mask.to(self.device).bool()
            return encoded.input_ids.to(self.device)
        return self.tokenizer(
            text, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

    def render(self, text):
        """Render a task string or an existing conversation without flattening its roles."""
        history = [{"role": "user", "content": text}] if isinstance(text, str) else text
        return self.tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs)

    def prompt(self, text):
        """Apply the chat template and tokenize; Manager supplies task and role wording."""
        if isinstance(text, list) and (not text or not isinstance(text[0], dict)):
            return self.encode(
                [self.render(item) for item in text]
            )
        return self.encode(self.render(text))

    def prefill(self, text, messages=(), **forward_kwargs):
        """Render a native chat turn, insert messages, and call ``step``.
        
        Args:
            text (str | list[str]): User content; list order must match batch rows.
            messages (Sequence[Message]): Ordered Message objects substituted at ``{message_0}``, etc.
                Text is tokenized by the receiver.
            **forward_kwargs (Any): Additional model options, forwarded to ``step``.
        
        Returns:
            result (ModelOutput): The prefill result used to initialize next-token decoding.
        
        Append the native prompt directly after any relayed KV, without synthesizing
        an assistant end marker. Preserve the chat template's own role boundaries.
        This method executes model computation."""
        texts = text if isinstance(text, list) and (not text or not isinstance(text[0], dict)) else [text]
        rows = []
        for row, content in enumerate(texts):
            rendered = self.render(content)
            pieces = []
            for part in re.split(r"(\{message_\d+\})", rendered):
                slot = re.fullmatch(r"\{message_(\d+)\}", part)
                message = messages[int(slot[1])] if slot else None
                if message is not None:
                    part = message.text[row] if isinstance(message.text, list) else message.text
                pieces.append(torch.tensor(self.tokenizer.encode(part, add_special_tokens=False),
                                           device=self.device, dtype=torch.long))
            rows.append(torch.cat(pieces))
        lengths = torch.tensor([len(row) for row in rows], device=self.device)
        padded = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_side="left")
        if self.batched:
            self.input_mask = torch.arange(padded.shape[1], device=self.device)[None] >= padded.shape[1] - lengths[:, None]
        return self.step(input_ids=padded, **forward_kwargs)

    def forward(self, *, phase="aux", **inputs):
        """Run an instrumented model call without committing conversation state.
        
        Args:
            phase (str): Cost label, usually prefill, decode, latent or training.
            **inputs (Any): Native model keyword arguments, including explicit cache if needed.
        
        Returns:
            result (ModelOutput): The native Transformers result, unchanged.
        
        Unlike ``step``, this method does not assign ``self.cache`` or ``self.logits``.
        However, Transformers may mutate a cache supplied in inputs. Use a separate
        cache container for probes. Override ``_forward``, not this instrumentation
        wrapper, when implementing a specialized backend."""
        if self.observer is None:
            return self._forward(**inputs)
        x = inputs.get("input_ids")
        if x is None:
            x = inputs["inputs_embeds"]
        cache = inputs.get("past_key_values")
        c = self.model.config
        # Pre-forward cache lengths are for metrics; phase labels prefill/decode/latent work.
        lengths = [
            cache.get_seq_length(i) if cache is not None else 0
            for i in range(c.num_hidden_layers)
        ]
        out = self._forward(**inputs)
        # Computation is complete; eval.runtime aggregates this event without altering outputs.
        self.emit(
            "forward",
            phase=phase,
            batch=x.shape[0],
            query=x.shape[1],
            keys=[n + x.shape[1] for n in lengths[inputs.get('start_layer', 0):]],
            logits=out.logits.shape[1],
            hidden=c.hidden_size,
            heads=c.num_attention_heads,
            kv_heads=c.num_key_value_heads,
            head_dim=c.head_dim,
            intermediate=c.intermediate_size,
            vocab=c.vocab_size,
        )
        return out

    def _forward(self, **inputs):
        """Compute model outputs; subclasses can override this while retaining event reporting."""
        if inputs.pop('skip_logits', False):
            inputs.pop('logits_to_keep', None)
            out = self.model.model(**inputs)
            return CausalLMOutputWithPast(
                logits=out.last_hidden_state.new_empty((out.last_hidden_state.shape[0], 0, 0)),
                past_key_values=out.past_key_values)
        return self.model(**inputs)

    def step(self, *, phase="prefill", **inputs):
        """Continue the conversation and commit the new cache and next-token logits.
        
        Args:
            phase (str): Observer label for this forward pass.
            **inputs (Any): ``input_ids`` [B,S] or ``inputs_embeds`` [B,S,D], plus optional
                native model arguments. ``logits_to_keep`` defaults to 1.
        
        Returns:
            result (ModelOutput): Full result of the instrumented forward call.
        
        Consumes pending input masks. In batch mode, builds
        attention masks and position IDs from valid-token counts, then updates the
        cache mask. The resulting cache and final logits become agent state. This
        path must remain differentiable when a trainable bridge feeds the receiver."""
        if self.batched:
            x = inputs.get("input_ids", inputs.get("inputs_embeds"))
            current = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
            if self.input_mask is not None:
                current = self.input_mask[:, : x.shape[1]]
                self.input_mask = None
            elif self.decode_mask is not None:
                current = self.decode_mask[:, None].expand(-1, x.shape[1])
            mask = (
                current
                if self.cache_mask is None
                else torch.cat((self.cache_mask, current), dim=1)
            )
            inputs["attention_mask"] = mask
            inputs["position_ids"] = (mask.long().cumsum(-1) - 1).clamp_min(0)[
                :, -current.shape[1] :
            ]
            self.cache_mask = mask
        inputs.setdefault("logits_to_keep", 1)
        if phase == 'latent':
            inputs.setdefault('skip_logits', True)
        out = self.forward(
            phase=phase, past_key_values=self.cache, use_cache=True, **inputs
        )
        self.cache = out.past_key_values
        self.logits = out.logits[:, -1:] if out.logits.shape[1] else None
        return out

    @contextmanager
    def capture(self):
        """Temporarily record the final-norm state of the last position in ``self.hidden``.

        Hooks are removed in a finally block. Capturing does not itself run the model."""
        module = self.model.model.norm

        def remember(module, args, output):
            hidden = output[:, -1:].clone()
            if self.decode_mask is not None and self.hidden is not None:
                hidden = torch.where(self.decode_mask[:, None, None], hidden, self.hidden)
            self.hidden = hidden

        handle = module.register_forward_hook(remember)
        try:
            yield
        finally:
            handle.remove()

    def generate(self, *, max_new_tokens, temperature=0.0, top_p=1.0, compact=False, seeds=None):
        """Decode through sampling and forward steps, reporting token counts and stop reasons.

        compact discards completed cache rows; use it when no later step needs those rows.
        """
        if self.logits is None:
            raise ValueError("Prefill or continue after receiving KV before generating")
        if max_new_tokens < 1 or temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid decoding budget or sampling parameters")
        self.sampling_generators = (
            [torch.Generator(device=self.device).manual_seed(seed) for seed in seeds]
            if seeds is not None else None
        )
        if self.batched:
            return self.generate_batch(
                max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                compact=compact,
            )
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        tokens = []
        for i in range(max_new_tokens):
            token = self.sample(temperature, top_p)
            tokens.append(token)
            self.emit("token", first=i == 0)
            if token.item() in eos or i + 1 == max_new_tokens:
                break
            self.step(input_ids=token, phase="decode")
        self.text = self.tokenizer.decode(
            torch.cat(tokens, dim=1)[0], skip_special_tokens=True
        )
        self.generated_ids = torch.cat(tokens, dim=1)
        self.generated_mask = torch.ones_like(self.generated_ids, dtype=torch.bool)
        self.emit(
            "generation", tokens=[len(tokens)], max_new_tokens=max_new_tokens,
            finish_reasons=["eos" if token.item() in eos else "length"],
        )
        return self.text

    def sample(self, temperature, top_p):
        """Computation: select tokens greedily or sample with temperature and top-p."""
        logits = self.logits[:, -1].float()
        if temperature == 0:
            return logits.argmax(-1, keepdim=True)
        probs = (logits / temperature).softmax(-1)
        if self.sampling_generators is not None:
            indices = None
            if top_p < 1:
                probs, indices = probs.sort(descending=True)
                probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0)
            cdf = probs.cumsum(-1)
            draws = torch.stack([torch.rand((), device=self.device, generator=g)
                                 for g in self.sampling_generators])[:, None]
            token = torch.searchsorted(cdf / cdf[:, -1:], draws).clamp_max(probs.shape[-1] - 1)
            return token if indices is None else indices.gather(-1, token)
        if top_p == 1:
            return torch.multinomial(probs, 1)
        probs, indices = probs.sort(descending=True)
        probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0)
        return indices.gather(-1, torch.multinomial(probs, 1))

    def select_cache_rows(self, indices):
        """State management: select matching KV, mask and hidden rows for further decoding."""
        self.cache.batch_select_indices(indices)
        self.cache_mask = self.cache_mask[indices]
        if self.hidden is not None:
            self.hidden = self.hidden[indices]
        for callback in self.cache_row_callbacks:
            callback(indices)

    def generate_batch(self, *, max_new_tokens, temperature=0.0, top_p=1.0, compact=False):
        """Decode with per-row stopping, return text in input order and report generation stats."""
        # Hidden/KV bridges need full rows; text-only messages can discard finished rows.
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        eos = torch.tensor(eos, device=self.device, dtype=torch.long)
        active = torch.ones(self.logits.shape[0], device=self.device, dtype=torch.bool)
        active_count = len(active)
        rows = torch.arange(len(active), device=self.device)
        sample_live = compact and (temperature == 0 or self.sampling_generators is not None)
        sampling_logits = self.logits.clone() if compact and not sample_live else None
        tokens, valid = [], []
        for i in range(max_new_tokens):
            if compact and not sample_live:
                # Keep the original sampling shape so EOS does not shift other rows' RNG.
                self.logits = sampling_logits
            token = self.sample(temperature, top_p)
            if sample_live:
                token = token.new_zeros((len(active), 1)).index_copy_(0, rows, token)
            tokens.append(token)
            valid.append(active.clone())
            self.emit("token", count=active_count, first=i == 0)
            active = active & ~torch.isin(token[:, 0], eos)
            # Reuse the stop-check synchronization for the next token's metric count.
            active_count = int(active.sum())
            if not active_count or i + 1 == max_new_tokens:
                break
            if compact:
                keep = torch.nonzero(active[rows], as_tuple=True)[0]
                if len(keep) != len(rows):
                    self.select_cache_rows(keep)
                    rows = rows[keep]
                    if sample_live and self.sampling_generators is not None:
                        self.sampling_generators = [self.sampling_generators[i] for i in keep.tolist()]
                self.decode_mask = None
                self.step(input_ids=token[rows], phase="decode")
                if not sample_live:
                    sampling_logits[rows] = self.logits
            else:
                self.decode_mask = active
                self.step(input_ids=token, phase="decode")
        self.decode_mask = None
        ids, mask = torch.cat(tokens, dim=1), torch.stack(valid, dim=1)
        self.generated_ids, self.generated_mask = ids, mask
        self.text = [
            self.tokenizer.decode(row[keep], skip_special_tokens=True)
            for row, keep in zip(ids, mask)
        ]
        self.emit(
            "generation", tokens=mask.sum(-1).tolist(), max_new_tokens=max_new_tokens,
            finish_reasons=["length" if keep else "eos" for keep in active.tolist()],
        )
        return self.text

    def send(self, kind, **selection):
        """Export existing state without generating tokens or applying a bridge.
        
        Args:
            kind (str): ``kv`` or ``text``; recipes may extend this set.
            **selection (Any): KV uses ``layers``, ``start``, ``end`` (exclusive).
        
        Returns:
            result (Message): Payload views plus padding masks when batching.
        
        KV tensors have shape [B,Hkv,S,Dh]. The final sampled token may not yet have been
        forwarded into the cache; explicitly step it if your method requires its KV.
        No implicit clone or detach is performed."""
        if kind == "kv":
            message = kv.export(self.cache, **selection)
            if self.batched:
                message.tensors["mask"] = self.cache_mask[
                    :, selection.get("start", 0) : selection.get("end")
                ]
            return message
        if kind == "text":
            return Message(text=self.text)
        raise ValueError(f"Unknown message kind: {kind}")

    def receive(self, message, *, operation):
        """Install an incoming representation without performing a model call.
        
        Args:
            message (Message): Moved to this agent's device while preserving dtype.
            operation (str): ``kv`` replaces cache; ``text`` stores text for explicit
                inclusion by the manager.
        
        KV installation invalidates old logits. Execute a continuation
        step before generating; decoding stale logits raises ValueError. Batched KV
        messages must include ``mask``. Standard KV installation requires contiguous
        receiver layer indices; sparse per-layer attention belongs in a specialized
        Agent such as KVComm's SparseAgent."""
        message = message.to(self.device)
        if operation == "kv":
            self.cache = kv.install(message)
            if self.batched:
                self.cache_mask = message.tensors["mask"]
            self.logits = None
        elif operation == "text":
            self.text = message.text
        else:
            raise ValueError(f"Unknown receive operation: {operation}")
