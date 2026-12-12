"""C2C token alignment for heterogeneous receiver and sender tokenizers.

This is an independent, compact implementation of the section-wise alignment
protocol exposed by upstream C2C's ``TokenAligner``.  Receiver tokens are the
base sequence.  Message tokens are mapped one-for-one into the sender
tokenizer, while native chat-template sections are padded to equal length and
the inserted padding is masked independently on each side.
"""

from __future__ import annotations

from typing import Any


class TokenAligner:
    def __init__(self, receiver_tokenizer, sender_tokenizer, *, strategy="first",
                 receiver_template_kwargs=None, sender_template_kwargs=None):
        if strategy not in ("first", "longest"):
            raise ValueError("C2C alignment strategy must be 'first' or 'longest'")
        self.receiver = receiver_tokenizer
        self.sender = sender_tokenizer
        self.strategy = strategy
        self.template_kwargs = (
            receiver_template_kwargs or {}, sender_template_kwargs or {})
        for tokenizer in (self.receiver, self.sender):
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
        self._cache: dict[tuple[int, ...], list[int]] = {}

    def align_tokens(self, receiver_ids):
        key = tuple(map(int, receiver_ids))
        if key in self._cache:
            return self._cache[key].copy()
        special = {
            getattr(self.receiver, f"{name}_token_id", None):
            getattr(self.sender, f"{name}_token_id", None)
            for name in ("pad", "eos", "bos", "unk")
        }
        aligned = []
        for token in key:
            text = self.receiver.decode(
                [token], skip_special_tokens=False,
                clean_up_tokenization_spaces=False)
            if token in self.receiver.all_special_ids:
                mapped = special.get(token)
                if mapped is None:
                    mapped = self.sender.convert_tokens_to_ids(text)
                if mapped is None or mapped == self.sender.unk_token_id:
                    mapped = self.sender.unk_token_id or 0
            else:
                candidates = self.sender.encode(text, add_special_tokens=False)
                if not candidates:
                    mapped = self.sender.unk_token_id or 0
                elif self.strategy == "first":
                    mapped = candidates[0]
                else:
                    mapped = max(candidates, key=lambda value: len(self.sender.decode(
                        [value], skip_special_tokens=False,
                        clean_up_tokenization_spaces=False)))
            aligned.append(int(mapped))
        self._cache[key] = aligned
        return aligned.copy()

    @staticmethod
    def _spans(text: str, messages: list[dict[str, Any]]):
        spans, cursor = [], 0
        for message in messages:
            content = message.get("content")
            if not isinstance(content, str) or not content:
                continue
            start = text.find(content, cursor)
            if start < 0:
                raise ValueError("C2C chat template does not contain message content in order")
            spans.append((start, start + len(content)))
            cursor = start + len(content)
        return spans

    @staticmethod
    def _ranges(offsets, spans):
        ranges = []
        for start, end in spans:
            first = 0
            while first < len(offsets) and offsets[first][1] <= start:
                first += 1
            last = first
            while last < len(offsets) and offsets[last][0] < end:
                last += 1
            ranges.append((first, last))
        return ranges

    @staticmethod
    def _sections(length, ranges):
        result, cursor = [], 0
        for start, end in ranges:
            # Keep an explicit template section even when it is empty.  A
            # boundary token may overlap message text in one tokenizer but
            # not the other, making only one side's inter-message template
            # zero-length.  Omitting it changes section counts and strands
            # the other DDP rank.  Padding the explicit empty section is the
            # same section-wise operation used for non-empty template spans.
            result.append(("template", cursor, start))
            result.append(("message", start, end))
            cursor = end
        result.append(("template", cursor, length))
        return result

    @staticmethod
    def _render(tokenizer, messages, generation, kwargs):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation, **kwargs)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded.get("offset_mapping")
        if offsets is None:
            raise ValueError("C2C heterogeneous alignment requires a fast tokenizer with offsets")
        return text, list(encoded.input_ids), list(offsets)

    def align_chat(self, messages, *, add_generation_prompt):
        rendered = [self._render(tokenizer, messages, add_generation_prompt, kwargs)
                    for tokenizer, kwargs in zip((self.receiver, self.sender), self.template_kwargs)]
        sections = [self._sections(len(ids), self._ranges(offsets, self._spans(text, messages)))
                    for text, ids, offsets in rendered]
        if len(sections[0]) != len(sections[1]) or any(
                left[0] != right[0] for left, right in zip(*sections)):
            raise ValueError("C2C receiver/sender chat templates have incompatible sections")
        output = {"receiver_ids": [], "sender_ids": [],
                  "receiver_mask": [], "sender_mask": [], "sections": []}
        receiver_ids, sender_ids = rendered[0][1], rendered[1][1]
        for left, right in zip(*sections):
            kind, rs, re = left
            _, ss, se = right
            begin = len(output["receiver_ids"])
            if kind == "message":
                receiver = receiver_ids[rs:re]
                sender = self.align_tokens(receiver)
                receiver_mask = sender_mask = [1] * len(receiver)
            else:
                receiver, sender = receiver_ids[rs:re], sender_ids[ss:se]
                width = max(len(receiver), len(sender))
                receiver_mask = [1] * len(receiver) + [0] * (width - len(receiver))
                sender_mask = [1] * len(sender) + [0] * (width - len(sender))
                receiver += [self.receiver.pad_token_id] * (width - len(receiver))
                sender += [self.sender.pad_token_id] * (width - len(sender))
            output["receiver_ids"].extend(receiver)
            output["sender_ids"].extend(sender)
            output["receiver_mask"].extend(receiver_mask)
            output["sender_mask"].extend(sender_mask)
            output["sections"].append({"type": kind, "range": (begin, len(output["receiver_ids"]))})
        if len(output["receiver_ids"]) != len(output["sender_ids"]):
            raise AssertionError("C2C alignment produced unequal sequence lengths")
        return output


def layer_mapping(target_layers: int, source_layers: int, strategy="last_aligned"):
    """Return upstream C2C's one-source layer mapping."""
    if strategy == "last_aligned":
        offset = source_layers - target_layers
        return [min(max(offset + index, 0), source_layers - 1)
                for index in range(target_layers)]
    if strategy == "k_nearest":
        targets = [0.0] if target_layers == 1 else [i / (target_layers - 1) for i in range(target_layers)]
        sources = [0.0] if source_layers == 1 else [i / (source_layers - 1) for i in range(source_layers)]
        return [min(range(source_layers), key=lambda source: abs(sources[source] - target))
                for target in targets]
    raise ValueError("C2C mapping must be 'last_aligned' or 'k_nearest'")
