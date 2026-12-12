"""DraftKV reconstruction data and statistics (re-implemented from the official recipe)."""
import random

import torch
import torch.nn.functional as F


SYSTEM = ('You are a lossless communication decoder. Recover the hidden message '
          'exactly and do not add, remove, explain, or rewrite anything.')
USER = 'Output the hidden message exactly.'


def normalize_text(value):
    return str(value).replace('\r\n', '\n').replace('\r', '\n').strip()


def encode_chat(tokenizer, prompt, message):
    """Return (full_ids, prompt_length, message_suffix); the prompt must be an exact token prefix."""
    def ids(messages, generation):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation,
                                             enable_thinking=False)
        return tokenizer(text, add_special_tokens=False)['input_ids']
    prompt_ids = ids(prompt, True)
    full = ids(prompt + [{'role': 'assistant', 'content': message}], False)
    if len(full) <= len(prompt_ids) or full[:len(prompt_ids)] != prompt_ids:
        raise ValueError('assistant message is not an exact token suffix of the prompt')
    return full, len(prompt_ids), full[len(prompt_ids):]


def encode_reconstruction_record(record, receiver_tokenizer, sender_tokenizer, *, min_message_tokens,
                                 max_message_tokens, max_receiver_length, max_sharer_length):
    message = normalize_text(record['message'])
    source = [dict(m) for m in record['source_messages']]
    sender_full, sender_prompt, sender_suffix = encode_chat(sender_tokenizer, source[:-1], message)
    prompt = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': USER}]
    receiver_full, receiver_prompt, receiver_suffix = encode_chat(receiver_tokenizer, prompt, message)
    natural = encode_chat(receiver_tokenizer, prompt, normalize_text(record['natural_message']))[2]
    if (len(natural) < min_message_tokens or len(receiver_suffix) > max_message_tokens
            or len(receiver_full) > max_receiver_length or len(sender_full) > max_sharer_length):
        raise ValueError('reconstruction record violates the configured length limits')
    return dict(receiver_input_ids=receiver_full, labels=[-100] * receiver_prompt + receiver_suffix,
                sharer_input_ids=sender_full,
                sharer_draft_mask=[0] * sender_prompt + [1] * len(sender_suffix))


class DraftKVReconstructionCollator:
    """Right-pad; labels keep real EOS tokens."""

    def __init__(self, receiver_tokenizer, sender_tokenizer):
        self.receiver_pad, self.sender_pad = receiver_tokenizer.pad_token_id, sender_tokenizer.pad_token_id

    @staticmethod
    def pad(rows, value):
        width = max(map(len, rows))
        return torch.tensor([row + [value] * (width - len(row)) for row in rows])

    def __call__(self, features):
        column = lambda name: [f[name] for f in features]
        return dict(
            receiver_input_ids=self.pad(column('receiver_input_ids'), self.receiver_pad),
            receiver_attention_mask=self.pad([[1] * len(r) for r in column('receiver_input_ids')], 0),
            labels=self.pad(column('labels'), -100),
            sharer_input_ids=self.pad(column('sharer_input_ids'), self.sender_pad),
            sharer_attention_mask=self.pad([[1] * len(r) for r in column('sharer_input_ids')], 0),
            sharer_draft_mask=self.pad(column('sharer_draft_mask'), 0))


def make_no_fixed_point_mapping(example_ids, *, seed):
    """Deterministic derangement; falls back to a rotation after 1000 shuffles."""
    targets = [str(value) for value in example_ids]
    if len(targets) < 2 or len(targets) != len(set(targets)):
        raise ValueError('derangement requires at least two unique IDs')
    donors, rng = list(targets), random.Random(int(seed))
    for _ in range(1000):
        rng.shuffle(donors)
        if all(a != b for a, b in zip(targets, donors)):
            return dict(zip(targets, donors))
    return dict(zip(targets, targets[1:] + targets[:1]))


def token_reconstruction_stats(logits, labels):
    """Per-example causal NLL (sum/count/mean) and teacher-forced token accuracy."""
    logits, labels = logits[:, :-1].float(), labels.to(logits.device)[:, 1:]
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                             ignore_index=-100, reduction='none').reshape(labels.shape)
    valid = labels.ne(-100)
    count, total = valid.sum(1), (losses * valid).sum(1)
    correct = (logits.argmax(-1).eq(labels) & valid).sum(1)
    return dict(sum=total, count=count, mean=total / count.clamp_min(1),
                correct=correct, accuracy=correct / count.clamp_min(1))
