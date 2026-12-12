"""OpenHermes selection, chat supervision and section padding for C2C."""
import json
from pathlib import Path

import torch
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer


def messages(row):
    result = []
    for entry in row.get('conversations', []):
        role = entry.get('from') or entry.get('role')
        if role in ('human', 'user'):
            result.append(dict(role='user', content=str(entry.get('value', '')).strip()))
        elif role in ('gpt', 'assistant'):
            result.append(dict(role='assistant', content=str(entry.get('value', ''))))
    return result


def prepare(config):
    path = Path(config['prepared'])
    spec = {key: config[key] for key in ('source', 'num_samples', 'filter_tokenizer', 'max_tokens')}
    if (path/'manifest.json').exists():
        old = json.loads((path/'manifest.json').read_text())['spec']
        if (any(old[key] != spec[key] for key in ('num_samples', 'max_tokens')) or
                Path(old['filter_tokenizer']).name != Path(spec['filter_tokenizer']).name):
            raise ValueError('Prepared dataset configuration differs; use a new prepared path')
        return
    if path.exists():
        raise ValueError(f'Incomplete or foreign prepared dataset: {path}')
    with open(config['source']) as stream:
        raw = json.load(stream)
    ds = Dataset.from_dict({'conversations': [r['conversations'] for r in raw[:config['num_samples']]]})
    del raw
    tokenizer = AutoTokenizer.from_pretrained(config['filter_tokenizer'])
    template_kwargs = config.get('filter_chat_template_kwargs', {})
    def keep(batch):
        # Match the official batch-level exception policy and template defaults.
        try:
            texts = [tokenizer.apply_chat_template(messages({'conversations': row}),
                     tokenize=False, add_generation_prompt=False, **template_kwargs)
                     for row in batch['conversations']]
            return [len(ids) <= config['max_tokens'] for ids in
                    tokenizer(texts, add_special_tokens=False)['input_ids']]
        except Exception as error:
            print(f'Length filtering failed for a batch: {error}', flush=True)
            return [False] * len(batch['conversations'])
    ds = ds.filter(keep, batched=True, batch_size=4096, num_proc=config['filter_workers'])
    ds.save_to_disk(str(path))
    (path/'manifest.json').write_text(json.dumps(dict(spec=spec, retained=len(ds)), indent=2))


class ChatDataset:
    def __init__(self, path, tokenizer, chat_template_kwargs=None, max_length=32768):
        self.data = load_from_disk(str(path))
        self.tokenizer = tokenizer
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        chat = messages(self.data[index])
        prefix = self.tokenizer.apply_chat_template(chat[:-1], tokenize=False,
                    add_generation_prompt=True, **self.chat_template_kwargs)
        full = self.tokenizer.apply_chat_template(chat, tokenize=False,
                    add_generation_prompt=False, **self.chat_template_kwargs)
        instruction = self.tokenizer(prefix, add_special_tokens=False)['input_ids']
        tokens = self.tokenizer(full, add_special_tokens=False)['input_ids'][:self.max_length]
        if not 1 <= len(instruction) <= len(tokens):
            raise ValueError('Invalid instruction/full-conversation token boundary')
        labels = ([-100]*len(instruction) + tokens[len(instruction):])[:self.max_length]
        return dict(input_ids=tokens, labels=labels, boundary=len(instruction)-1)


class AlignedChatDataset:
    """Upstream C2C section alignment with separate receiver/sender token IDs."""
    def __init__(self, path, receiver_tokenizer, sender_tokenizer, alignment, *, records=None,
                 max_length=32768):
        from .alignment import TokenAligner
        self.data = load_from_disk(str(path)) if records is None else records
        self.aligner = TokenAligner(
            receiver_tokenizer, sender_tokenizer,
            strategy=alignment['strategy'],
            receiver_template_kwargs=alignment.get('receiver_chat_template_kwargs'),
            sender_template_kwargs=alignment.get('sender_chat_template_kwargs'))
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        chat = messages(self.data[index])
        try:
            aligned = self.aligner.align_chat(chat, add_generation_prompt=False)
        except Exception as error:
            raise ValueError(f'C2C alignment failed for prepared row {index}') from error
        for key in ('receiver_ids', 'sender_ids', 'receiver_mask', 'sender_mask'):
            aligned[key] = aligned[key][:self.max_length]
        message_sections = [section for section in aligned['sections'] if section['type'] == 'message']
        if not message_sections or chat[-1]['role'] != 'assistant':
            raise ValueError('C2C training row must end with an assistant message')
        boundary = min(message_sections[-1]['range'][0], self.max_length)
        labels = [-100] * boundary + aligned['receiver_ids'][boundary:]
        communication = [0] * len(aligned['receiver_ids'])
        for section in message_sections[:-1]:
            start, end = section['range']
            for position in range(start, min(end, boundary, len(communication))):
                communication[position] = 1
        return dict(receiver_input_ids=aligned['receiver_ids'], sender_input_ids=aligned['sender_ids'],
                    receiver_attention_mask=aligned['receiver_mask'],
                    sender_attention_mask=aligned['sender_mask'], communication_mask=communication,
                    labels=labels, boundary=boundary)


class Collator:
    def __init__(self, receiver_pad_id, max_length, sender_pad_id=None):
        self.receiver_pad_id = receiver_pad_id
        self.sender_pad_id = receiver_pad_id if sender_pad_id is None else sender_pad_id
        self.max_length = max_length

    def __call__(self, features):
        segmented = []
        for feature in features:
            full = feature.get('receiver_input_ids', feature.get('input_ids'))
            communication = feature.get(
                'communication_mask', [1] * feature['boundary'] + [0] * (len(full) - feature['boundary']))
            boundaries = [0]
            for index in range(1, len(communication)):
                if communication[index] != communication[index - 1]:
                    boundaries.append(index)
            boundaries.append(len(full))
            segmented.append([(boundaries[i], boundaries[i + 1], bool(communication[boundaries[i]]))
                              for i in range(len(boundaries) - 1) if boundaries[i] < boundaries[i + 1]])
        sections = []
        communicates = []
        for part in range(max(map(len, segmented))):
            rows = []
            flags = []
            for feature, parts in zip(features, segmented):
                full = feature.get('receiver_input_ids', feature.get('input_ids'))
                if part < len(parts):
                    start, end, flag = parts[part]
                    flags.append(flag)
                else:
                    start = end = len(full)
                receiver = full[start:end]
                sender = feature.get('sender_input_ids', feature.get('input_ids'))[start:end]
                receiver_mask = feature.get('receiver_attention_mask', [1] * len(full))[start:end]
                sender_mask = feature.get('sender_attention_mask', [1] * len(full))[start:end]
                rows.append((receiver, sender, feature['labels'][start:end], receiver_mask, sender_mask))
            if flags and any(flag != flags[0] for flag in flags):
                raise ValueError('C2C batch has incompatible communication section structure')
            width = max(len(row[0]) for row in rows)
            if width == 0:
                continue
            sections.append(dict(
                receiver_input_ids=torch.tensor([x+[self.receiver_pad_id]*(width-len(x)) for x, _, _, _, _ in rows]),
                sender_input_ids=torch.tensor([x+[self.sender_pad_id]*(width-len(x)) for _, x, _, _, _ in rows]),
                labels=torch.tensor([y+[-100]*(width-len(y)) for _, _, y, _, _ in rows]),
                receiver_attention_mask=torch.tensor([m+[0]*(width-len(m)) for _, _, _, m, _ in rows]),
                sender_attention_mask=torch.tensor([m+[0]*(width-len(m)) for _, _, _, _, m in rows])))
            communicates.append(flags[0] if flags else False)
        lengths, remaining = [], self.max_length
        for section in sections:
            if remaining <= 0:
                break
            n = min(remaining, section['receiver_input_ids'].shape[1])
            lengths.append(n)
            remaining -= n
        result = {key: torch.cat([s[key] for s in sections], 1)[:, :self.max_length]
                  for key in sections[0]}
        for role in ('receiver', 'sender'):
            mask = result[f'{role}_attention_mask'].long()
            result[f'{role}_position_ids'] = (mask.cumsum(-1) - 1).clamp_min(0)
        result['section_lengths'] = lengths
        result['section_communicates'] = communicates[:len(lengths)]
        return result
