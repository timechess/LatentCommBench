"""Fixed shared-input splits, native response supervision, no token truncation."""
import json
from latentcommbench.core import Task
from latentcommbench.core.prompts import fusion
from .pretrain_data import AlignedChatDataset, ChatDataset

class SharedDataset:
    def __init__(self, path, receiver_tokenizer, sender_tokenizer, settings, alignment):
        records = []
        for line in open(path):
            row = json.loads(line)
            prompt = fusion(Task(row['id'], row['inputs']), row['metadata']['benchmark'])
            answer = row['target']['response']
            if len(receiver_tokenizer.encode(answer, add_special_tokens=False))+1 > settings['answer_tokens']:
                raise ValueError(f'Supervision exceeds token budget: {row["id"]}')
            records.append({'conversations': [{'from':'human','value':prompt},{'from':'gpt','value':answer}]})
        base = (AlignedChatDataset(None, receiver_tokenizer, sender_tokenizer, alignment,
                                   records=records, max_length=settings['max_length'])
                if alignment.get('enabled') else None)
        if base is None:
            base = ChatDataset.__new__(ChatDataset)
            base.tokenizer, base.data = receiver_tokenizer, records
            base.chat_template_kwargs = alignment.get('receiver_chat_template_kwargs', {})
            base.max_length = settings['max_length']
        self.base = base
        self.features = []
        for i in range(len(self)):
            feature = self.base[i]
            # Section padding can combine the longest prompt and response from different rows.
            ids = feature.get('receiver_input_ids', feature.get('input_ids'))
            if feature['boundary'] > settings['max_input_tokens'] or len(ids)-feature['boundary'] > settings['answer_tokens']+16:
                raise ValueError('Encoded prompt/response exceeds declared section budget')
            self.features.append(feature)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return self.features[index]
