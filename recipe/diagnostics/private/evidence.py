"""Out-of-band HotpotQA document labels and token intervals; never modify prompts."""
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path('data/raw/hotpotqa/distractor/validation-00000-of-00001.parquet')
SUPPORT, DISTRACTOR, OTHER, RECEIVER = range(4)
CATEGORIES = ('support', 'distractor', 'sender_other', 'receiver_prompt')


class Gold:
    def __init__(self, path=RAW):
        self.rows = {r['id']: r for r in pq.read_table(path, columns=['id', 'question', 'context', 'supporting_facts']).to_pylist()}

    def supporting_titles(self, task):
        raw = self.rows[task.id.rsplit('/', 1)[-1]]
        docs = [d for role, group in task.inputs['contexts'].items() if role != 'receiver' for d in group]
        expected = [dict(title=title, text=' '.join(s.strip() for s in sentences))
                    for title, sentences in zip(raw['context']['title'], raw['context']['sentences'], strict=True)]
        if raw['question'] != task.inputs['question'] or docs != expected:
            raise ValueError(f'{task.id}: normalized question/documents differ from raw HotpotQA')
        titles = set(raw['supporting_facts']['title'])
        if not titles or not titles <= {d['title'] for d in docs}:
            raise ValueError(f'{task.id}: supporting document titles are missing')
        return titles


def ranges(indices):
    """Sorted integer positions -> half-open intervals."""
    result = []
    for i in indices:
        if result and result[-1][1] == i:
            result[-1][1] += 1
        else:
            result.append([i, i + 1])
    return result


def overlapping(offsets, start, end):
    return [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]


def annotate(manager, task, titles):
    result = dict(id=task.id, senders={})
    for name, agent in manager.agents.items():
        text = manager.prompt(task, name)
        rendered = agent.render(text)
        encoded = agent.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = encoded['input_ids'], encoded['offset_mapping']
        if ids != agent.tokenizer.encode(rendered, add_special_tokens=False):
            raise ValueError('Offset tokenization differs from the actual model input tokenization')
        if name == 'receiver':
            prefix = 'Question: '
            start = rendered.index(text) + text.index(prefix) + len(prefix)
            query = overlapping(offsets, start, start + len(task.inputs['question']))
            if not query:
                raise ValueError('Question maps to zero query tokens')
            result['receiver'] = dict(ids=ids, query_indices=query, query_ranges=ranges(query),
                                      prompt_tokens=len(ids))
            continue
        labels = [OTHER] * len(ids)
        cursor = rendered.index(text)
        documents = []
        for i, doc in enumerate(task.inputs['contexts'][name], 1):
            title = doc.get('title', doc.get('section', ''))
            lead = f'Document {i}: '
            block = lead + title + '\n' + doc['text']
            start = rendered.index(block, cursor)
            cursor = start + len(block)
            # Label title+body only; Document N, separators, instructions and chat
            # markers stay OTHER. A token overlapping content belongs to that doc.
            selected = overlapping(offsets, start + len(lead), cursor)
            category = SUPPORT if title in titles else DISTRACTOR
            for j in selected:
                if labels[j] != OTHER:
                    raise ValueError('A token overlaps two document contents')
                labels[j] = category
            documents.append(dict(title=title, category=CATEGORIES[category],
                                  character_range=[start + len(lead), cursor],
                                  token_ranges=ranges(selected), tokens=len(selected)))
        result['senders'][name] = dict(ids=ids, labels=labels, documents=documents,
                                      prompt_tokens=len(ids))
    return result


def public_annotation(annotation):
    """Store ranges/counts rather than duplicating full input text and token arrays."""
    return dict(id=annotation['id'],
                senders={name: {k: v for k, v in row.items() if k not in ('ids', 'labels')}
                         for name, row in annotation['senders'].items()},
                receiver={k: v for k, v in annotation['receiver'].items() if k != 'ids'},
                interval='zero-based half-open token positions in each unpadded native prompt',
                support_definition='whole title+body of documents named in official supporting_facts')
