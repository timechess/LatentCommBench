"""Independent ARC option-classification data protocol for Draft-KV Stage 3."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def prompt(task, *, sender):
    question=task.inputs['question'].strip()
    choices='\n'.join(f'{label}. {text}' for label,text in task.inputs['choices'].items())
    allowed='/'.join(task.inputs['choices'])
    if sender:
        instructions = ('- Carefully read the question and all options.\n'
                        '- Think step by step and explain your reasoning briefly.\n'
                        '- End with the exact form "The correct answer is LETTER".')
    else:
        instructions=('- Carefully read the question and all options.\n'
                      '- Select the single most correct answer.\n'
                      f'- Respond ONLY in the following format: "The correct answer is {allowed}".\n'
                      '- Do not include any explanations, additional text, or punctuation besides '
                      'the answer.\n\nThe correct answer is')
    return f'Accurately answer the following question:\n\n{question}\n\nChoices:\n{choices}\n\nInstructions:\n{instructions}'


def receiver_ids(agent,tasks):
    texts=[agent.render(prompt(t,sender=False))+'The correct answer is' for t in tasks]
    return agent.encode(texts)


def classification(logits, tokenizer, tasks, gold):
    ids=[tokenizer.encode(' '+chr(65+i),add_special_tokens=False)[0] for i in range(10)]
    if len(set(ids))!=10: raise ValueError('Option token IDs must be distinct')
    candidates=logits[:,ids].float()
    valid=torch.arange(10,device=logits.device)[None]<torch.tensor(
        [len(t.inputs['choices']) for t in tasks],device=logits.device)[:,None]
    candidates=candidates.masked_fill(~valid,-torch.inf)
    labels=torch.tensor([list(t.inputs['choices']).index(a) for t,a in zip(tasks,gold)],device=logits.device)
    loss=F.cross_entropy(candidates,labels,reduction='none')
    return loss,(candidates.argmax(-1)==labels).float()


def prepare(destination, source='data/raw/training/arc'):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from latentcommbench.core import Task
    tokens={r:AutoTokenizer.from_pretrained(f'models/Qwen3-{size}') for r,size in [('sender','4B'),('receiver','1.7B')]}
    rows=[];counts={};rejected=[]
    for subset,dataset in [('ARC-Easy','arc-e'),('ARC-Challenge','arc-c')]:
        for split in ['train','validation']:
            group=[]
            files=sorted((Path(source)/subset).glob(f'{split}-*.parquet'))
            if not files:raise FileNotFoundError(f'Missing ARC {subset}/{split}; run scripts.download_training')
            raw_rows=[row for path in files for row in pq.read_table(path).to_pylist()]
            for index,raw in enumerate(raw_rows):
                choice=raw['choices'];labels=[str(x).strip().upper() for x in choice['label']]
                texts=[str(x).strip() for x in choice['text']];answer=labels.index(str(raw['answerKey']).strip().upper())
                source_id=str(raw.get('id',index));digest=hashlib.sha256(json.dumps(
                    [dataset,subset,split,source_id],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()[:20]
                key=f'{dataset}:{subset}:{split}:{digest}'
                fields=dict(example_id=key,dataset=dataset,source_split=split,
                            question=raw['question'].strip(),choices=texts,answer_index=answer)
                sha=hashlib.sha256(json.dumps(fields,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                row=dict(id=key,inputs=dict(question=fields['question'],choices={chr(65+i):x for i,x in enumerate(texts)},benchmark='arc'),
                         target=dict(answer=chr(65+answer),response='\\boxed{'+chr(65+answer)+'}'),
                         metadata=dict(benchmark='arc',arc_subset=subset,source_split=split,source_id=source_id,record_sha256=sha))
                order=hashlib.sha256(f'31847\0{dataset}\0{split}\0{key}\0{sha}'.encode()).hexdigest()
                group.append((order,row))
            group.sort(key=lambda x:x[0]);held=max(1,min(len(group)-1,round(len(group)*.15)))
            for i,(_,row) in enumerate(group):
                row['metadata']['split']='validation' if i<held else 'train'
                task=Task(row['id'],row['inputs'])
                lengths={}
                for role,tokenizer in tokens.items():
                    rendered=tokenizer.apply_chat_template([{'role':'user','content':prompt(task,sender=role=='sender')}],
                        tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    if role=='receiver': rendered+='The correct answer is'
                    lengths[role]=len(tokenizer.encode(rendered,add_special_tokens=False))
                if lengths['receiver']>1280 or lengths['sender']+512>1792:
                    rejected.append(dict(id=row['id'],lengths=lengths));continue
                rows.append(row)
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    for split in ['train','validation']:
        selected=sorted([r for r in rows if r['metadata']['split']==split],key=lambda r:r['id'])
        counts[split]=len(selected)
        (destination/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
    report=dict(source=str(source),split_seed=31847,calibration_fraction=.15,stratify=['dataset','source_split'],
                counts=counts,rejected=rejected,protocol='draftkv-official-arc-option-classification',
                model_pair='Qwen3-4B -> Qwen3-1.7B',gold_visible_to_sender=False)
    (destination/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='data/posttrain/arc-official')
    parser.add_argument('--source',default='data/raw/training/arc')
    args=parser.parse_args()
    prepare(args.output,args.source)
