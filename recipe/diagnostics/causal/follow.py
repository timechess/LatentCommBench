"""Experiment C helpers: answer extraction and greedy Single(4B) donor answers."""
import argparse
import json
from pathlib import Path
import re

import torch

from latentcommbench.config import load_config
from latentcommbench.data import read
from latentcommbench.eval.metrics import boxed_answers, choice, final_text
from latentcommbench.eval.runner import build, evaluation_runs


def normalize_math(text):
    text = re.sub(r'\\text\{([^{}]*)\}', r'\1', text)
    text = re.sub(r'\\(?:left|right|!|,|;|quad)|\$', '', text).replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    return re.sub(r'\s+', '', text).rstrip('.')


def extract(example, text):
    """Parsed answer of a response (option letter, or normalized boxed string); None if unparseable."""
    if example.metadata['benchmark'] == 'math500':
        boxed = [body for _, body in boxed_answers(final_text(text))]
        return normalize_math(boxed[-1]) if boxed else None
    return choice(text, example.task.inputs.get('choices', 'ABCD'))


def gold(example):
    answer = example.target['answer']
    return normalize_math(answer) if example.metadata['benchmark'] == 'math500' else answer


def examples_by_id(names=('arc', 'math500', 'mmlu-redux')):
    return {ex.task.id: ex for name in names for ex in read(f'data/eval/{name}/test.jsonl')}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True, help='finished run.py output; supplies the question ids')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    layout = json.loads((args.audit / 'run.json').read_text())['layout']
    config = next(c for c in evaluation_runs(load_config('recipe/baselines/shared-4b.yaml')).values()
                  if c['options']['benchmark'] == 'arc')
    for spec in config['agents'].values():
        spec['device'] = args.device
    manager = build(config)
    manager.decoding = dict(temperature=0.0, top_p=1.0)
    examples = examples_by_id()
    with (args.audit / 'donor_answers.jsonl').open('x') as out:
        for dataset, entry in layout.items():
            manager.benchmark = dataset
            ids = entry['ids']
            for start in range(0, len(ids), args.batch_size):
                chunk = [examples[i] for i in ids[start:start + args.batch_size]]
                for ex, text in zip(chunk, manager.run([ex.task for ex in chunk]), strict=True):
                    out.write(json.dumps(dict(id=ex.task.id, dataset=dataset, prediction=text,
                                              answer=extract(ex, text)), ensure_ascii=False) + '\n')
                out.flush()


if __name__ == '__main__':
    main()
