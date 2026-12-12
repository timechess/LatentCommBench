"""Train a configured DenseComm stage or generate receiver supervision traces."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from latentcommbench.config import load_config, save_config

import torch

from latentcommbench.data import read
from latentcommbench.eval.batch import records
from latentcommbench.eval.runner import build
from latentcommbench.core import training
from latentcommbench.core.cost import Cost


def gold_answer(example):
    """Only the gold final answer may guide generation, never an existing rationale."""
    if 'answer' not in example.target:
        raise ValueError(f'Missing explicit gold answer: {example.task.id}')
    return str(example.target['answer'])


def trace_prompt(example):
    from latentcommbench.core.prompts import fusion, ending
    benchmark = example.metadata['benchmark']
    return (fusion(example.task, benchmark) +
            '\n\nReference final answer (for constructing this training solution only):\n' +
            gold_answer(example) +
            '\n\nWrite a concise, self-contained step-by-step solution that arrives at this answer. '
            'Explain the reasoning; do not mention the reference or copy a format placeholder. '
            + ending(benchmark))


def trace_target(example, generated):
    """Canonicalize a matching final choice; never conceal a contradictory answer."""
    from latentcommbench.eval.metrics import choice, boxed_answers
    if 'choices' in example.task.inputs:
        label = choice(generated, example.task.inputs['choices'])
        if label != gold_answer(example):
            raise ValueError('wrong_or_missing_final_answer')
        boxes = list(boxed_answers(generated))
        # Preserve the generated rationale, but give the target one canonical ending.
        if boxes:
            generated = generated[:boxes[-1][0]].rstrip(' \n$')
        elif 'Answer:' in generated:
            generated = generated.rsplit('Answer:', 1)[0].rstrip()
        return generated + '\n\n\\boxed{' + label + '}'
    return generated


def traces(config, output, *, split, batch_size, limit=None):
    """Use only the specified saved split. Gold guidance never enters task inputs."""
    started = perf_counter()
    settings = config["training"]
    torch.manual_seed(config["seed"])
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = records(output, repair=True)
    rejected_path = output.with_suffix(".rejected.jsonl")
    rejected = records(rejected_path, repair=True)
    done = {row['id'] for row in completed} | {row['id'] for row in rejected}
    field = 'training_data' if split == 'train' else 'validation_data'
    path = settings.get('source_' + field, config[field])
    examples = list(read(path))
    assert all(ex.metadata["split"] == split for ex in examples)
    examples = [ex for ex in examples if ex.task.id not in done][:limit]
    # Long prompts together limit padding; output IDs preserve the saved split.
    examples.sort(key=lambda ex: len(str(ex.task.inputs)))
    ledger = output.with_suffix('.cost.jsonl')
    unmetered = len(done) if not ledger.exists() else 0
    cost = Cost([config['agents']['receiver'].get('device', 'cuda:0')], started=started)
    status = 'failed'
    try:
        manager = build(dict(recipe='recipe.baselines.recipe:Single',
                             agents={'receiver': config['agents']['receiver']},
                             options={'workflow': config['options']['workflow']}))
        agent = manager.agents['receiver']
        agent.observer = cost
        eos = agent.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        cost.enter('gold_guided_trace_generation')
        with output.open('a') as stream, rejected_path.open('a') as failures:
            for start in range(0, len(examples), batch_size):
                batch = examples[start:start + batch_size]
                generated, terminated = {}, {}
                prompts = [trace_prompt(ex) for ex in batch]
                agent.reset()
                cost.examples('trace_attempts', len(batch))
                with torch.inference_mode():
                    agent.step(input_ids=agent.prompt(prompts), phase='trace_prefill')
                    texts = agent.generate(max_new_tokens=settings['answer_tokens'] - 16, temperature=0, compact=True)
                for ex, text, tokens, valid in zip(batch, texts, agent.generated_ids, agent.generated_mask):
                    generated[ex.task.id] = text
                    terminated[ex.task.id] = bool(torch.isin(tokens[valid], tokens.new_tensor(eos)).any())
                for ex in batch:
                    format_error = None
                    try:
                        text = trace_target(ex, generated[ex.task.id])
                    except ValueError as error:
                        text, format_error = generated[ex.task.id], str(error)
                    reason = ('generation_token_limit' if not terminated[ex.task.id] else
                              'answer_token_limit' if len(agent.tokenizer.encode(text, add_special_tokens=False)) >= settings['answer_tokens'] else format_error)
                    if reason:
                        row = dict(id=ex.task.id, benchmark=ex.metadata['benchmark'], reason=reason)
                        failures.write(json.dumps(row) + '\n')
                        rejected.append(row)
                        cost.examples('rejected', 1)
                        continue
                    row = dict(id=ex.task.id, inputs=ex.task.inputs, target=ex.target | {'answer': gold_answer(ex), 'response': text},
                               metadata=ex.metadata | {'trace_mode': 'receiver_self_guided',
                                   'supervision_source': Path(config['agents']['receiver']['model']).name + '_gold_guided',
                                   'trace_model': config['agents']['receiver']['model']})
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    completed.append(row)
                    cost.examples('accepted', 1)
                stream.flush()
                failures.flush()
                print(json.dumps(dict(processed_this_run=start+len(batch), total_this_run=len(examples),
                    accepted=len(completed), rejected=len(rejected), elapsed_seconds=perf_counter()-started,
                    eta_seconds=(perf_counter()-started)/(start+len(batch))*(len(examples)-start-len(batch)))), flush=True)
        status = 'complete'
    finally:
        cost.save(ledger, status=status, metadata=dict(config=config, split=split, source=path,
            reused_rows=len(done), preexisting_unmetered_rows=unmetered))
    manifest = dict(source=path, split=split, receiver=config["agents"]["receiver"]["model"], seed=config["seed"],
                    count=len(completed), by_benchmark=dict(Counter(r["metadata"]["benchmark"] for r in completed)),
                    rejected=len(rejected), rejection_reasons=dict(Counter(r["reason"] for r in rejected)),
                    answer_tokens=settings["answer_tokens"], max_new_tokens=settings["answer_tokens"] - 16,
                    cost_ledger=str(ledger), preexisting_unmetered_rows=unmetered)
    save_config(output.with_suffix(".manifest.json"), manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("config", type=Path)
    stage.add_argument("output", type=Path)
    stage.add_argument("--check", action="store_true")
    trace = sub.add_parser("traces")
    trace.add_argument("config", type=Path, help="Generation-stage config with the original task split paths")
    trace.add_argument("output", type=Path)
    trace.add_argument("--split", choices=("train", "validation"), default="train")
    trace.add_argument("--batch-size", type=int, default=8)
    trace.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "stage":
        return training.run(load_config(args.config), args.output, check=args.check)
    elif args.command == "traces":
        traces(load_config(args.config), args.output, split=args.split,
               batch_size=args.batch_size, limit=args.limit)


if __name__ == "__main__":
    main()
