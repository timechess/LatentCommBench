"""Select layers using attention to sender evidence on a separate calibration split."""

import argparse
from itertools import islice
import json
from pathlib import Path

from latentcommbench.config import load_config

import numpy as np
import torch

from latentcommbench.eval.runner import build
from latentcommbench.core.cost import Cost
from recipe.KVComm.recipe import rank_layers, Selection
from recipe.calibration import examples as calibration_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.8,
                        help="Attention weight in layer ranking (paper Qwen setting: 0.8)")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha must be in [0, 1]')
    config = load_config(args.config)
    torch.manual_seed(config.get('seed', 42))
    config.pop("calibration", None)
    examples = calibration_examples(config)
    cost = Cost([s.get("device", "cuda:0") for s in config["agents"].values()])
    manager = build(config, cost)
    sender = next(agent for name, agent in manager.agents.items() if name != 'receiver')
    receiver = manager.agents['receiver']
    layers = sender.model.config.num_hidden_layers
    if layers != receiver.model.config.num_hidden_layers:
        raise ValueError("Calibration currently scores one-to-one layer mappings")
    manager.bridges["select"] = Selection(layers, layers, list(range(layers)))
    scores, ids = [], []
    original = receiver.model.config._attn_implementation
    ledger = args.output.with_suffix('.cost.jsonl')
    cost.enter('calibration')
    status = 'failed'
    try:
        for example in islice(examples, args.samples):
            manager.reset()
            with torch.no_grad():
                for agent in manager.agents.values():
                    agent.batched = True
                manager.prepare_evidence([example.task])
                receiver.model.set_attn_implementation("eager")
                result = receiver.prefill(manager.prompt(example.task, "receiver"),
                                          output_attentions=True, phase="calibration")
                query_length = result.attentions[0].shape[-2]
                receiver.model.set_attn_implementation(original)
                scores.append(
                    [
                        a[..., 1 : -query_length].sum(-1).mean().item()
                        for a in result.attentions
                    ]
                )
                ids.append(example.task.id)
                del result
            print(
                f"calibration {len(ids)}/{args.samples}: {example.task.id}", flush=True
            )
        status = 'complete'
    finally:
        receiver.model.set_attn_implementation(original)
        manager.reset()
        cost.save(ledger, status=status, metadata=dict(config=config))
    importance = np.mean(scores, axis=0)
    ranking, scores = rank_layers(importance, alpha=args.alpha)
    report = dict(
        selected=ranking[: int(args.ratio * layers)],
        ranking=ranking,
        scores=scores,
        importance=importance.tolist(),
        selection=dict(alpha=args.alpha, mu=0.5, sigma=10.0, ratio=args.ratio),
        calibration_scope=config.get('calibration_scope'),
        calibration_protocol=config.get('calibration_protocol'),
        ids=ids,
        config=config,
        cost_ledger=str(ledger),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("selected:", report["selected"])


if __name__ == "__main__":
    main()
