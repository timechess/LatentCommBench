"""Streaming cost ledger for training and offline supervision generation."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from latentcommbench.eval.runtime import model_flops


class Cost:
    """Wall/GPU allocation time includes backward; FLOPs explicitly cover forward only."""

    def __init__(self, devices=(), *, started=None):
        self.devices = sorted({torch.device(d) for d in devices if torch.device(d).type == 'cuda'}, key=str)
        self.started = self.last = perf_counter() if started is None else started
        self.phase = 'setup'
        self.phases = defaultdict(Counter)
        self.id = uuid4().hex
        if self.devices:
            torch.cuda.init()
        for device in self.devices:
            torch.cuda.reset_peak_memory_stats(device)

    def enter(self, phase):
        for device in self.devices:
            torch.cuda.synchronize(device)
        now = perf_counter()
        self.phases[self.phase]['wall_seconds'] += now - self.last
        self.last, self.phase = now, phase

    def examples(self, purpose, count):
        self.phases[self.phase][f'examples/{purpose}'] += count

    def __call__(self, event):
        values = self.phases[self.phase]
        kind = event['kind']
        if kind == 'forward':
            name = f'{event["agent"]}/{event["phase"]}'
            values[f'forward_calls/{name}'] += 1
            values[f'forward_query_tokens_including_padding/{name}'] += event['batch'] * event['query']
            values['estimated_forward_flops'] += model_flops(event)
        elif kind == 'generation':
            values[f'generated_tokens/{event["agent"]}'] += sum(event['tokens'])
            values[f'length_limited/{event["agent"]}'] += event['finish_reasons'].count('length')
        elif kind == 'supervision':
            values[f'supervised_tokens/{event.get("purpose", "answer")}'] += event['tokens']
        elif kind == 'sample_use':
            self.examples('packet/' + event['purpose'], event['count'])
        values['estimated_forward_flops'] += event.get('flops', 0)

    def save(self, path, *, status, metadata):
        self.enter(self.phase)
        wall = sum(values['wall_seconds'] for values in self.phases.values())
        report = dict(kind='invocation', invocation=self.id, utc=datetime.now(timezone.utc).isoformat(),
                      status=status, wall_seconds=wall, gpu_seconds=wall * len(self.devices),
                      gpu_hours=wall * len(self.devices) / 3600, devices=list(map(str, self.devices)),
                      hardware={str(d): dict(name=torch.cuda.get_device_name(d),
                          total_memory_bytes=torch.cuda.get_device_properties(d).total_memory) for d in self.devices},
                      torch_version=str(torch.__version__),
                      phases=dict(self.phases), metadata=metadata,
                      estimated_forward_flops=sum(v['estimated_forward_flops'] for v in self.phases.values()),
                      total_flops=None, unaccounted_flops=['backward', 'optimizer', 'norm', 'softmax', 'RoPE', 'activation'],
                      memory={str(d): dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(d),
                                          peak_reserved_bytes=torch.cuda.max_memory_reserved(d)) for d in self.devices})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as stream:
            stream.write(json.dumps(report) + '\n')
        return report
