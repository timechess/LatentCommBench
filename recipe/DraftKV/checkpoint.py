"""Load legacy or native DraftKV checkpoints without changing tensor values."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from recipe.posttrain import digest
from .recipe import Projection


def import_checkpoint(source, config, destination):
    """Rename official trainable tensors; validate mapping, shapes and exact values."""
    source = Path(source).resolve()
    payload = torch.load(source, map_location='cpu', weights_only=True)
    options = config['options']
    mapping = dict(zip(options['target_layers'], options['source_layers']))
    if 'bridge' in payload:
        origin = payload['config']
        old = origin['options']
        old_mapping = dict(zip(old['target_layers'], old['source_layers']))
        models = {role: origin['agents'][role]['model'] for role in ('sender', 'receiver')}
        converted = payload['bridge']
    else:
        old_mapping = {int(k): int(v) for k, v in payload['layer_mapping'].items()}
        models = dict(sender=payload['sharer'], receiver=payload['receiver'])
        state = payload['communication_state']
        converted, used = {}, set()
        for layer in mapping:
            for index, kind in enumerate(('key', 'value')):
                original = f'projectors.{layer}.{kind}.weight'
                converted[f'paths.{layer}.{index}.weight'] = state['projection'][original]
                used.add(original)
            converted[f'gates.{layer}'] = state['gate_logits'][str(layer)]
        if used != set(state['projection']) or set(state['gate_logits']) != set(map(str, mapping)):
            raise ValueError('Unmapped checkpoint parameters')
    if old_mapping != mapping:
        raise ValueError('Checkpoint communication layers differ from the recipe')
    for role, model in models.items():
        if Path(model).name != Path(config['agents'][role]['model']).name:
            raise ValueError(f'{role} model differs from checkpoint')
    configs = [SimpleNamespace(**json.loads((Path(config['agents'][role]['model']) / 'config.json').read_text()))
               for role in ('sender', 'receiver')]
    bridge = Projection(*configs, options['source_layers'], options['target_layers'])
    bridge.load_state_dict(converted, strict=True)
    for name, value in bridge.state_dict().items():
        torch.testing.assert_close(value, converted[name].to(value), rtol=0, atol=0)
    provenance = dict(source=str(source), source_sha256=digest(source),
                      source_protocol=payload.get('protocol', 'native'),
                      source_update=payload.get('optimizer_update', payload.get('step')),
                      layer_mapping=mapping, trainable_parameters=sum(t.numel() for t in converted.values()),
                      conversion='key rename only; exact tensor values, no optimizer state carried over')
    torch.save(dict(bridge=converted, config=config, provenance=provenance), destination)
    return provenance
