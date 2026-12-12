"""Lossless C2C native-projector export for the unified evaluator."""
import json
from pathlib import Path
from latentcommbench.config import load_config


def export_checkpoint(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    import torch
    config = load_config(source / 'config.yaml')
    depth = config['model']['projector']['num_layers']
    layers = json.loads(Path(config['model']['receiver'], 'config.json').read_text())['num_hidden_layers']
    state = {}
    for i in range(layers):
        native = torch.load(source / f'projector_{i}.pt', map_location='cpu', weights_only=True)
        mapping = {'gate_temperature': 'temperature'}
        for kind in ('key', 'value'):
            for suffix in ('weight', 'bias'):
                mapping[f'{kind}_in.{suffix}'] = f'paths.{i}.{kind}.input.{suffix}'
                mapping[f'{kind}_scalar_head.{suffix}'] = f'paths.{i}.{kind}.scalar.1.{suffix}'
                mapping[f'{kind}_proj_out.{suffix}'] = f'paths.{i}.{kind}.projection.{depth-2}.{suffix}'
            mapping[f'{kind}_gate_logit'] = f'paths.{i}.{kind}.gate_logit'
            for suffix in ('norm.weight', 'w1.weight', 'w2.weight'):
                mapping[f'{kind}_mlp1.blocks.0.{suffix}'] = f'paths.{i}.{kind}.common.{suffix}'
                mapping[f'{kind}_scalar_mlp2.blocks.0.{suffix}'] = f'paths.{i}.{kind}.scalar.0.{suffix}'
                for j in range(depth-2):
                    mapping[f'{kind}_proj_mlp2.blocks.{j}.{suffix}'] = f'paths.{i}.{kind}.projection.{j}.{suffix}'
        if set(native) != set(mapping):
            raise ValueError('Unexpected native C2C checkpoint keys')
        for key, value in native.items():
            target = mapping[key]
            if target in state and not torch.equal(state[target], value):
                raise ValueError('Inconsistent C2C temperatures')
            state[target] = value
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    selection_path = source / 'selection.json'
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else None
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    torch.save({'bridge': state, 'source': str(source), 'selection': selection, 'config': config}, temporary)
    temporary.replace(destination)
