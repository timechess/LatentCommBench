"""Load YAML settings and write YAML configs or JSON artifacts."""

import json
from pathlib import Path
import re

import yaml


class _ConfigLoader(yaml.SafeLoader):
    """Accept scientific notation such as 1e-4."""


_ConfigLoader.add_implicit_resolver(
    'tag:yaml.org,2002:float',
    re.compile(r'^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$'),
    list('-+0123456789.'),
)


def load_config(path):
    config = yaml.load(Path(path).read_text(), Loader=_ConfigLoader)
    if not isinstance(config, dict):
        raise ValueError(f'Configuration must be a mapping: {path}')
    return config


def save_config(path, config):
    path = Path(path)
    text = (json.dumps(config, indent=2) + '\n' if path.suffix == '.json' else
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)
