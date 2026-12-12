"""Download the ARC splits used to prepare shared-input supervision."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


SOURCES = {
    'arc': ('allenai/ai2_arc', '210d026faf9955653af8916fad021475a3f00453', [
        f'{subset}/{split}-00000-of-00001.parquet'
        for subset in ('ARC-Easy', 'ARC-Challenge') for split in ('train', 'validation')]),
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data'))
    args = parser.parse_args()
    for name, (repo, revision, files) in SOURCES.items():
        if name == 'arc':
            files = files + ['ARC-Easy/test-00000-of-00001.parquet']
        for file in files:
            hf_hub_download(repo, file, repo_type='dataset', revision=revision,
                            local_dir=args.root / 'raw/training' / name)
