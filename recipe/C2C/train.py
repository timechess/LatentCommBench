"""C2C OpenHermes pretraining entry."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pretrain = sub.add_parser('pretrain', help='Independent official-protocol OpenHermes training')
    pretrain.add_argument('--config', type=Path, default=Path(__file__).with_name('pretrain.yaml'))
    pretrain.add_argument('--gpus', help='Comma-separated physical GPU indices')
    pretrain.add_argument('--output', type=Path, help='New run directory; defaults to timestamped directory')
    pretrain.add_argument('--check', action='store_true', help='Two-update four-rank smoke run')
    pretrain.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    from .pretrain import launch
    return launch(args.config, args.gpus, args.output, args.check, args.dry_run)


if __name__ == '__main__':
    main()
