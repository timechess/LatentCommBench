"""Train a Draft-KV stage from its explicit configuration."""

import argparse
import sys
from pathlib import Path

from latentcommbench.config import load_config
from latentcommbench.core import training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(sys.argv[2:] if sys.argv[1:2] == ['stage'] else None)
    return training.run(load_config(args.config), args.output, check=args.check)


if __name__ == '__main__':
    main()
