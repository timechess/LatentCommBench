"""Download benchmark backbones and optional training inputs from Hugging Face."""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', action='store_true', help='Include the C2C filter tokenizer and OpenHermes')
    parser.add_argument('--llama', action='store_true', help='Include the gated Appendix D receiver')
    args = parser.parse_args()
    repos = [
        ('Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'),
        ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'),
    ]
    if args.llama:
        repos.append(('meta-llama/Llama-3.2-1B-Instruct',
                      '9213176726f574b556790deb65791e0c5aa438b6'))
    for repo, revision in repos:
        snapshot_download(repo, revision=revision, local_dir=Path('models') / repo.split('/')[-1])
    if args.training:
        snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca',
                          local_dir='models/Qwen3-0.6B',
                          allow_patterns=['*.json', '*.txt', '*.jinja', '*.model'])
        hf_hub_download('teknium/OpenHermes-2.5', 'openhermes2_5.json',
                        repo_type='dataset', local_dir='data/OpenHermes-2.5',
                        revision='b82037821055c377bed0d495e72e46de3bc72e84')


if __name__ == '__main__':
    main()
