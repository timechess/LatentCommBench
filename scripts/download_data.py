"""Download pinned benchmark releases to data/raw; models and scoring are independent."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import json
from pathlib import Path
import re
from urllib.request import urlretrieve

from huggingface_hub import HfApi, hf_hub_download
import requests


HF = {
    "math500": (
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        ["test.jsonl"],
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        ["main/test-00000-of-00001.parquet", "main/train-00000-of-00001.parquet"],
    ),
    "arc": (
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        ["ARC-Challenge/test-00000-of-00001.parquet"],
    ),
    "hotpotqa": (
        "hotpotqa/hotpot_qa",
        "1908d6afbbead072334abe2965f91bd2709910ab",
        ["distractor/validation-00000-of-00001.parquet"],
    ),
    "mmlu-redux": (
        "edinburgh-dawg/mmlu-redux-2.0",
        "372ea425445d51e1ba1188c56e5e893f8138621f",
        None,
    ),
}
URLS = {
    "qasper-train-dev-v0.3.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "HumanEvalPlus-v0.1.10.jsonl.gz": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
    "MbppPlus-v0.2.0.jsonl.gz": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
    "musique_v1.0.zip": "https://drive.google.com/uc?export=download&id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h",
}


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    sources, jobs = {}, []
    for name, (repo, revision, files) in HF.items():
        if files is None:
            files = [
                p
                for p in HfApi().list_repo_files(
                    repo, repo_type="dataset", revision=revision
                )
                if p.endswith(".arrow")
            ]
        for file in files:
            sources[f"{name}/{file}"] = dict(repo=repo, revision=revision, file=file)
            jobs.append((repo, revision, file, root / name))

    def fetch(job):
        repo, revision, file, directory = job
        hf_hub_download(
            repo, file, repo_type="dataset", revision=revision, local_dir=directory
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, jobs))
    for name, url in URLS.items():
        path = root / name
        sources[name] = dict(url=url)
        if path.exists():
            continue
        temp = path.with_suffix(path.suffix + ".tmp")
        if name == "musique_v1.0.zip":
            with requests.Session() as session:
                page = session.get(url, timeout=60)
                page.raise_for_status()
                action = html.unescape(
                    re.search(r'<form[^>]*action="([^"]+)"', page.text).group(1)
                )
                params = {
                    k: html.unescape(v)
                    for k, v in re.findall(
                        r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', page.text
                    )
                }
                with session.get(
                    action, params=params, stream=True, timeout=60
                ) as response:
                    response.raise_for_status()
                    with temp.open("wb") as f:
                        for chunk in response.iter_content(1024 * 1024):
                            f.write(chunk)
        else:
            urlretrieve(url, temp)
        temp.replace(path)
        print(name, flush=True)
    (root / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    download(parser.parse_args().root)
