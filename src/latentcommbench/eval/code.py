from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys


@lru_cache(maxsize=2)
def problems(path):
    with gzip.open(path, "rt") as f:
        return {r["task_id"]: r for r in map(json.loads, f)}


def solution(text, problem):
    text = text.rsplit("</think>", 1)[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", text, re.S)
    entry = rf"\bdef\s+{re.escape(problem['entry_point'])}\s*\("
    code = next(
        (block for block in blocks if re.search(entry, block)),
        blocks[-1] if blocks else text,
    )
    if re.search(entry, code):
        return code
    return problem["prompt"] + code


def sandbox(request, *, timeout=150):
    command = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
    ]
    bindings = {path: path for path in ("/usr", "/lib", "/lib64", sys.base_prefix)}
    bindings[sys.prefix] = "/runtime"
    bindings[str(Path(__file__).with_name("code_worker.py"))] = "/worker.py"
    for source, target in bindings.items():
        command += ["--ro-bind", source, target]
    command += (
        "--proc /proc --dev /dev --tmpfs /tmp --dir /dev/shm --chdir /tmp".split()
    )
    for key, value in dict(
        HOME="/tmp",
        PATH="/runtime/bin:/usr/bin",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    ).items():
        command += ["--setenv", key, value]
    command += ["/runtime/bin/python", "/worker.py"]
    result = subprocess.run(
        command,
        input=json.dumps(request),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    return json.loads(result.stdout)


def score_code(dataset, target, prediction):
    problem = problems(target["source"])[target["task_id"]]
    return sandbox(
        dict(dataset=dataset, problem=problem, solution=solution(prediction, problem))
    )
