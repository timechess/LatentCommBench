"""Serial training queue for one heterogeneous sender/receiver model pair.

The queue deliberately finishes every method's general-data phase before it
constructs task supervision and starts the three task-data phases.  Method
entry points remain the owners of training logic and checkpoint formats.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def worker(args: argparse.Namespace) -> None:
    queue = args.queue_root.resolve()
    paths = {
        "c2c_pretrain": ROOT / "outputs/pretraining/C2C/qwen3-4b--llama3.2-1b",
        "densecomm_pretrain": ROOT / "outputs/pretraining/DenseComm/qwen3-4b--llama3.2-1b",
        "draftkv_pretrain": ROOT / "outputs/pretraining/DraftKV/qwen3-4b--llama3.2-1b",
        "traces": ROOT / "data/posttrain/arc-receiver-guided/llama3.2-1b",
        "draft_cache": ROOT / "data/posttrain/arc-official/draftkv-qwen3-4b-reasoning",
        "c2c_posttrain": ROOT / "outputs/finetuning/C2C/qwen3-4b--llama3.2-1b",
        "densecomm_posttrain": ROOT / "outputs/finetuning/DenseComm/qwen3-4b--llama3.2-1b",
        "draftkv_posttrain": ROOT / "outputs/posttraining/DraftKV/qwen3-4b--llama3.2-1b",
    }
    c2c_pre = ROOT / "recipe/C2C/pretrain-qwen3-4b-llama3.2-1b.yaml"
    dense_pre = ROOT / "recipe/DenseComm/pretrain-qwen3-4b-llama3.2-1b.yaml"
    draft_pre = ROOT / "recipe/DraftKV/pretrain-qwen3-4b-llama3.2-1b.yaml"
    c2c_post = ROOT / "recipe/C2C/posttrain-qwen3-4b-llama3.2-1b.yaml"
    dense_post = ROOT / "recipe/DenseComm/posttrain-qwen3-4b-llama3.2-1b.yaml"
    draft_post = ROOT / "recipe/DraftKV/posttrain-qwen3-4b-llama3.2-1b.yaml"
    py = sys.executable
    stages = [
        ("c2c-pretrain", [py, "-u", "-m", "recipe.C2C.train", "pretrain",
          "--config", str(c2c_pre), "--gpus", args.gpus, "--output", str(paths["c2c_pretrain"])]),
        ("densecomm-pretrain", [py, "-u", "-m", "recipe.DenseComm.pretrain",
          "--config", str(dense_pre), "--gpus", args.gpus, "--output", str(paths["densecomm_pretrain"])]),
        ("draftkv-pretrain", [py, "-u", "-m", "recipe.DraftKV.pretrain",
          "--config", str(draft_pre), "--gpu", args.gpus.split(",")[0],
          "--output", str(paths["draftkv_pretrain"])]),
        ("prepare-task-data", [py, "-u", "-m", "recipe.prepare_arc_posttrain",
          "--gpus", args.gpus, "--dense-config", str(dense_post),
          "--draft-config", str(draft_post), "--output", str(paths["traces"])]),
        ("c2c-posttrain", [py, "-u", "-m", "recipe.C2C.posttrain",
          "--config", str(c2c_post), "--gpus", args.gpus,
          "--checkpoint", str(paths["c2c_pretrain"] / "best"),
          "--output", str(paths["c2c_posttrain"])]),
        ("densecomm-posttrain", [py, "-u", "-m", "recipe.DenseComm.posttrain",
          "--config", str(dense_post), "--gpus", args.gpus,
          "--checkpoint", str(paths["densecomm_pretrain"] / "train/final.pt"),
          "--output", str(paths["densecomm_posttrain"])]),
        ("draftkv-posttrain", [py, "-u", "-m", "recipe.DraftKV.posttrain",
          "--config", str(draft_post), "--gpu", args.gpus.split(",")[0],
          "--checkpoint", str(paths["draftkv_pretrain"] / "stage2_openhermes/train/last.pt"),
          "--output", str(paths["draftkv_posttrain"])]),
    ]
    state = {
        "status": "running",
        "pid": os.getpid(),
        "gpus": args.gpus,
        "started": time.time(),
        "stages": [name for name, _ in stages],
        "paths": {key: str(value) for key, value in paths.items()},
        "completed": [],
    }
    write(queue / "status.json", state)
    try:
        for name, command in stages:
            completed_artifacts = {
                "c2c-pretrain": paths["c2c_pretrain"] / "completed.json",
                "densecomm-pretrain": paths["densecomm_pretrain"] / "train/summary.json",
                "draftkv-pretrain": paths["draftkv_pretrain"] / "stage2_openhermes/train/artifacts.json",
                "prepare-task-data": paths["draft_cache"] / "manifest.json",
                "c2c-posttrain": paths["c2c_posttrain"] / "completed.json",
                "densecomm-posttrain": paths["densecomm_posttrain"] / "train/summary.json",
                "draftkv-posttrain": paths["draftkv_posttrain"] / "train/artifacts.json",
            }
            if completed_artifacts[name].is_file() and (
                name != 'prepare-task-data' or (paths['traces'] / 'manifest.json').is_file()
            ):
                state["completed"].append(name)
                state["last_completed"] = time.time()
                state["skipped_completed"] = name
                write(queue / "status.json", state)
                continue
            state.update(stage=name, stage_started=time.time(), command=command)
            write(queue / "status.json", state)
            with (queue / f"{name}.log").open("a") as log:
                stage_env = dict(os.environ, PYTHONUNBUFFERED="1")
                if name == "draftkv-pretrain":
                    stage_env["LATENTCOMMBENCH_WAIT_GPUS"] = args.gpus
                subprocess.run(command, cwd=ROOT, check=True, stdout=log,
                               stderr=subprocess.STDOUT, env=stage_env)
            state["completed"].append(name)
            state["last_completed"] = time.time()
            write(queue / "status.json", state)
        state.update(status="complete", finished=time.time(), stage=None, command=None)
        write(queue / "status.json", state)
    except BaseException as error:
        state.update(status="failed", failed=time.time(), error=repr(error))
        write(queue / "status.json", state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--queue-root", type=Path,
                        default=Path("outputs/queues/qwen3-4b--llama3.2-1b"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true",
                        help="Resume a failed queue and skip stages with complete artifacts")
    args = parser.parse_args()
    devices = args.gpus.split(",")
    if len(devices) != 2 or len(set(devices)) != 2 or not all(x.isdigit() for x in devices):
        parser.error("--gpus requires two distinct numeric GPU indices")
    if args.worker:
        worker(args)
        return
    if args.queue_root.exists() and not args.resume:
        parser.error(f"queue output already exists: {args.queue_root}")
    if args.resume:
        status = args.queue_root / "status.json"
        if not status.is_file() or json.loads(status.read_text()).get("status") not in {"failed", "interrupted"}:
            parser.error("--resume requires an existing failed or interrupted queue")
    args.queue_root.mkdir(parents=True, exist_ok=args.resume)
    command = [sys.executable, "-u", "-m", "recipe.train_heterogeneous_pair",
               "--worker", "--gpus", args.gpus, "--queue-root", str(args.queue_root.resolve())]
    if args.resume:
        command.append("--resume")
    log = (args.queue_root / "queue.log").open("a" if args.resume else "w")
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, close_fds=True)
    log.close()
    write(args.queue_root / "launch.json", {
        "pid": process.pid,
        "command": command,
        "gpus": args.gpus,
        "launched": datetime.now().astimezone().isoformat(),
    })
    print(json.dumps({"pid": process.pid, "queue": str(args.queue_root),
                      "log": str(args.queue_root / "queue.log")}, indent=2))


if __name__ == "__main__":
    main()
