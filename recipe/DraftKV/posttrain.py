"""Run the official Draft-KV Stage-3 task-alignment protocol on shared ARC data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from latentcommbench.config import load_config

from recipe.DraftKV.checkpoint import import_checkpoint
from recipe.DraftKV.prepare_stage3 import prepare


ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(config: dict) -> dict[int, int]:
    return dict(zip(config["options"]["target_layers"], config["options"]["source_layers"]))


def _native_config(config: dict) -> dict:
    return {
        "recipe": config["recipe"],
        "agents": {
            "sender": {"model": config["agents"]["sender"]["model"]},
            "receiver": {"model": config["agents"]["receiver"]["model"]},
        },
        "options": {
            "source_layers": list(config["options"]["source_layers"]),
            "target_layers": list(config["options"]["target_layers"]),
        },
    }


def _export(train: Path, config: dict) -> dict:
    exports = {}
    native_config = _native_config(config)
    for name in ("last", "best"):
        official = train / f"{name}.pt"
        if not official.is_file():
            continue
        native = train / f"{name}.ckpt"
        provenance = import_checkpoint(official, native_config, native)
        exports[name] = {
            "official": str(official.resolve()),
            "official_sha256": _sha256(official),
            "native": str(native.resolve()),
            "native_sha256": _sha256(native),
            "provenance": provenance,
        }
    if "last" not in exports:
        raise RuntimeError("Stage 3 completed without last.pt")
    selected = "best" if "best" in exports else "last"
    result = {
        "protocol": "draftkv-official-stage3-native-exports",
        "selection_policy": "best when reconstruction-eligible; otherwise last",
        "selected": selected,
        "eval_checkpoint": exports[selected]["native"],
        "checkpoints": exports,
    }
    (train / "artifacts.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("posttrain.yaml"))
    parser.add_argument("--gpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reconstruction-data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    output = (args.output or Path(config["output"]["root"])).resolve()
    checkpoint = (args.checkpoint or Path(config["initial_checkpoint"])).resolve()
    gpu = args.gpu or str(config["runtime"]["gpu"])
    receiver = (ROOT / config["agents"]["receiver"]["model"]).resolve()
    sharer = (ROOT / config["agents"]["sender"]["model"]).resolve()
    template_environment = json.dumps({
        str(receiver): config["agents"]["receiver"].get("options", {}).get("chat_template_kwargs", {}),
        str(sharer): config["agents"]["sender"].get("options", {}).get("chat_template_kwargs", {}),
    })
    os.environ["DRAFTKV_CHAT_TEMPLATE_KWARGS"] = template_environment
    source = (ROOT / config["shared_data"]).resolve()
    drafts = (ROOT / config["options"]["draft_cache"]).resolve()
    replay = (args.reconstruction_data or ROOT / config["reconstruction_data"]).resolve()
    data = output / "data"
    train = output / "train"
    settings = config["training"]
    plan = {
        "protocol": "draftkv-official-stage3-shared",
        "checkpoint": str(checkpoint),
        "source": str(source),
        "draft_cache": str(drafts),
        "reconstruction_data": str(replay),
        "receiver": str(receiver),
        "sharer": str(sharer),
        "layer_mapping": {str(k): v for k, v in _mapping(config).items()},
        "gpu": str(gpu),
        "training": settings,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    for required in (checkpoint, replay / "data_manifest.json", replay / "reconstruction_records.jsonl"):
        if not required.is_file():
            raise FileNotFoundError(required)
    if checkpoint.name != "last.pt":
        raise ValueError("Official Stage 3 must initialize from the Stage-2 last.pt")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "run_manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != plan:
        raise RuntimeError(f"existing run manifest differs: {manifest}")
    manifest.write_text(json.dumps(plan, indent=2) + "\n")
    prepare(source=source, draft_cache=drafts, output=data, receiver=receiver, sharer=sharer,
            layer_mapping=_mapping(config),
            max_receiver_length=int(settings["max_receiver_length"]),
            max_sharer_length=int(settings["max_sharer_length"]),
            derangement_seed=int(settings["derangement_seed"]))
    if not (train / "train_result.json").is_file():
        if any((train / name).exists() for name in ("last.pt", "best.pt", "train_history.json")):
            raise RuntimeError(f"incomplete Stage-3 output exists; move or remove it before retrying: {train}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                   TOKENIZERS_PARALLELISM="false")
        command = [
            sys.executable, "-u", "-m", "recipe.DraftKV.official.scripts.train_stage3",
            "--data-dir", str(data),
            "--reconstruction-data-dir", str(replay),
            "--initial-stage2-checkpoint", str(checkpoint),
            "--output-dir", str(train),
            "--max-mc-updates", str(settings["max_mc_updates"]),
            "--mc-updates-per-replay", str(settings["mc_updates_per_replay"]),
            "--microbatch", str(settings["microbatch"]),
            "--grad-accum", str(settings["grad_accum"]),
            "--eval-batch-size", str(settings["eval_batch_size"]),
            "--projector-lr", str(settings["projector_lr"]),
            "--gate-lr", str(settings["gate_lr"]),
            "--protection-weight", str(settings["protection_weight"]),
            "--protection-tolerance", str(settings["protection_tolerance"]),
            "--eval-every-mc-updates", str(settings["eval_every_mc_updates"]),
            "--log-every-mc-updates", str(settings["log_every_mc_updates"]),
            "--max-reconstruction-nll-increase", str(settings["max_reconstruction_nll_increase"]),
            "--min-reconstruction-gap-fraction", str(settings["min_reconstruction_gap_fraction"]),
            "--seed", str(settings["seed"]),
            "--device", str(config["runtime"]["device"]),
        ]
        print("+", " ".join(command), flush=True)
        log = output / "stage3.log"
        with log.open("a") as handle:
            subprocess.run(command, cwd=ROOT, env=env, check=True, stdout=handle,
                           stderr=subprocess.STDOUT, text=True)
    result = _export(train, config)
    print(json.dumps({"status": "complete", **result}, indent=2), flush=True)


if __name__ == "__main__":
    main()
