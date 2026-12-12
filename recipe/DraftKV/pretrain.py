"""Run upstream Draft-KV Stage 1 and Stage 2, then export native eval checkpoints.

Orchestration is adapted from vendor/DraftKV/script/draft_kv/run_three_stage_training.sh.
The data, model, training, and evaluation commands are copied under
recipe.DraftKV.official and only have their Python import paths changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from latentcommbench.config import load_config, save_config

from .checkpoint import import_checkpoint
from .adapter import export_reconstruction_replay


ROOT = Path(__file__).resolve().parents[2]
MODULE = "recipe.DraftKV.official.scripts."


def complete(root: Path, *names: str) -> bool:
    return all((root / name).is_file() for name in names)


def decision(path: Path) -> str:
    return str(json.loads(path.read_text())["decision"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_first_json_records(source: Path, destination: Path, count: int) -> None:
    """Materialize the fixed upstream 500k source without loading the full JSON array."""
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    decoder = json.JSONDecoder()
    with source.open() as stream, temporary.open("w") as output:
        buffer, position, written, eof = "", 0, 0, False
        output.write("[")
        while written < count:
            while True:
                while position < len(buffer) and (buffer[position].isspace() or buffer[position] in "[,\n"):
                    position += 1
                try:
                    record, end = decoder.raw_decode(buffer, position)
                    position = end
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise RuntimeError(f"OpenHermes contains fewer than {count} records")
                    buffer = buffer[position:] + stream.read(8 * 1024 * 1024)
                    position = 0
                    eof = len(buffer) == 0 or stream.tell() == source.stat().st_size
            if written:
                output.write(",")
            json.dump(record, output, ensure_ascii=False, separators=(",", ":"))
            written += 1
            if position > 16 * 1024 * 1024:
                buffer, position = buffer[position:], 0
        output.write("]\n")
    temporary.replace(destination)


def run(module: str, arguments: list[str], log: Path, env: dict[str, str], *, check: bool = True) -> int:
    command = [sys.executable, "-u", "-m", MODULE + module, *map(str, arguments)]
    log.parent.mkdir(parents=True, exist_ok=True)
    print("+", " ".join(command), flush=True)
    with log.open("a") as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
            output.flush()
        status = process.wait()
    if check and status:
        raise subprocess.CalledProcessError(status, command)
    return status


def mapping_lists(text: str) -> tuple[list[int], list[int]]:
    pairs = [tuple(map(int, item.split(":"))) for item in text.split(",")]
    if not pairs or len({target for target, _ in pairs}) != len(pairs):
        raise ValueError("layer_mapping must contain unique receiver:sharer pairs")
    return [source for _, source in pairs], [target for target, _ in pairs]


def candidate_ready(root: Path) -> bool:
    try:
        manifest = json.loads((root / "data_manifest.json").read_text())
        expected = [str(value) for split in ("train", "gate_val", "reserve_test")
                    for value in manifest["split_ids"][split]]
        # Iterate physical JSONL lines. str.splitlines() also splits on Unicode
        # separators such as U+0085 that may legally occur inside response text.
        with (root / manifest["records_file"]).open(encoding="utf-8") as handle:
            records = [json.loads(line)["example_id"] for line in handle if line.strip()]
        with (root / manifest["draft_cache_file"]).open(encoding="utf-8") as handle:
            drafts = [json.loads(line)["example_id"] for line in handle if line.strip()]
        return records == expected and set(drafts) == set(expected)
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return False


def export_native(config: dict, stage2_train: Path, stage1_data: Path) -> None:
    source_layers, target_layers = mapping_lists(config["models"]["layer_mapping"])
    native_config = {
        "recipe": "recipe.DraftKV.recipe:Recipe",
        "agents": {
            "sender": {"model": config["models"]["sharer"]},
            "receiver": {"model": config["models"]["receiver"]},
        },
        "options": {"source_layers": source_layers, "target_layers": target_layers},
    }
    exports = {}
    for name in ("last", "best"):
        source = stage2_train / f"{name}.pt"
        if not source.is_file():
            continue
        destination = stage2_train / f"native-{name}.pt"
        provenance = import_checkpoint(source, native_config, destination)
        exports[name] = {"official": str(source.resolve()), "native": str(destination.resolve()),
                         "sha256": sha256(source), "provenance": provenance}
    save_config(stage2_train / "native-config.yaml", native_config)
    (stage2_train / "artifacts.json").write_text(json.dumps({
        "protocol": "draftkv-official-stage2-with-native-exports",
        "stage1_reconstruction_data": str(stage1_data.resolve()),
        "stage3_initial_checkpoint": exports["last"]["official"],
        "eval_checkpoint": exports["last"]["native"],
        "checkpoints": exports,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("pretrain.yaml"))
    parser.add_argument("--gpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-stage1-gate-no-go", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    root = (args.output or Path(config["output"]["root"])).resolve()
    gpu = args.gpu or str(config["runtime"]["gpu"])
    device = str(config["runtime"]["device"])
    sharer = str((ROOT / config["models"]["sharer"]).resolve())
    receiver = str((ROOT / config["models"]["receiver"]).resolve())
    source = (ROOT / config["data"]["openhermes_source"]).resolve()
    data_path = (ROOT / config["data"]["openhermes"]).resolve()
    data = str(data_path)
    mapping = str(config["models"]["layer_mapping"])
    for required in (Path(sharer) / "config.json", Path(receiver) / "config.json", source):
        if not required.is_file():
            raise FileNotFoundError(required)
    source_layers, target_layers = mapping_lists(mapping)
    depths = [json.loads((Path(path) / "config.json").read_text())["num_hidden_layers"]
              for path in (sharer, receiver)]
    if any(layer < 0 or layer >= depths[0] for layer in source_layers) or any(
            layer < 0 or layer >= depths[1] for layer in target_layers):
        raise ValueError("layer_mapping lies outside model depth")
    plan = {"sharer": sharer, "receiver": receiver, "layer_mapping": mapping,
            "openhermes_source": str(source), "openhermes": data, "output": str(root),
            "stage1": config["stage1"], "stage2": config["stage2"]}
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    ensure_first_json_records(source, data_path, 500000)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "run_manifest.json"
    if manifest.exists():
        existing_plan = json.loads(manifest.read_text())
        # GPU placement is operational and may change when a run is resumed.
        existing_plan.pop("gpu", None)
        if existing_plan != plan:
            raise RuntimeError(f"Existing run manifest differs: {manifest}")
    manifest.write_text(json.dumps(plan, indent=2) + "\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false")
    env["DRAFTKV_CHAT_TEMPLATE_KWARGS"] = json.dumps({
        receiver: config["models"].get("receiver_chat_template_kwargs", {}),
        sharer: config["models"].get("sharer_chat_template_kwargs", {}),
    })
    logs = root / "logs"
    s1 = config["stage1"]
    s1_root = root / "stage1_reconstruction"
    s1_data, overfit_train = s1_root / "data", s1_root / "overfit_train"
    overfit_eval, pilot_train = s1_root / "overfit_eval", s1_root / "pilot_train"
    gate_eval = s1_root / "gate_eval"
    if not complete(s1_data, "data_manifest.json", "reconstruction_records.jsonl", "prepare_result.json"):
        run("prepare_draft_kv_openhermes_reconstruction", [
            "--data", data, "--receiver", receiver, "--sharer", sharer,
            "--layer-mapping", mapping, "--output-dir", s1_data,
            "--reconstruction-mode", "longrun", "--seed", s1["seed"],
            "--derangement-seed", s1["derangement_seed"],
            "--train-examples", s1["train_examples"], "--gate-examples", s1["gate_examples"],
            "--reserve-examples", s1["reserve_examples"], "--overfit-examples", s1["overfit_examples"],
        ], logs / "stage1_prepare.log", env)
    # Stage 1/2 never consume these adapters. They expose the exact official
    # records to this project's Stage-3 replay loader without changing content.
    export_reconstruction_replay(s1_data)
    if not complete(overfit_train, "last.pt", "best.pt", "train_history.json", "train_result.json"):
        run("train_draft_kv_openhermes_reconstruction", [
            "--data-dir", s1_data, "--output-dir", overfit_train, "--mode", "overfit",
            "--max-updates", s1["overfit_updates"], "--projector-lr", s1["projector_lr"],
            "--gate-lr", s1["gate_lr"], "--microbatch", s1["overfit_microbatch"],
            "--grad-accum", s1["overfit_grad_accum"], "--eval-batch-size", s1["overfit_eval_batch_size"],
            "--eval-every", 50, "--log-every", 10, "--seed", s1["seed"], "--device", device,
        ], logs / "stage1_overfit_train.log", env)
    if not complete(overfit_eval, "eval_result.json", "eval_manifest.json",
                    "per_example_nll.jsonl", "per_example_generation.jsonl"):
        run("eval_draft_kv_openhermes_reconstruction", [
            "--data-dir", s1_data, "--checkpoint", overfit_train / "last.pt",
            "--output-dir", overfit_eval, "--split", "overfit", "--batch-size", 16,
            "--generation-examples", 32, "--seed", s1["seed"], "--device", device,
        ], logs / "stage1_overfit_eval.log", env)
    if decision(overfit_eval / "eval_result.json") != "GO":
        raise RuntimeError("Stage-1 Overfit gate is not GO; official protocol forbids pilot training")
    if not complete(pilot_train, "last.pt", "best.pt", "train_history.json", "train_result.json"):
        resume = (["--resume-from", pilot_train / "last.pt"]
                  if (pilot_train / "last.pt").is_file() else [])
        run("train_draft_kv_openhermes_reconstruction", [
            "--data-dir", s1_data, "--output-dir", pilot_train, "--mode", "pilot",
            "--max-updates", s1["pilot_updates"], "--projector-lr", s1["projector_lr"],
            "--gate-lr", s1["gate_lr"], "--microbatch", s1["pilot_microbatch"],
            "--grad-accum", s1["pilot_grad_accum"], "--eval-batch-size", s1["pilot_eval_batch_size"],
            "--eval-every", 1000, "--log-every", 100, "--seed", s1["seed"],
            "--require-overfit-go", overfit_eval / "eval_result.json", "--device", device, *resume,
        ], logs / "stage1_pilot_train.log", env)
    if not complete(gate_eval, "eval_result.json", "eval_manifest.json",
                    "per_example_nll.jsonl", "per_example_generation.jsonl"):
        run("eval_draft_kv_openhermes_reconstruction", [
            "--data-dir", s1_data, "--checkpoint", pilot_train / "last.pt",
            "--output-dir", gate_eval, "--split", "gate_val", "--batch-size", 16,
            "--generation-examples", 64, "--seed", s1["seed"], "--device", device,
        ], logs / "stage1_gate_eval.log", env)
    gate = decision(gate_eval / "eval_result.json")
    if gate != "GO" and not args.allow_stage1_gate_no_go:
        raise RuntimeError(f"Stage-1 Gate-val is {gate}; official wrapper stops before Stage 2")
    s2 = config["stage2"]
    s2_root = root / "stage2_openhermes"
    candidate, eos, train = s2_root / "candidate", s2_root / "eos_pool", s2_root / "train"
    # A fully generated candidate cache remains valid even when the official
    # command intentionally exits before writing prepare_result.json because
    # some drafts did not reach EOS. The EOS-pool stage consumes this cache.
    if not candidate_ready(candidate):
        status = run("prepare_draft_kv_openhermes_stage2", [
            "--data", data, "--data-split", "train", "--receiver", receiver, "--sharer", sharer,
            "--exclude-stage1-manifest", s1_data / "data_manifest.json", "--output-dir", candidate,
            "--layer-mapping", mapping, "--train-examples", s2["train_examples"],
            "--gate-examples", s2["gate_examples"], "--reserve-examples", s2["reserve_examples"],
            "--min-gold-tokens", 16, "--max-gold-tokens", 256, "--max-receiver-length", 1024,
            "--max-receiver-text-length", 3072, "--max-sharer-prompt-tokens", 1536,
            "--max-sharer-length", 2048, "--draft-max-new-tokens", s2["draft_max_new_tokens"],
            "--draft-batch-size", s2["draft_batch_size"], "--seed", s2["seed"],
            "--derangement-seed", s2["candidate_derangement_seed"], "--device", device,
        ], logs / "stage2_candidate.log", env, check=False)
        if status and not candidate_ready(candidate):
            raise RuntimeError("Stage-2 candidate preparation failed before writing a complete cache")
    if not complete(eos, "data_manifest.json", "stage2_records.jsonl", "sharer_drafts.jsonl", "prepare_result.json"):
        run("prepare_draft_kv_openhermes_stage2_eos_pool", [
            "--candidate-dir", candidate, "--output-dir", eos,
            "--draft-batch-size", s2["draft_batch_size"],
            "--draft-max-new-tokens", s2["draft_max_new_tokens"],
            "--train-examples", s2["train_examples"], "--gate-examples", s2["gate_examples"],
            "--reserve-examples", s2["reserve_examples"],
            "--derangement-seed", s2["eos_derangement_seed"], "--device", device,
        ], logs / "stage2_eos_pool.log", env)
    stage1_checkpoint = pilot_train / "best.pt"
    if not complete(train, "last.pt", "best.pt", "train_history.json", "train_result.json"):
        run("train_draft_kv_openhermes_stage2", [
            "--data-dir", eos, "--stage1-data-dir", s1_data,
            "--stage1-checkpoint", stage1_checkpoint,
            "--expected-stage1-checkpoint-sha256", sha256(stage1_checkpoint),
            "--output-dir", train, "--max-updates", s2["max_updates"],
            "--microbatch", s2["microbatch"], "--grad-accum", s2["grad_accum"],
            "--eval-batch-size", s2["eval_batch_size"],
            "--reconstruction-replay-every", s2["reconstruction_replay_every"],
            "--projector-lr", s2["projector_lr"], "--gate-lr", s2["gate_lr"],
            "--eval-every", 250, "--log-every", 10,
            "--max-reconstruction-nll-increase", 0.10,
            "--min-reconstruction-gap-fraction", 0.90, "--seed", s2["seed"], "--device", device,
        ], logs / "stage2_train.log", env)
    export_native(config, train, s1_data)
    print(json.dumps({"status": "complete", "stage1_gate": gate,
                      "stage2_last": str((train / "last.pt").resolve()),
                      "native_eval": str((train / "native-last.pt").resolve())}, indent=2), flush=True)


if __name__ == "__main__":
    main()
