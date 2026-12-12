"""Adapt the project's ARC-E/ARC-C bundle to the official Draft-KV Stage-3 protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from recipe.DraftKV.official.scripts.draft_kv_common import prepare_tokenizer
from recipe.DraftKV.official.train.draft_kv_mc_training_data import (
    PROTOCOL,
    make_no_fixed_point_mapping,
    record_sha256,
    receiver_prompt_token_ids,
    sha256_file,
    validate_draft_row,
    validate_normalized_row,
    write_json_atomic,
    write_jsonl_atomic,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _input_sha256(inputs: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def _cached_prompt_ids(tokenizer: Any, prompt: str) -> list[int]:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    kwargs.update(getattr(tokenizer, "_draftkv_chat_template_kwargs", {}))
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)
    return [int(value) for value in tokenizer.encode(text, add_special_tokens=False)]


def _validate_prompt_meaning(prompt: str, record: dict[str, Any]) -> None:
    """Require the task content and reasoning/answer contract, not exact wording."""
    if record["question"].strip() not in prompt:
        raise RuntimeError(f"draft prompt omits the question for {record['example_id']}")
    for index, choice in enumerate(record["choices"]):
        if f"{chr(ord('A') + index)}. {choice}" not in prompt:
            raise RuntimeError(f"draft prompt omits an option for {record['example_id']}")
    lowered = prompt.lower()
    if "reason" not in lowered and "step by step" not in lowered:
        raise RuntimeError(f"draft prompt omits the reasoning instruction for {record['example_id']}")
    if "correct answer" not in lowered:
        raise RuntimeError(f"draft prompt omits the answer-format instruction for {record['example_id']}")


def prepare(
    *,
    source: Path,
    draft_cache: Path,
    output: Path,
    receiver: Path,
    sharer: Path,
    layer_mapping: dict[int, int],
    max_receiver_length: int,
    max_sharer_length: int,
    derangement_seed: int,
) -> dict[str, Any]:
    receiver = receiver.resolve()
    sharer = sharer.resolve()
    source = source.resolve()
    draft_cache = draft_cache.resolve()
    output = output.resolve()
    for path in (receiver / "config.json", sharer / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)

    receiver_tokenizer = prepare_tokenizer(str(receiver), padding_side="left")
    sharer_tokenizer = prepare_tokenizer(str(sharer), padding_side="left")
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    drafts_by_id: dict[str, dict[str, Any]] = {}
    source_hashes: dict[str, str] = {}
    draft_hashes: dict[str, str] = {}
    for project_split, task_split in (("train", "train"), ("validation", "calibration")):
        source_path = source / f"{project_split}.jsonl"
        draft_path = draft_cache / f"{project_split}.jsonl"
        if not source_path.is_file() or not draft_path.is_file():
            raise FileNotFoundError(source_path if not source_path.is_file() else draft_path)
        source_hashes[project_split] = sha256_file(source_path)
        draft_hashes[project_split] = sha256_file(draft_path)
        source_rows = _read_jsonl(source_path)
        cached = {str(row["id"]): row for row in _read_jsonl(draft_path)}
        if len(cached) != len(_read_jsonl(draft_path)):
            raise RuntimeError(f"duplicate draft IDs in {draft_path}")
        normalized: list[dict[str, Any]] = []
        for row in source_rows:
            metadata = row["metadata"]
            choices = [str(value) for value in row["inputs"]["choices"].values()]
            answer_index = list(row["inputs"]["choices"]).index(row["target"]["answer"])
            dataset = "arc-e" if metadata["arc_subset"] == "ARC-Easy" else "arc-c"
            record = {
                "example_id": str(row["id"]),
                "dataset": dataset,
                "subject": str(metadata["arc_subset"]),
                "split": str(metadata["source_split"]),
                "source_split": str(metadata["source_split"]),
                "source_id": str(metadata["source_id"]),
                "source_index": -1,
                "question": str(row["inputs"]["question"]),
                "choices": choices,
                "answer_index": answer_index,
                "answer_label": chr(ord("A") + answer_index),
                "task_split": task_split,
            }
            record["record_sha256"] = record_sha256(record)
            if record["record_sha256"] != str(metadata["record_sha256"]):
                raise RuntimeError(f"record content hash changed for {row['id']}")
            validate_normalized_row(record)
            receiver_length = len(receiver_prompt_token_ids(receiver_tokenizer, record))
            if receiver_length > max_receiver_length:
                raise RuntimeError(f"Receiver sequence exceeds max length for {row['id']}")
            record["receiver_prompt_tokens"] = receiver_length
            try:
                cached_row = cached.pop(str(row["id"]))
            except KeyError as error:
                raise RuntimeError(f"missing Sharer draft for {row['id']}") from error
            if str(cached_row.get("input_sha256")) != _input_sha256(row["inputs"]):
                raise RuntimeError(f"draft input hash differs for {row['id']}")
            prompt_text = str(cached_row.get("prompt", ""))
            _validate_prompt_meaning(prompt_text, record)
            expected_prompt = _cached_prompt_ids(sharer_tokenizer, prompt_text)
            observed_prompt = [int(value) for value in cached_row["prompt_ids"]]
            if observed_prompt != expected_prompt:
                raise RuntimeError(f"draft prompt tokens do not match its stored prompt for {row['id']}")
            record["sharer_prompt_tokens"] = len(observed_prompt)
            official_draft = {
                "example_id": str(row["id"]),
                "dataset": dataset,
                "task_split": task_split,
                "record_sha256": record["record_sha256"],
                "prompt_token_ids": observed_prompt,
                "draft_token_ids": [int(value) for value in cached_row["draft_ids"]],
                "terminated_eos": bool(cached_row["terminated"]),
                "response": str(cached_row["text"]),
            }
            validate_draft_row(official_draft, record, sharer_tokenizer)
            if len(observed_prompt) + len(official_draft["draft_token_ids"]) > max_sharer_length:
                raise RuntimeError(f"Sharer sequence exceeds max length for {row['id']}")
            normalized.append(record)
            drafts_by_id[str(row["id"])] = official_draft
        if cached:
            raise RuntimeError(f"draft cache has {len(cached)} rows absent from {source_path}")
        records_by_split[task_split] = sorted(normalized, key=lambda item: item["example_id"])

    split_ids = {key: [row["example_id"] for row in records_by_split[key]] for key in ("train", "calibration")}
    if min(map(len, split_ids.values())) < 2:
        raise RuntimeError("Stage-3 train/calibration split is too small")
    records = records_by_split["train"] + records_by_split["calibration"]
    drafts = [drafts_by_id[row["example_id"]] for row in records]
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "mc_records.jsonl"
    drafts_path = output / "sharer_drafts.jsonl"
    write_jsonl_atomic(records_path, records)
    write_jsonl_atomic(drafts_path, drafts)
    manifest = {
        "protocol": PROTOCOL,
        "command_config": {
            "receiver": str(receiver),
            "sharer": str(sharer),
            "layer_mapping": {str(k): int(v) for k, v in layer_mapping.items()},
            "derangement_seed": int(derangement_seed),
            "source_datasets": ["arc-e", "arc-c"],
            "source_splits": ["train", "validation"],
        },
        "receiver": str(receiver),
        "sharer": str(sharer),
        "layer_mapping": {str(k): int(v) for k, v in layer_mapping.items()},
        "records_file": records_path.name,
        "records_sha256": sha256_file(records_path),
        "draft_cache_file": drafts_path.name,
        "counts": {key: len(value) for key, value in split_ids.items()},
        "split_ids": split_ids,
        "train_derangement": make_no_fixed_point_mapping(split_ids["train"], seed=derangement_seed),
        "calibration_derangement": make_no_fixed_point_mapping(split_ids["calibration"], seed=derangement_seed + 1),
        "lengths": {
            "max_receiver_length": int(max_receiver_length),
            "max_sharer_length": int(max_sharer_length),
        },
        "source_registration": {
            "data": str(source),
            "draft_cache": str(draft_cache),
            "data_sha256": source_hashes,
            "draft_sha256": draft_hashes,
        },
        "test_policy": "ARC test rows are absent and reserved for final evaluation.",
        "mmlu_redux_policy": "MMLU-Redux is not used for Stage-3 training.",
    }
    manifest_path = output / "data_manifest.json"
    write_json_atomic(manifest_path, manifest)
    result = {
        "protocol": PROTOCOL,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "records": str(records_path),
        "records_sha256": sha256_file(records_path),
        "draft_cache": str(drafts_path),
        "draft_cache_sha256": sha256_file(drafts_path),
        "counts": manifest["counts"],
        "truncated_draft_count": sum(not row["terminated_eos"] for row in drafts),
        "truncated_example_ids": [row["example_id"] for row in drafts if not row["terminated_eos"]],
    }
    write_json_atomic(output / "prepare_result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--draft-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receiver", type=Path, required=True)
    parser.add_argument("--sharer", type=Path, required=True)
    parser.add_argument("--layer-mapping", required=True, help="receiver:sharer pairs")
    parser.add_argument("--max-receiver-length", type=int, default=1280)
    parser.add_argument("--max-sharer-length", type=int, default=1792)
    parser.add_argument("--derangement-seed", type=int, default=71031)
    args = parser.parse_args()
    mapping = {int(a): int(b) for a, b in (item.split(":") for item in args.layer_mapping.split(","))}
    result = prepare(source=args.source, draft_cache=args.draft_cache, output=args.output,
                     receiver=args.receiver, sharer=args.sharer, layer_mapping=mapping,
                     max_receiver_length=args.max_receiver_length,
                     max_sharer_length=args.max_sharer_length,
                     derangement_seed=args.derangement_seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
