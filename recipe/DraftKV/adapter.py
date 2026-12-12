"""Lossless adapters between official Draft-KV artifacts and project loaders."""
import json
from pathlib import Path


def export_reconstruction_replay(directory):
    """Expose official Stage-1 train/gate rows to the project Stage-3 loader."""
    directory = Path(directory)
    manifest = json.loads((directory / "data_manifest.json").read_text())
    lengths = manifest["lengths"]
    rows = [json.loads(line) for line in (directory / "reconstruction_records.jsonl").open()]
    for split, official_split in (("train", "train"), ("validation", "gate_val")):
        output = []
        for row in rows:
            if row["split"] != official_split:
                continue
            output.append({
                "id": row["example_id"],
                "inputs": {
                    "messages": row["source_messages"][:-1],
                    "question": row["natural_message"],
                    "benchmark": "openhermes",
                },
                "target": {"response": row["message"]},
                "metadata": {
                    "benchmark": "openhermes",
                    "split": split,
                    "source_id": row["example_id"],
                    "dataset_index": row["dataset_index"],
                    "message": row["message"],
                    "draftkv_record": row,
                    "draftkv_lengths": lengths,
                },
            })
        path = directory / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output))

