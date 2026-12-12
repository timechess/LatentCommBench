from dataclasses import dataclass
from pathlib import Path
import json

from latentcommbench.core.types import Task


@dataclass
class Example:
    """Separate model-visible inputs from evaluator/trainer-only supervision.
    
    Attributes:
        task (Task): Public question and role-scoped contexts passed to the manager.
        target (dict): Reference answers or code-test identifiers. Never sent to agents.
        metadata (dict): Benchmark, split, subject, source/paper IDs and provenance.
    
    Training receives Examples because it needs targets; inference receives Tasks."""
    task: Task
    target: dict
    metadata: dict


def read(path, *, senders=("sender",)):
    """Yield Examples from normalized JSONL and distribute private documents.
    
    Args:
        path (str | Path): JSONL with id, inputs, target and metadata per row.
        senders (tuple): Roles receiving consecutive document partitions in their original order.
            The default gives all documents to one sender.
    
    Yields:
        result (Example): A fresh row whose input documents become contexts keyed by role.
            Receiver contexts start empty; pre-existing contexts are preserved when
            no documents field is present. No tokenizer or model is loaded."""
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            inputs = row["inputs"]
            documents = inputs.pop("documents", None)
            if documents is not None:
                inputs["contexts"] = {
                    name: documents[len(documents) * i // len(senders):
                                    len(documents) * (i + 1) // len(senders)]
                    for i, name in enumerate(senders)
                }
                inputs["contexts"]["receiver"] = []
            yield Example(Task(row["id"], inputs), row["target"], row["metadata"])


def write(path, rows, sources, *, split, excluded=()):
    """Atomically write normalized examples and their provenance manifest.
    
    Args:
        path (str | Path): Output JSONL path.
        rows (Iterable[dict]): Mutable normalized row dictionaries. IDs are prefixed with split and
            metadata.split is assigned in place.
        sources (dict | list): JSON-serializable source revisions or file provenance.
        split (str): Logical split label, such as train, validation or test.
        excluded (Iterable): Optional exclusion records for the sidecar manifest.
    
    Returns:
        result (int): Number of written examples.
    
    Raises:
        ValueError: Prefixed example IDs are not unique.
    
    Writes a sibling .manifest.json containing the IDs, count and sources. This
    helper records provenance; it does not itself check train/test overlap."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = []
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as f:
        for row in rows:
            row["id"] = f"{split}/{row['id']}"
            row["metadata"]["split"] = split
            ids.append(row["id"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate example IDs in {path}")
    temporary.replace(path)
    manifest = dict(
        split=split,
        count=len(ids),
        ids=ids,
        preprocess_version=1,
        protocol="shared-question or private-evidence",
        sources=sources,
        excluded=list(excluded),
    )
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return len(ids)
