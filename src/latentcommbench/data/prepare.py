"""Normalize the pinned raw files. Run: python -m latentcommbench.data.prepare."""

import argparse
import gzip
import json
from pathlib import Path
import tarfile
import zipfile

import pyarrow.parquet as pq
from datasets import Dataset

from .common import write
from latentcommbench.core.prompts import ending


MATH = r"Solve the problem. End with the final numeric answer in \boxed{}."
CHOICE = "Choose one option. End with Answer: followed by its letter."
QA = "Give only the short answer. If the evidence does not answer the question, say Unanswerable."
CODE = "Return the complete Python function and any required imports in a Python code block."


def example(name, key, inputs, target, **metadata):
    return dict(
        id=f"{name}/{key}",
        inputs=inputs,
        target=target,
        metadata=dict(benchmark=name, **metadata),
    )


def math_rows(name, rows):
    for i, r in enumerate(rows):
        answer = (
            r["answer"].split("####")[-1].strip()
            if name == "gsm8k"
            else str(r["answer"])
        )
        yield example(
            name,
            r.get("unique_id", r.get("id", i)),
            dict(question=r.get("question", r.get("problem")), instruction=(
                r"Solve the problem. End with the final answer in \boxed{}."
                if name == "math500" else 'Solve the problem. ' + ending(name)
            )),
            dict(answer=answer, response=r.get("solution", r["answer"] if name == "gsm8k" else answer)),
        )


def choice_rows(name, rows, subject=None, excluded=None):
    for i, r in enumerate(rows):
        if name == "arc":
            choices = r["choices"]["text"]
            label = r["choices"]["label"].index(r["answerKey"])
        else:
            if r["error_type"] == "no_correct_answer":
                excluded.append(dict(id=f"{subject}/{i}", reason="no_correct_answer"))
                continue
            choices, label = r["choices"], r["answer"]
            if r["error_type"] == "wrong_groundtruth":
                label = r["correct_answer"]
                if label is None:
                    excluded.append(
                        dict(id=f"{subject}/{i}", reason="missing_corrected_answer")
                    )
                    continue
                label = ord(label) - 65 if str(label) in "ABCD" else int(float(label))
        yield example(
            name,
            f"{subject}/{i}" if subject else r["id"],
            dict(
                question=r["question"],
                choices={chr(65 + j): text for j, text in enumerate(choices)},
                instruction=ending(name),
            ),
            dict(answer=chr(65 + label)),
            subject=subject,
        )


def hotpot_rows(rows):
    for r in rows:
        documents = [
            dict(title=title, text=" ".join(s.strip() for s in sentences))
            for title, sentences in zip(
                r["context"]["title"], r["context"]["sentences"]
            )
        ]
        yield example(
            "hotpotqa",
            r["id"],
            dict(question=r["question"], documents=documents, instruction=QA),
            dict(answers=[r["answer"]]),
            question_type=r["type"],
        )


def musique_rows(rows):
    for r in rows:
        docs = [
            dict(id=p["idx"], title=p["title"], text=p["paragraph_text"])
            for p in r["paragraphs"]
        ]
        yield example(
            "musique",
            r["id"],
            dict(question=r["question"], documents=docs, instruction=QA),
            dict(answers=[r["answer"], *r["answer_aliases"]]),
            hops=len(r["question_decomposition"]),
        )


def qasper_rows(papers):
    for paper_id, paper in papers.items():
        documents = [dict(section="Abstract", text=paper["abstract"])] + [
            dict(section=s["section_name"], text="\n".join(s["paragraphs"]))
            for s in paper["full_text"]
        ]
        for qa in paper["qas"]:
            answers, types = [], []
            for annotation in qa["answers"]:
                a = annotation["answer"]
                if a["unanswerable"]:
                    answer, kind = "Unanswerable", "none"
                elif a["extractive_spans"]:
                    answer, kind = ", ".join(a["extractive_spans"]), "extractive"
                elif a["free_form_answer"]:
                    answer, kind = a["free_form_answer"], "abstractive"
                else:
                    answer, kind = ("Yes" if a["yes_no"] else "No"), "boolean"
                answers.append(answer)
                types.append(kind)
            yield example(
                "qasper",
                qa["question_id"],
                dict(question=qa["question"], documents=documents, instruction=QA),
                dict(answers=answers, answer_types=types),
                paper_id=paper_id,
            )


def code_rows(name, path):
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            yield example(
                name,
                r["task_id"],
                dict(question=r["prompt"], instruction=CODE),
                dict(
                    task_id=r["task_id"], source=str(path), entry_point=r["entry_point"]
                ),
            )


def prepare(root):
    raw, output = root / "raw", root / "eval"
    provenance = json.loads((raw / "sources.json").read_text())

    def save(name, split, rows, files, excluded=()):
        sources = [
            dict(
                path=str(p),
                **provenance.get(str(p.relative_to(raw)), {}),
            )
            for p in files
        ]
        count = write(
            output / name / f"{split}.jsonl",
            rows,
            sources,
            split=split,
            excluded=excluded,
        )
        print(f"{name}/{split}: {count}", flush=True)

    for name, split, file in [
        ("gsm8k", "test", "gsm8k/main/test-00000-of-00001.parquet"),
        ("gsm8k", "train", "gsm8k/main/train-00000-of-00001.parquet"),
        ("math500", "test", "math500/test.jsonl"),
    ]:
        path = raw / file
        rows = (
            map(json.loads, path.read_text().splitlines())
            if path.suffix == ".jsonl"
            else pq.read_table(path).to_pylist()
        )
        save(name, split, math_rows(name, rows), [path])
    path = raw / "arc/ARC-Challenge/test-00000-of-00001.parquet"
    save("arc", "test", choice_rows("arc", pq.read_table(path).to_pylist()), [path])
    files = sorted((raw / "mmlu-redux").glob("*/*.arrow"))
    excluded = []
    save(
        "mmlu-redux",
        "test",
        (
            row
            for p in files
            for row in choice_rows(
                "mmlu-redux", Dataset.from_file(str(p)), p.parent.name, excluded
            )
        ),
        files,
        excluded,
    )
    path = raw / "hotpotqa/distractor/validation-00000-of-00001.parquet"
    save("hotpotqa", "test", hotpot_rows(pq.read_table(path).to_pylist()), [path])
    path = raw / "qasper-train-dev-v0.3.tgz"
    with tarfile.open(path) as archive:
        for split, member in [
            ("test", "qasper-dev-v0.3.json"),
            ("train", "qasper-train-v0.3.json"),
        ]:
            save(
                "qasper",
                split,
                qasper_rows(json.load(archive.extractfile(member))),
                [path],
            )
    path = raw / "musique_v1.0.zip"
    with zipfile.ZipFile(path) as archive:
        member = next(
            n
            for n in archive.namelist()
            if n.endswith("/musique_ans_v1.0_dev.jsonl")
            or n == "musique_ans_v1.0_dev.jsonl"
        )
        with archive.open(member) as f:
            save("musique", "test", musique_rows(map(json.loads, f)), [path])
    for name, file in [
        ("humaneval", "HumanEvalPlus-v0.1.10.jsonl.gz"),
        ("mbpp", "MbppPlus-v0.2.0.jsonl.gz"),
    ]:
        save(name, "test", code_rows(name, raw / file), [raw / file])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    prepare(parser.parse_args().root)
