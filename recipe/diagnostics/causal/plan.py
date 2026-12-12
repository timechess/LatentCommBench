"""Fixed question sets, length-sorted batches and the shared donor permutation."""
import random

from latentcommbench.data import read

SIZES = {'arc': 256, 'math500': 128, 'mmlu-redux': 128}


def select(seed=42, sizes=SIZES):
    """Seeded subsets per dataset; ids are saved by the caller in run.json."""
    return {name: random.Random(f'{seed}:{name}').sample(list(read(f'data/eval/{name}/test.jsonl')), n)
            for name, n in sizes.items()}


def prompt_length(manager, example):
    """Method-independent length proxy: receiver prompt tokens, so one permutation serves all methods."""
    agent = manager.agents['receiver']
    return len(agent.tokenizer.encode(agent.render(manager.prompt(example.task, 'receiver')),
                                      add_special_tokens=False))


def order(manager, examples):
    return sorted(examples, key=lambda ex: (prompt_length(manager, ex), ex.task.id))


def batches(ordered, size):
    """Consecutive chunks of the sorted order; an even size keeps adjacent pairs inside a batch."""
    if size < 6 or size % 2:
        raise ValueError('Batch size must be even and at least 6 (K=5 donors in experiment B)')
    groups = [ordered[i:i + size] for i in range(0, len(ordered), size)]
    if len(groups[-1]) < 6:
        raise ValueError('Tail batch is too small for 5 distinct donors; change the sample count or batch size')
    return groups


def donor_map(ordered):
    """id -> donor id. Adjacent pairs (0,1),(2,3)...; an odd count closes the last three into a 3-cycle."""
    n = len(ordered)
    if n < 2:
        raise ValueError('Swap needs at least two questions')
    ids = [ex.task.id for ex in ordered]
    out = {}
    for i in range(0, n - n % 2, 2):
        out[ids[i]], out[ids[i + 1]] = ids[i + 1], ids[i]
    if n % 2:
        a, b, c = ids[-3:]
        out[a], out[b], out[c] = b, c, a
    assert all(k != v for k, v in out.items())
    return out


def donor_rows(group, donors):
    """Donor row index inside the batch; fails if a donor falls outside it."""
    index = {ex.task.id: i for i, ex in enumerate(group)}
    try:
        return [index[donors[ex.task.id]] for ex in group]
    except KeyError as error:
        raise ValueError(f'Donor of a batch member lies in another batch: {error}') from None


def shifted_rows(size, k=5):
    """K distinct donor rows per row (cyclic offsets 1..k) for the injection statistics."""
    return [[(i + s) % size for i in range(size)] for s in range(1, k + 1)]
