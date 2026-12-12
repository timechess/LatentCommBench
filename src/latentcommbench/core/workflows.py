"""Stable per-example sampling, independent of evaluation batch boundaries."""

import zlib


def sampling_seeds(task, seed, name, round_index=0):
    tasks = task if isinstance(task, list) else [task]
    return [zlib.crc32(f'{seed}:{item.id}:{name}:{round_index}'.encode()) for item in tasks]
