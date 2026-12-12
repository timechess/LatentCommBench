"""Per-position relative hidden L2 and cosine distance, averaged across samples."""
from collections import defaultdict
import math


def normalize(records, summary):
    grouped = defaultdict(list)
    for row in records:
        grouped[row['id']].append(row)
    if not grouped:
        raise ValueError('No hidden-state records')
    for key, rows in grouped.items():
        if sorted(r['step'] for r in rows) != list(range(1, 121)):
            raise ValueError(f'{key}: expected exactly 120 distinct steps')
        for row in rows:
            norm = row['reference_hidden_norm']
            batch_norm = row['batch_hidden_norm']
            if not all(math.isfinite(v) and v > 0 for v in (norm, batch_norm)):
                raise ValueError(f'{key} step {row["step"]}: invalid hidden norm')
            cosine = row['hidden_cosine_similarity']
            if not math.isfinite(cosine) or not -1 <= cosine <= 1:
                raise ValueError('Invalid cosine similarity')
            row.pop('sample_mean_reference_hidden_norm', None)
            row['normalized_hidden_l2'] = row['hidden_l2'] / norm
            row['hidden_cosine_distance'] = 1 - cosine
    curves = {metric: [math.fsum(r[metric] for r in records if r['step'] == t) / len(grouped)
                       for t in range(1, 121)]
              for metric in ('normalized_hidden_l2', 'hidden_cosine_distance')}
    # Rebuild the summary rather than leaving superseded measures beside new ones.
    keep = ('method', 'batches', 'selected_layer', 'hidden_definition', 'grouping',
            'parallel_workers', 'wall_seconds')
    retained = {key: summary[key] for key in keep if key in summary}
    summary.clear()
    summary.update(retained, samples=len(grouped), latent_steps=120,
        normalization='For each sample and step: ||h(batch=8)-h(batch=1)||_2 / ||h(batch=1)||_2. '
                      'Average equally across samples at each step, then across 120 steps for the overall mean.',
        cosine_distance='1 - dot(h(batch=8), h(batch=1)) / (||h(batch=8)||_2 * ||h(batch=1)||_2); '
                        'cosine clamped to [-1,1] for floating-point roundoff. Not an angle in radians.',
        arithmetic='Hidden states converted to FP32 before norm, difference and cosine computations')
    for metric, values in curves.items():
        summary[f'per_step_{metric}'] = values
        summary[f'mean_{metric}'] = math.fsum(values) / 120
    return summary
