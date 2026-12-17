"""Measure surface variation on equally sized samples of independent scene IDs."""
from collections import Counter, defaultdict
from math import log2
import random
import numpy as np


def ngrams(items, n):
    return tuple(zip(*(items[i:] for i in range(n))))


def scene_texts(rows, field):
    pool = defaultdict(set)
    for row in rows:
        pool[row["scenario_group_id"]].update(row[field + str(i)] for i in (1, 2))
    return {key: sorted(pool[key]) for key in sorted(pool)}


def diversity(rows, docs, field, n_scenes, repeats, seed):
    pools = scene_texts(rows, field)
    features = {}
    for texts in pools.values():
        for text in texts:
            tokens = [t for t in docs[text] if not t.is_punct and not t.is_space]
            words = [t.lower_ for t in tokens]
            pos = [t.pos_ for t in tokens]
            features[text] = (words, ngrams(words, 2), ngrams(pos, 3), [tuple(pos)])
    rng = random.Random(seed)
    k = min(n_scenes, len(pools))
    samples = []
    for _ in range(repeats):
        selected = [features[rng.choice(pools[s])] for s in rng.sample(list(pools), k)]
        scores = []
        for group in zip(*selected):
            count = sum(map(len, group))
            scores.append(len(set().union(*group)) / count if count else np.nan)
        samples.append(scores + [sum(len(item[0]) for item in selected) / k])
    result = dict(field=field, scenes=len(pools), sampled_scenes=k, unique_texts=len(features))
    for name, values in zip(("distinct_1", "distinct_2", "pos_3", "pos_full", "mean_tokens"), zip(*samples)):
        valid = [v for v in values if np.isfinite(v)]
        result[name] = float(np.mean(valid)) if valid else None
    return result


def templates(rows):
    """Each scene supplies one unit, divided among its pair variants."""
    sizes = Counter(r["scenario_group_id"] for r in rows)
    counts = Counter()
    for r in rows:
        counts[r["target_template_id"]] += 1 / sizes[r["scenario_group_id"]] / len(sizes)
    return dict(entropy_bits=-sum(p * log2(p) for p in counts.values()), shares=dict(counts.most_common()))
