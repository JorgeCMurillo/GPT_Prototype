"""Directional, paired, and scene-level summaries with explicit abstentions."""
from collections import defaultdict
import numpy as np


def metrics(rows, predictions, bootstraps, rng):
    counts = defaultdict(lambda: [0, 0])
    wins = losses = ties = complete = both = 0
    for r, pred in zip(rows, predictions):
        scene = counts[r["scenario_group_id"]]
        for p in pred:
            if p in (-1, 1):
                scene[0] += int(p == 1)
                scene[1] += 1
                wins += int(p == 1)
                losses += int(p == -1)
            ties += int(p == 0)
        complete += int(all(p in (-1, 1) for p in pred))
        both += int(tuple(pred) == (1, 1))
    total = 2 * len(rows)
    decided = wins + losses
    means = [w/n for w, n in counts.values() if n]
    low = high = None
    if len(means) > 1 and bootstraps:
        samples = rng.choice(means, size=(bootstraps, len(means))).mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975]).tolist()
    return dict(pairs=len(rows), scenes=len(counts), decided_scenes=len(means),
                correct=wins, wrong=losses, ties=ties, unavailable=total-decided-ties,
                coverage=decided/total, accuracy=wins/decided if decided else None,
                inverse_accuracy=losses/decided if decided else None,
                half_credit=(wins + 0.5*(total-decided))/total,
                fully_decided_pairs=complete, both_correct=both,
                both_accuracy=both/complete if complete else None, both_all=both/len(rows),
                scene_accuracy=float(np.mean(means)) if means else None, low=low, high=high)


def groups(rows):
    yield "category", rows[0]["category"], list(range(len(rows)))
    for level, key in (("family", "family"), ("skill", "skill_id"), ("scene", "scenario_group_id"),
                       ("control", "successful_entity_position"), ("control", "varying_dimension_owner"),
                       ("control", "clause_order"), ("control", "target_clause_order"),
                       ("control", "cue_alignment")):
        members = defaultdict(list)
        for i, row in enumerate(rows):
            if row.get(key):
                members[row[key]].append(i)
        for group, ix in sorted(members.items()):
            yield level, f"{key}={group}" if level == "control" else group, ix
