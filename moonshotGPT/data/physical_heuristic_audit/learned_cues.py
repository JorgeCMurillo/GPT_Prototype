"""A vocabulary-free baseline using word and bigram associations from other scenes."""
from collections import Counter, defaultdict
from itertools import product

from .rules import base


def terms(text):
    words = base.words(text)
    return set(words) | {f"{a} {b}" for a,b in zip(words, words[1:])}


def predict(rows, groups, folds):
    """Return held-out compatibility matrices and the cue counts used per fold.

    A training group votes once per cue. Conflicting evidence inside one group
    cancels regardless of how many variants repeat either side. Test features
    are computed from single texts without the test key or any metadata.
    """
    if len(rows) != len(groups) or len(groups) != len(folds):
        raise ValueError("Expected one group and fold per row")
    assignment = {}
    votes = defaultdict(dict)
    features = []
    for row, group, fold in zip(rows, groups, folds):
        if assignment.setdefault(group, fold) != fold:
            raise ValueError("Matched group split across folds")
        cs, ts = [[terms(row[prefix+j]) for j in "12"] for prefix in ("Context","Target")]
        features.append((cs,ts))
        for i,c in enumerate(cs):
            j = int(row[f"correct_target_for_context{i+1}"][-1])-1
            # Only phrases that distinguish the two alternatives can cast a vote.
            for x in c - cs[1-i]:
                for k, sign in ((j,1), (1-j,-1)):
                    for y in ts[k] - ts[1-k]:
                        key = (x,y)
                        if votes[group].setdefault(key, sign) != sign:
                            votes[group][key] = 0
    scores = [None]*len(rows)
    learned = []
    for fold in sorted(set(folds)):
        counts = Counter()
        for group, evidence in votes.items():
            if assignment[group] != fold:
                counts.update(evidence)
        # Require corroboration from at least two different training groups.
        weights = {key:n for key,n in counts.items() if abs(n) >= 2}
        learned.append(dict(fold=fold, associations=[
            dict(context=c, target=t, net_groups=n) for (c,t),n in sorted(weights.items())]))
        for i,(cs,ts) in enumerate(features):
            if folds[i] == fold:
                scores[i] = [sum(weights.get(term,0) for term in product(c,t))
                             for c,t in product(cs,ts)]
    return scores, learned
