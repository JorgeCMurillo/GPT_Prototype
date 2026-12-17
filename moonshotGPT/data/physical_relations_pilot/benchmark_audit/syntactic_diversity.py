"""Shared parsing for POS diversity, topic extraction and syntax-based cues."""
from collections import Counter


def parse(rows, model):
    import spacy

    nlp = spacy.load(model)
    texts = sorted({r[key] for r in rows for key in ("Context1", "Context2", "Target1", "Target2")})
    return dict(zip(texts, nlp.pipe(texts))), nlp.meta["version"]


def patterns(pools, docs):
    counts = Counter()
    for texts in pools.values():
        counts.update({" ".join(t.pos_ for t in docs[s] if not t.is_punct and not t.is_space)
                       for s in texts})
    return counts.most_common(10)
