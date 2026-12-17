"""Text-only baselines. Each produces four compatibility scores or abstains."""
from collections import Counter
from itertools import product
import re
from .lexical_diversity import ngrams

RULES = (
    "first_mention", "last_mention", "entity_order", "unigram_overlap", "bigram_overlap",
    "negation_match", "comparative_match", "smaller_number", "nearest_verb",
    "subject_overlap", "final_clause", "adjective_outcome", "shorter_text",
)
AXES = {"completion_choice": ((0, 1), (3, 2)), "context_sensitivity": ((0, 2), (3, 1))}
NEG = set("no not never cannot neither without unable nothing none".split())
MORE = set("greater more bigger larger longer wider heavier higher taller deeper thicker farther".split())
LESS = set("less fewer smaller shorter narrower lighter lower shallower thinner nearer".split())
POS = set("full open clear free attached linked connected glued fastened tied clipped sealed intact solid".split())
NEG_ADJ = set("empty closed blocked obstructed unattached unlinked separate unglued untied unclipped bottomless".split())
GOOD = set("can pass passes fits clears moves rises travels rolls slides covers holds".split())
BAD = set("cannot hits jams fails stops falls drops spills".split())


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def sign(x):
    return int(x > 0) - int(x < 0)


def overlap(x, y):
    return sum((Counter(x) & Counter(y)).values())


def polarity(tokens, positive, negative):
    return sign(len(set(tokens) & positive) - len(set(tokens) & negative))


def changed(x, y):
    """Return the ordered contrast for an exact two-token exchange or a single substitution."""
    if len(x) != len(y):
        return ()
    d = [(a, b) for a, b in zip(x, y) if a != b]
    if len(d) == 1 or (len(d) == 2 and d[0] == d[1][::-1]):
        return d[0]
    return ()


def subject_terms(doc):
    return [w.lower_ for t in doc if t.dep_ in {"nsubj", "nsubjpass"}
            for w in t.subtree if w.pos_ in {"NOUN", "PROPN", "ADJ", "PRON", "NUM"}]


def nearest(doc, labels, same_sentence=False):
    verbs = [t.i for t in doc if t.pos_ == "VERB"]
    if not verbs:
        return None
    distances = {w: min((abs(t.i - v) for v in verbs for t in doc if t.lower_ == w
                         and (not same_sentence or t.sent.start <= v < t.sent.end)), default=None)
                 for w in labels}
    if None in distances.values():
        return None
    return distances


def scores(contexts, targets, docs):
    """No IDs, construction labels or gold metadata. Both alternative texts are visible."""
    cs, ts = ([words(s) for s in side] for side in (contexts, targets))
    c_diff, t_diff = changed(*cs), changed(*ts)
    markers = bool(t_diff) and all(set(t_diff) <= set(c) for c in cs)
    exact = markers and set(c_diff) == set(t_diff) and all(
        Counter(x) == Counter(y) for x, y in (cs, ts))
    numbers = [[int(w) for w in c if w.isdigit()] for c in cs]
    number_diff = changed(*numbers)
    numeric = number_diff and sum(a != b for a, b in zip(*numbers)) == 1
    # The within-sentence check is a sensitivity analysis, excluded from model training.
    result = {k: [] for k in (*RULES, "verb_in_sentence")}
    for i, j in product(range(2), repeat=2):
        c, t = cs[i], ts[j]
        current = {k: None for k in result}
        current["unigram_overlap"] = overlap(c, t)
        current["bigram_overlap"] = overlap(ngrams(c, 2), ngrams(t, 2))
        current["negation_match"] = int(bool(NEG.intersection(c)) == bool(NEG.intersection(t)))
        current["shorter_text"] = -len(t) - len(c)
        current["subject_overlap"] = overlap(subject_terms(docs[contexts[i]]), t)
        last = re.split(r"[.;,:!?]|\b(?:and|but|while|then)\b", contexts[i].lower().rstrip(".!?"))[-1]
        current["final_clause"] = overlap(words(last), t)
        if markers:
            ordered = [w for w in c if w in t_diff]
            current["first_mention"] = int(ordered[0] == t_diff[j])
            current["last_mention"] = int(ordered[-1] == t_diff[j])
            current["subject_overlap"] = int(t_diff[j] in subject_terms(docs[contexts[i]]))
            for name in ("nearest_verb", "verb_in_sentence"):
                dist = nearest(docs[contexts[i]], t_diff, same_sentence=name == "verb_in_sentence")
                if dist is not None:
                    current[name] = -dist[t_diff[j]]
        if exact:
            current["entity_order"] = int(c_diff[i] == t_diff[j])
        if numeric:
            current["smaller_number"] = sign(number_diff[1-i] - number_diff[i]) * polarity(t, {"can"}, {"cannot"})
        for rule, a, b in (
            ("comparative_match", polarity(c, MORE, LESS), polarity(t, MORE, LESS)),
            ("adjective_outcome", polarity(c, POS, NEG_ADJ), polarity(t, GOOD, BAD)),
        ):
            current[rule] = a * b
        for name, value in current.items():
            result[name].append(value)
    return result


def decisions(matrix, axis):
    # Index order in each tuple is gold first, foil second. A zero is a tied preference.
    return tuple(None if matrix[a] is None or matrix[b] is None else sign(matrix[a] - matrix[b])
                 for a, b in AXES[axis])
