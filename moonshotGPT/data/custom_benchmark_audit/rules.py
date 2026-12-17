"""Domain probes can read the two contexts and options but no source annotations."""
from itertools import product
import re

from data.physical_relations_pilot.benchmark_audit import heuristic_solvability as base

NUMBER_WORDS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
RELATIONS = set("before after during earlier later shorter longer above below left right north south "
                "east west front behind close far closer farther more fewer greater less equal unequal same different".split())
HIGH = set("higher above right north east more greater longer after farther far".split())
LOW = set("lower below left south west fewer less smaller shorter before closer close".split())
MOTION = {"up": "above", "down": "below", "upward":"above", "downward":"below",
          "left":"left", "right":"right", "north":"north", "south":"south", "east":"east", "west":"west",
          "toward":"closer", "towards":"closer", "away":"farther", "short":"close", "long":"far"}
TEMPORAL = {"delayed":"after", "later":"after", "earlier":"before", "extended":"longer",
            "shortened":"shorter", "before":"before", "after":"after", "during":"during"}
OWNER = re.compile(r"\b([A-Z][a-z]+) (?:has|starts with) ([a-z]+|[0-9]+)\b")


def number(w):
    return int(w) if w.isdigit() else NUMBER_WORDS.get(w)


def initial_count(context, target):
    """Bind explicitly named inventories, ignoring every change after the opening counts."""
    owners = {}
    for name, token in OWNER.findall(context):
        value = number(token)
        if value is not None:
            owners.setdefault(name.lower(), value)
    names = list(dict.fromkeys(w for w in target if w in owners))
    if len(names) != 2:
        return None
    a,b = (owners[w] for w in names)
    if set(target) & {"greater", "more"}:
        matches = a > b
    elif set(target) & {"fewer", "less", "smaller"}:
        matches = a < b
    elif set(target) & {"same", "equal"}:
        matches = a == b
    elif set(target) & {"different", "unequal"}:
        matches = a != b
    else:
        return None
    return int(matches != ("not" in target))


def domain_scores(contexts, targets, domain):
    cs, ts = [[base.words(s) for s in side] for side in (contexts, targets)]
    rules = {"first_relation": [], "last_relation": [], "raw_magnitude": []}
    if domain == "quantitative":
        rules["initial_counts"] = []
        rules["equal_word"] = []
    else:
        cues = MOTION if domain == "spatial" else TEMPORAL
        rules["motion_cue" if domain == "spatial" else "schedule_cue"] = []
    for i,j in product((0,1), repeat=2):
        c,t = cs[i],ts[j]
        rels = [w for w in c if w in RELATIONS]
        for name, pos in (("first_relation",0), ("last_relation",-1)):
            rules[name].append(int(rels[pos] in t) if rels else None)
        # Ignore units, entity bindings, AM/PM, update events and cyclic reference frames.
        numbers = [int(n) for n in re.findall(r"\b(\d+)(?::\d+)?\b", contexts[i])]
        rules["raw_magnitude"].append(base.sign(numbers[0]-numbers[1])*base.polarity(t,HIGH,LOW)
                                      if len(numbers) >= 2 else None)
        if domain == "quantitative":
            rules["initial_counts"].append(initial_count(contexts[i],t))
            rules["equal_word"].append(int(bool(set(c) & {"equal","equally","same"}) ==
                                            bool(set(t) & {"equal","equally","same"})))
        else:
            cue = next((cues[w] for w in reversed(c) if w in cues), None)
            rules["motion_cue" if domain=="spatial" else "schedule_cue"].append(
                int(cue in t) if cue else None)
    return rules


def matrices(row, docs, domain):
    contexts = (row["Context1"], row["Context2"])
    targets = (row["Target1"], row["Target2"])
    rules = base.scores(contexts, targets, docs)
    # Opposing relation words in a question are not entity names.
    changed = base.changed(*map(base.words, targets))
    if set(changed) & RELATIONS:
        for rule in ("first_mention","last_mention","nearest_verb","verb_in_sentence","entity_order"):
            rules[rule] = [None] * 4
        rules["subject_overlap"] = [base.overlap(base.subject_terms(docs[c]), base.words(t))
                                    for c,t in product(contexts, targets)]
    # The can/cannot clearance rule has no meaningful interpretation here.
    del rules["smaller_number"]
    rules.update(domain_scores(contexts, targets, domain))
    return rules


def judge(values, axis, key1):
    raw = base.decisions(values, axis)
    if key1 == "Target1":
        return raw
    if key1 != "Target2":
        raise ValueError(key1)
    return tuple(None if p is None else -p for p in raw)


def split_groups(rows):
    """Connected components join all scenes that reuse even one context."""
    parent = {r["scenario_group_id"]: r["scenario_group_id"] for r in rows}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    witnesses = {}
    for r in rows:
        scene = r["scenario_group_id"]
        for ctx in (r["Context1"], r["Context2"]):
            a,b = root(scene), root(witnesses.setdefault(ctx, scene))
            parent[max(a,b)] = min(a,b)
    return [root(r["scenario_group_id"]) for r in rows]
