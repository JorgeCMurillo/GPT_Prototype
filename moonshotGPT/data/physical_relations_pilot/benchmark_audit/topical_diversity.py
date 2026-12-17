"""Compare scene inventories, without interpreting swapped arguments as duplicates."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from .lexical_diversity import scene_texts


def topic_labels():
    labels = {}
    for line in Path(__file__).with_name("topics.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        label, names = line.split(":")
        for name in names.split():
            if name in labels:
                raise ValueError(f"Duplicate topic label for {name}")
            labels[name] = label
    return labels


def inventory(rows, docs):
    labels = topic_labels()
    result = []
    for scene, texts in scene_texts(rows, "Context").items():
        group = [r for r in rows if r["scenario_group_id"] == scene]
        row = group[0]
        terms = {(t.pos_, t.lemma_.lower()) for text in texts for t in docs[text]
                 if t.is_alpha and len(t.text) > 1 and not t.is_stop
                 and t.ent_type_ != "PERSON"}
        nouns = sorted(w for pos, w in terms if pos == "NOUN")
        verbs = sorted(w for pos, w in terms if pos == "VERB")
        result.append(dict(category=row["category"], family=row["family"], skill=row.get("skill_id", ""),
                           scene=scene, topic=labels.get(scene, "unassigned"), nouns=nouns, verbs=verbs,
                           mechanisms=sorted({r.get("skill_id") or r["rule"] for r in group}),
                           pairs=[r["pair_id"] for r in group]))
    return result


def overlap(scenes):
    for a, b in combinations(scenes, 2):
        if (a["category"], a["scene"]) == (b["category"], b["scene"]):
            continue
        result = dict(scene_a=a["scene"], scene_b=b["scene"],
                      category_a=a["category"], category_b=b["category"],
                      same_topic=a["topic"] == b["topic"] != "unassigned",
                      same_family=a["family"] == b["family"])
        for key in ("nouns", "verbs", "mechanisms"):
            x, y = set(a[key]), set(b[key])
            result["shared_" + key] = sorted(x & y)
            result[key + "_jaccard"] = len(x & y) / len(x | y) if x or y else None
        yield result


def common_terms(scenes, field):
    return Counter(w for s in scenes for w in s[field]).most_common(10)
