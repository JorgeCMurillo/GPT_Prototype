"""Counterbalance the order of people or objects in the active paired evaluations."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from importlib import import_module
import math
from pathlib import Path
import re

DATA = Path(__file__).resolve().parents[2] / "data"
DOMAINS = (
    "agent_properties", "social_relations", "physical_interactions", "physical_relations",
    "physical_dynamics", "material_properties", "material_dynamics",
)
RELEASE = "mention_order_v1"


def control_path(domain):
    """Each participating benchmark owns its authored order controls."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown mention-order domain: {domain}")
    return DATA / f"{domain}_pilot" / "order_controls.csv"


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def first_mention(row):
    """Pick the first differing target label mentioned in the context, if both occur."""
    if row.get("TargetDiff") != "variable swap":
        return None
    a, b = (words(row[k]) for k in ("Target1", "Target2"))
    diff = next(((x, y) for x, y in zip(a, b) if x != y), None)
    if len(a) != len(b) or not diff:
        return None
    x, y = diff
    hits = []
    for j in ("1", "2"):
        context = words(row["Context" + j])
        if x not in context or y not in context:
            return None
        pick = "Target1" if context.index(x) < context.index(y) else "Target2"
        hits.append(int(pick == row["correct_target_for_context" + j]))
    return tuple(hits)


def scene(row):
    return row["category"], row["family"], row["scenario_group_id"]


def _reverse(domain, source, edit):
    pid = source["pair_id"]
    c1, c2 = edit["Context1"], edit["Context2"]
    if max(len(c1.split()), len(c2.split())) > 20 or abs(len(c1.split()) - len(c2.split())) > 2:
        raise ValueError(f"{pid}: reversed context length")
    if Counter(words(c1)) != Counter(words(c2)) or c1 == c2:
        raise ValueError(f"{pid}: contexts must exchange roles with the same words")
    if c1 == source["Context2"] or c2 == source["Context1"]:
        raise ValueError(f"{pid}: swapping keys does not reverse the wording")
    # Preserve the original scene, hierarchy and answer texts. The new item is
    # linked to its exact source (which can itself be a control), outside grids.
    row = source.copy()
    for field in ("grid", "row_factor", "column_factor", "tier", "cross_direction_pair_id",
                  "matched_pair_ids", "source_pair_id", "parent", "annotation_note",
                  "context_voice", "synonym_predicate", "clause_order", "action_order", "supplement"):
        row.pop(field, None)
    identical = all(Counter(words(edit[k])) == Counter(words(source[k])) for k in ("Context1", "Context2"))
    row.update(
        pair_id=pid + "_order", Context1=c1, Context2=c2,
        context1_words=len(c1.split()), context2_words=len(c2.split()),
        control="order_reversal", order_source_id=pid, matched=pid, matched_pair_id=pid,
        parent_pair_id=pid, order_edit="reordered" if identical else "rephrased",
        review_grade="", inference_status="unreviewed", review_status="needs_new_review",
        review_note=f"Order reversal of {pid}. Check that each person or object retains its role.",
    )
    if domain == "physical_relations":
        row["annotation_note"] = row["review_note"]
    if "agents_detected" in row:
        catalog = import_module(f"data.{domain}_pilot.catalog")
        row["agents_detected"] = catalog.detect_agents(" ".join((c1, c2, row["Target1"], row["Target2"])))
    old = first_mention(source)
    if old is None or first_mention(row) != tuple(1 - v for v in old):
        raise ValueError(f"{pid}: expected reversed mention order in both contexts")
    return row


def verify(rows, weights):
    """Reject even local imbalances that would cancel across families."""
    scores = defaultdict(list)
    for row in rows:
        hits = first_mention(row)
        if hits is not None:
            scores[scene(row)].append((sum(hits) - 1, weights[row["pair_id"]]))
    for group, values in scores.items():
        if sum(v for v, _ in values) or abs(math.fsum(v * w for v, w in values)) > 1e-12:
            raise ValueError(f"Unbalanced first mention in {group}")
    return len(scores)


def load(domain, category, pairs_path, balanced, base_loader, weight_fn):
    """Accept frozen releases and validate exported controls against their sources."""
    if not balanced or category == "fit_mention_order":
        return base_loader(category, pairs_path)
    snapshot = None
    if pairs_path is not None:
        snapshot = Path(pairs_path).read_bytes()
        if b'"order_release"' not in snapshot:
            return base_loader(category, pairs_path)
        # Only replay older inputs whose
        # complete JSONL matches a previously exported release byte for byte.
        if domain == "agent_properties" and category in ("all", "emotion_and_appraisal"):
            previous = json.loads((DATA / "agent_properties_pilot/previous_agent_snapshots.json").read_text())
            if hashlib.sha256(snapshot).hexdigest() in {v[category] for v in previous.values()}:
                records = list(map(json.loads, snapshot.splitlines()))
                weights = weight_fn(records)
                verify(records, weights)
                return records, weights, snapshot
    base = base_loader(category)
    result = expand(domain, base, weight_fn, full=category == "all")
    if snapshot is not None and snapshot != result[2]:
        raise ValueError(f"{domain}: balanced snapshot differs from {RELEASE}")
    return result


def expand(domain, base, weight_fn, *, full=True):
    """Apply the authored text edits to the named release or one of its families."""
    rows, original_weights, _ = base
    index = {r["pair_id"]: r for r in rows}
    additions = []
    with control_path(domain).open(encoding="utf-8", newline="") as stream:
        for edit in csv.DictReader(stream):
            pid = edit["source_id"]
            if pid not in index:
                if full:
                    raise ValueError(f"{domain}: missing source {pid}")
                continue
            additions.append(_reverse(domain, index[pid], edit))
    result = [dict(r, order_release=RELEASE) for r in rows + additions]
    if domain == "agent_properties":
        from data.agent_properties_pilot.order_wording import apply_direct_relief
        apply_direct_relief(result)
    texts = set()
    for r in result:
        key = (tuple(sorted((r["Context1"], r["Context2"]))), tuple(sorted((r["Target1"], r["Target2"]))))
        if key in texts and r.get("order_source_id"):
            raise ValueError(f"{r['pair_id']}: duplicate text")
        texts.add(key)
    weights = weight_fn(result)
    change = defaultdict(float)
    for r in result:
        pid = r["pair_id"]
        change[scene(r)] += weights[pid] - original_weights.get(pid, 0)
    if any(abs(delta) > 1e-12 for delta in change.values()):
        raise ValueError(f"{domain}: changed scene weights")
    verify(result, weights)
    from data.physical_relations_pilot.report import encode_records
    return result, weights, encode_records(result)
