"""Small paired diagnostic for relation wording, separate from each source release."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
SOURCES = {
    "size": "physical_relations_pilot/size/generated/pairs.jsonl",
    "spatial": "spatial_relations/supplemental/spatial_everyday_scenes/generated/probes.jsonl",
    "temporal": "temporal_relations_pilot/generated/pairs.jsonl",
    "quantitative": "quantitative_properties/comparison_chains/generated_expanded/pairs.jsonl",
}
# Both arguments must support the identical verb, perspective and comparison axis.
# Predicates are in the source's actual T1, T2 order.
CASES = {
    "size": [
        ("S02a", "the brass key", "the nail", "is shorter than", "is longer than"),
        ("S04a", "the red ball", "the blue ball", "has a smaller diameter than", "has a larger diameter than"),
        ("S05a", "the blue towel", "the red towel", "has a smaller surface area than", "has a larger surface area than"),
        ("S09n", "the bronze cube", "the iron cube", "takes up less space than", "takes up more space than"),
    ],
    "spatial": [
        ("above_below__kitchen_shelves", "the mug", "the bowl", "is above", "is below"),
        ("left_right__classroom_table", "the backpack", "the lunchbox", "is to the left of", "is to the right of"),
        ("north_south__school_buildings", "the cafeteria", "the library", "is north of", "is south of"),
        ("east_west__woodland_map", "the campsite", "the cabin", "is east of", "is west of"),
    ],
    "temporal": [
        ("order_static_same_day_am", "the lecture", "the workshop", "happens before", "happens after"),
        ("order_periodic_midnight_wrap", "the inspection", "the delivery", "happens after", "happens before"),
        ("duration_explicit_mixed_units", "the movie", "the play", "was shorter than", "was longer than"),
        ("duration_clock_intervals", "the seminar", "the tour", "was longer than", "was shorter than"),
    ],
    "quantitative": [
        (f"chain_basic__greater_less__{route}__both__rotation0__AB_BC",
         "Alex", "Lee", "has more coins than", "has fewer coins than")
        for route in ("strict", "equal_first", "equal_second")
    ],
}


def targets(subject, obj, predicates):
    return [f"{subject[0].upper()}{subject[1:]} {p} {obj}." for p in predicates]


def build():
    rows, hashes = [], {}
    for domain, path in SOURCES.items():
        blob = (ROOT.parents[1] / "data" / path).read_bytes()
        hashes[path] = hashlib.sha256(blob).hexdigest()
        index = {r.get("pair_id", r.get("probe_id")): r for r in map(json.loads, blob.splitlines())}
        for pid, a, b, first, second in CASES[domain]:
            src = index[pid]
            original = targets(a, b, (first, second))
            converse = targets(b, a, (second, first))
            if original != [src["Target1"], src["Target2"]]:
                raise ValueError(f"Review updated source targets for {pid}")
            keys = {k:src[k] for k in ("correct_target_for_context1", "correct_target_for_context2")}
            if set(keys.values()) != {"Target1","Target2"}:
                raise ValueError(f"Unexpected keys for {pid}")
            if any(len(t.split()) > 12 for t in original + converse):
                raise ValueError(f"Long target in {pid}")
            group = f"{domain}__{pid}"
            for condition, other, pair in (("original","converse",original), ("converse","original",converse)):
                rows.append(dict(pair_id=f"{group}__{condition}", matched_pair_id=f"{group}__{other}",
                                 source_pair_id=pid, category=domain, scenario_group_id=group,
                                 target_converse=condition, review_status="pending_human_review",
                                 Context1=src["Context1"], Context2=src["Context2"],
                                 Target1=pair[0], Target2=pair[1], **keys))
    return rows, hashes


def review(rows):
    lines = ["# Equivalent comparisons", "",
             "Each row keeps both contexts and the answer key fixed. Read C1 with T1 and C2 with T2.",
             "These are diagnostic variants outside the source benchmark totals.", ""]
    for original, converse in zip(rows[::2],rows[1::2]):
        lines += [f"## {original['category']} · `{original['source_pair_id']}`", "",
                  f"- **C1** {original['Context1']}", f"- **C2** {original['Context2']}", "",
                  "| Target | Original | Converse |", "|---|---|---|"]
        for key in ("Target1","Target2"):
            lines.append(f"| {key} | {original[key]} | {converse[key]} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    rows, inputs = build()
    OUT.mkdir(exist_ok=True)
    raw = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    (OUT/"pairs.jsonl").write_bytes(raw)
    (OUT/"review.md").write_text(review(rows))
    manifest = dict(inputs=inputs, pairs_sha256=hashlib.sha256(raw).hexdigest(),
                    pairs=len(rows), links=len(rows)//2,
                    controls=Counter(r["category"] for r in rows if r["target_converse"]=="converse"))
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
