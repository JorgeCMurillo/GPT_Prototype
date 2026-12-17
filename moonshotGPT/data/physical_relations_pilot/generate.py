#!/usr/bin/env python3
"""Export a small, independently authored physical-relations draft for review."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = []


def case(key, topic, rule, contexts, targets, evidence, note):
    CASES.append(dict(pair_id=key, working_topic=topic, rule=rule,
                      contexts=contexts, targets=targets, evidence=evidence,
                      review_note=note))


case("P01", "size", "greater",
     ["Rod A is 8 cm long. Rod B is 5 cm long.",
      "Rod A is 5 cm long. Rod B is 8 cm long."],
     ["Rod A is longer than rod B.", "Rod A is shorter than rod B."],
     [dict(a=8, b=5), dict(a=5, b=8)],
     "Direct numerical baseline. Equal units; no inference about width or mass.")

case("P02", "size", "greater",
     ["Board A is 8 cm long and 2 cm wide. Board B is 5 cm long and 4 cm wide.",
      "Board A is 5 cm long and 4 cm wide. Board B is 8 cm long and 2 cm wide."],
     ["Board A is wider than board B.", "Board A is narrower than board B."],
     [dict(a=2, b=4, length_a=8, length_b=5),
      dict(a=4, b=2, length_a=5, length_b=8)],
     "Length and width disagree, so attending to the wrong dimension gives the opposite answer.")

case("P03", "size", "chain_greater",
     ["Rod A is longer than rod B. Rod B is longer than rod C.",
      "Rod A is shorter than rod B. Rod B is shorter than rod C."],
     ["Rod A is longer than rod C.", "Rod A is shorter than rod C."],
     [dict(a_to_b="greater", b_to_c="greater"),
      dict(a_to_b="less", b_to_c="less")],
     "Two-premise order inference; no explicit measurements. Only determined endpoints are included.")

case("P04", "size", "equal",
     ["Ribbon A is 8 cm long. Ribbon B is 8 cm long.",
      "Ribbon A is 8 cm long. Ribbon B is 5 cm long."],
     ["The ribbons have the same length.", "The ribbons have different lengths."],
     [dict(a=8, b=8), dict(a=8, b=5)],
     "Equality boundary. The opposite unequal direction remains an expansion to add.")

case("P05", "weight", "greater",
     ["Block A weighs 5 kg. Block B weighs 2 kg.",
      "Block A weighs 2 kg. Block B weighs 5 kg."],
     ["Block A is heavier than block B.", "Block A is lighter than block B."],
     [dict(a=5, b=2), dict(a=2, b=5)],
     "Direct numerical baseline under the same local gravity.")

case("P06", "weight", "greater",
     ["Crate A has twice the volume of crate B. Crate A weighs 2 kg; crate B weighs 5 kg.",
      "Crate A has twice the volume of crate B. Crate A weighs 5 kg; crate B weighs 2 kg."],
     ["Crate A is heavier than crate B.", "Crate A is lighter than crate B."],
     [dict(a=2, b=5, volume_ratio_a_to_b=2),
      dict(a=5, b=2, volume_ratio_a_to_b=2)],
     "Larger volume is fixed while weight ordering changes. Compare with P05 to explore distraction by volume.")

case("P07", "weight", "equal_density",
     ["Two solid cubes have the same density. Cube A has a larger volume than cube B.",
      "Two solid cubes have the same density. Cube A has a smaller volume than cube B."],
     ["Cube A is heavier than cube B.", "Cube A is lighter than cube B."],
     [dict(volume_relation="greater", density_relation="equal"),
      dict(volume_relation="less", density_relation="equal")],
     "Same positive density and local gravity: mass ordering follows volume ordering. Does not require material stereotypes.")

case("P08", "weight", "balance",
     ["Block A and block B sit on opposite sides of a level balance scale. The scale tips down on A's side.",
      "Block A and block B sit on opposite sides of a level balance scale. The scale tips down on B's side."],
     ["Block A is heavier than block B.", "Block A is lighter than block B."],
     [dict(descending_pan="A"), dict(descending_pan="B")],
     "Level balance scale with one block per side. Assumes an ordinary functioning balance scale, without an external push or restraint.")

case("P09", "fit", "circular_clearance",
     ["A rigid ball is 4 cm in diameter. A rigid circular opening is 6 cm in diameter. Both sides are clear.",
      "A rigid ball is 8 cm in diameter. A rigid circular opening is 6 cm in diameter. Both sides are clear."],
     ["The ball can pass through the opening.", "The ball cannot pass through the opening."],
     [dict(object_diameter=4, opening_diameter=6),
      dict(object_diameter=8, opening_diameter=6)],
     "Geometric clearance for an undeformed sphere. Exact equality and friction are excluded.")

case("P10", "fit", "rectangular_clearance",
     ["A thin rigid plate is 8 by 3 cm. A rectangular opening is 9 by 4 cm. Corresponding sides stay parallel; the plate must pass straight through without tilting.",
      "A thin rigid plate is 8 by 5 cm. A rectangular opening is 9 by 4 cm. Corresponding sides stay parallel; the plate must pass straight through without tilting."],
     ["The plate can pass through the opening.", "The plate cannot pass through the opening."],
     [dict(object_sides=[8, 3], opening_sides=[9, 4]),
      dict(object_sides=[8, 5], opening_sides=[9, 4])],
     "Both corresponding dimensions matter. Alignment is fixed; no deformation or out-of-plane tilting.")

case("P11", "fit", "rectangular_clearance",
     ["A thin rigid plate is 8 by 3 cm. A rectangular opening is 9 by 4 cm. The 8 cm side is aligned with the 9 cm side; the plate must pass straight through in this orientation.",
      "A thin rigid plate is 8 by 3 cm. A rectangular opening is 9 by 4 cm. The 8 cm side is aligned with the 4 cm side; the plate must pass straight through in this orientation."],
     ["The plate can pass through the opening.", "The plate cannot pass through the opening."],
     [dict(object_sides=[8, 3], opening_sides=[9, 4]),
      dict(object_sides=[8, 3], opening_sides=[4, 9])],
     "Same dimensions, different fixed orientation. 'In this orientation' rules out turning or tilting to find another route.")

case("P12", "fit", "circular_clearance",
     ["An empty rigid box has a cubic interior, 20 cm on each side, and a single round entrance, 6 cm across. A rigid ball is 5 cm in diameter.",
      "An empty rigid box has a cubic interior, 20 cm on each side, and a single round entrance, 4 cm across. A rigid ball is 5 cm in diameter."],
     ["The ball can pass through the entrance.", "The ball cannot pass through the entrance."],
     [dict(object_diameter=5, opening_diameter=6, interior_width=20),
      dict(object_diameter=5, opening_diameter=4, interior_width=20)],
     "Entrance clearance, not interior width, determines passage. Shares the sphere-clearance rule with P09; not an independent physical principle.")


def supports_first(rule, e):
    if rule == "greater":
        assert e["a"] != e["b"], "Greater/less contrasts must exclude equality"
        return e["a"] > e["b"]
    if rule == "equal":
        return e["a"] == e["b"]
    if rule == "chain_greater":
        assert e["a_to_b"] == e["b_to_c"] in ("greater", "less")
        return e["a_to_b"] == "greater"
    if rule == "equal_density":
        assert e["density_relation"] == "equal"
        assert e["volume_relation"] in ("greater", "less")
        return e["volume_relation"] == "greater"
    if rule == "balance":
        assert e["descending_pan"] in ("A", "B")
        return e["descending_pan"] == "A"
    if rule == "circular_clearance":
        assert e["object_diameter"] != e["opening_diameter"]
        return e["object_diameter"] < e["opening_diameter"]
    if rule == "rectangular_clearance":
        assert len(e["object_sides"]) == len(e["opening_sides"]) == 2
        assert all(a != b for a, b in zip(e["object_sides"], e["opening_sides"]))
        return all(a < b for a, b in zip(e["object_sides"], e["opening_sides"]))
    raise ValueError(rule)


def build():
    rows = []
    for c in CASES:
        judgments = [supports_first(c["rule"], e) for e in c["evidence"]]
        assert sorted(judgments) == [False, True], c["pair_id"]
        order = [judgments.index(True), judgments.index(False)]
        row = dict(pair_id=c["pair_id"], Domain="custom-physical-relations-pilot",
                   version="0.1-draft", review_status="pending_human_review",
                   working_topic=c["working_topic"], rule=c["rule"],
                   Target1=c["targets"][0], Target2=c["targets"][1],
                   review_note=c["review_note"])
        for n, i in enumerate(order, 1):
            row[f"Context{n}"] = c["contexts"][i]
            row[f"gold{n}"] = dict(evidence=c["evidence"][i],
                                    correct_target=f"Target{n}")
        rows.append(row)
    assert len(rows) == len({r["pair_id"] for r in rows}) == 12
    assert len({(r["Context1"], r["Context2"], r["Target1"], r["Target2"]) for r in rows}) == len(rows)
    return rows


def main():
    rows = build()
    output = ROOT / "generated"
    output.mkdir(exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (output / "pairs.jsonl").write_text(payload, encoding="utf-8")
    lines = ["# Physical relations: 12 draft pairs", "",
             "Independently authored scenarios for discussion. Working topics are browsing aids, not a knowledge partition.", "",
             "Context1 supports Target1; Context2 supports Target2. Human wording review is pending.", ""]
    for row in rows:
        lines += [f"## {row['pair_id']} ({row['working_topic']})", "",
                  f"**Context1:** {row['Context1']}", "",
                  f"**Context2:** {row['Context2']}", "",
                  f"**Target1:** {row['Target1']}", "",
                  f"**Target2:** {row['Target2']}", "",
                  f"Review: {row['review_note']}", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = dict(version="0.1-draft", pairs=len(rows),
                    distinct_context_texts=len({r[f"Context{c}"] for r in rows for c in (1, 2)}),
                    status="structured_gold_checked_human_review_pending",
                    source="New custom cases; official EWoK physical-relations items were not consulted.",
                    pairs_sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(rows)} draft pairs; structured contrast checks passed.")


if __name__ == "__main__":
    main()
