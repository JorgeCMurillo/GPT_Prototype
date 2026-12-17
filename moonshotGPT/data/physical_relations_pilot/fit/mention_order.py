"""Cross the successful entity's position in the context and target for fit."""
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

from . import generate as fit

OUT = Path(__file__).parent / "mention_order"
VERSION = "fit_order_v1"
POSITIONS = ("first", "second")
# {s} succeeds and {f} fails. A vertical bar separates clauses. The optional
# prefix before ~ stays fixed across both orders.
SCENES = {
    "bridge_truck": (
        "truck {s} sits lower than the bridge|truck {f} sits higher than the bridge",
        "truck {s} passes under the bridge|truck {f} hits it"),
    "car_gate": (
        "car {s} is narrower than the gate opening|car {f} is wider than the gate opening",
        "car {s} fits through the gate|car {f} gets stuck"),
    "pole_doorway": (
        "Both wooden poles fit end-first through the doorway, not crosswise. ~{s} points forward|{f} lies crosswise",
        "Held this way, ~pole {s} clears the doorway|pole {f} jams"),
    "book_shelf": (
        "Both books fit flat on this shelf, but are too tall upright. ~{s} lies flat|{f} stands upright",
        "Held this way, ~book {s} slides onto the shelf|book {f} hits"),
    "ring_finger": (
        "ring {s}'s opening is wider than Sam's finger|ring {f}'s opening is narrower than Sam's finger",
        "ring {s} slides on|ring {f} is too tight"),
    "sleeve_pipes": (
        "pipe {s} is narrower than the sleeve opening|pipe {f} is wider than the sleeve opening",
        "pipe {s} fits inside the sleeve|pipe {f} gets stuck"),
    "jar_marbles": (
        "jar {s} is half full of marbles|jar {f} is completely full of marbles",
        "another marble fits in jar {s}|jar {f} has no room"),
    "box_block_stack": (
        "in box {s}, blocks stop below the rim|in box {f}, blocks extend above the rim",
        "box {s}'s lid closes flat|box {f}'s lid hits the blocks"),
    "door_open_box": (
        "Both doors work normally. ~door {s}'s path is clear|a fixed box blocks door {f}'s path",
        "door {s} opens fully|door {f} stops short"),
    "train_track_block": (
        "On separate straight tracks, ~the {s} train's track is clear|a fixed block sits on the {f} train's track",
        "the {s} train rolls freely|the {f} train stops short"),
}
ORIGINALS = {"bridge_truck": ("F01f", "F01h"), "pole_doorway": ("F07g", "F07i"),
             "book_shelf": ("F11e", "F11f"), "train_track_block": ("F26f", "F26i")}


def render(template, order, success, failure, sep):
    prefix, _, body = template.rpartition("~")
    parts = body.format(s=success, f=failure).split("|")
    if order == "second":
        parts.reverse()
    if prefix.endswith(". "):
        parts[0] = parts[0][0].upper() + parts[0][1:]
    text = prefix + sep.join(parts) + "."
    return text[0].upper() + text[1:]


def build():
    core = {r["pair_id"]: r for r in fit.build()}
    families = {r["scenario_group_id"]: r["family"] for r in core.values()}
    rows = []
    for scene, (context, target) in SCENES.items():
        entities = ("red", "blue") if scene == "train_track_block" else ("A", "B")
        csep = {"bridge_truck": ", while ", "train_track_block": " while "}.get(scene, "; ")
        tsep = {"bridge_truck": ", while ", "book_shelf": "; ", "box_block_stack": "; ",
                "jar_marbles": "; "}.get(scene, " while ")
        for cp, tp in product(POSITIONS, repeat=2):
            pid = f"order__{scene}__{cp}__{tp}"
            r = dict(pair_id=pid, version=VERSION, Domain=fit.DOMAIN, category="fit",
                     review_status="pending_human_review", family=families[scene],
                     scenario_group_id=scene, scene_cluster_id=scene,
                     successful_entity_position=cp, target_success_position=tp,
                     mention_order_cell=f"context_{cp}_target_{tp}",
                     mention_order_match="same" if cp == tp else "reversed",
                     ContextDiff="variable swap", TargetDiff="variable swap",
                     context_manipulation="role_swap", inference_direction="forward",
                     evidence_type="nonnumeric", context_entity_order="swapped",
                     target_entity_order="swapped", target_template_id=scene)
            for i, (success, failure) in enumerate((entities, entities[::-1]), 1):
                r[f"Context{i}"] = render(context, cp, success, failure, csep)
                r[f"Target{i}"] = render(target, tp, success, failure, tsep)
                r[f"gold{i}"] = dict(success=success, failure=failure, correct_target=f"Target{i}")
                r[f"correct_target_for_context{i}"] = f"Target{i}"
                for side, cap in (("Context", fit.MAX_CONTEXT_WORDS), ("Target", fit.MAX_TARGET_WORDS)):
                    text = r[f"{side}{i}"]
                    r[f"{side.lower()}{i}_words"] = fit.word_count(text)
                    if fit.word_count(text) > cap:
                        raise ValueError(f"Over word limit in {pid}: {text}")
            if scene in ORIGINALS and tp == "first":
                source = ORIGINALS[scene][POSITIONS.index(cp)]
                if any(r[k] != core[source][k] for k in ("Context1", "Context2", "Target1", "Target2")):
                    raise ValueError(f"Original wording changed in {source}")
                r["source_pair_id"] = source
            rows.append(r)
    return rows


def validate(rows):
    if rows != build():
        raise ValueError("Missing or changed mention-order contrast")
    if Counter(r["family"] for r in rows) != Counter({k: 8 for k in fit.VALID_FAMILIES}):
        raise ValueError("Expected two matched scenes per fit family")
    for scene in SCENES:
        group = [r for r in rows if r["scenario_group_id"] == scene]
        for side in ("Context", "Target"):
            texts = {r[f"{side}{i}"] for r in group for i in (1, 2)}
            if len(texts) != 4 or any(fit.normalized_word_bag(t) != fit.normalized_word_bag(group[0][side+"1"])
                                      for t in texts):
                raise ValueError(f"Unexpected word change in {scene}")


def main():
    rows = build()
    validate(rows)
    OUT.mkdir(exist_ok=True)
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (OUT / "pairs.jsonl").write_bytes(raw)
    manifest = dict(version=VERSION, pairs=len(rows), scenarios=len(SCENES),
                    pairs_sha256=hashlib.sha256(raw).hexdigest(),
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# Fit mention order", "", "The position of the successful entity varies independently in the context and the target. The first context supports the first target in every row. The second context reverses the entity assignments and supports the second target.", ""]
    for scene in SCENES:
        lines += ["## " + scene.replace("_", " ").title(), ""]
        for r in rows:
            if r["scenario_group_id"] == scene:
                lines += [f"### Context {r['successful_entity_position']}, target {r['target_success_position']}", ""]
                lines += [f"- {k} — {r[k]}" for k in ("Context1","Context2","Target1","Target2")]
                lines.append("")
    (OUT / "review.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
