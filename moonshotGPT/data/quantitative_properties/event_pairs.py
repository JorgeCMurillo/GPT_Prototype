"""Fixed-inventory contrasts for the expanded quantitative categories."""
from collections import defaultdict
from itertools import product

from .arithmetic_boundary_properties import generate as boundary
from .state_updates import generate as add
from .state_updates.multiplicative import generate as scale

ARITHMETIC = "arithmetic_boundary_properties"
# Focal property, two events, affected inventory, three reference inventories.
# Each comparison changes one operand. Identity foils are ordinary updates.
SPECS = {
    ARITHMETIC: (
        ("identity", "add_zero", "add_two", 6, (6, 7, 8)),
        ("identity", "subtract_two", "subtract_zero", 8, (6, 7, 8)),
        ("identity", "multiply_one", "multiply_two", 4, (4, 6, 8)),
        ("identity", "divide_two", "divide_one", 8, (4, 6, 8)),
        ("multiply_zero", "multiply_zero", "multiply_one", 8, (0, 6, 8)),
        ("self_division", "divide_self", "divide_one", 6, (1, 2, 6)),
    ),
    "additive_updates": (
        (None, "loss2", "gain2", 6, (4, 7, 8)),
        (None, "gain2", "gain4", 6, (8, 9, 10)),
        (None, "loss4", "loss2", 10, (6, 7, 8)),
        (None, "give2", "take2", 6, (2, 7, 10)),
    ),
    "multiplicative_updates": (
        (None, "halve", "double", 6, (3, 7, 12)),
        (None, "double", "triple", 3, (6, 8, 9)),
        (None, "reduce_to_third", "halve", 12, (4, 5, 6)),
    ),
}


def tag_original(row):
    """Preserve the original gold and IDs while fixing singular wording in expanded inputs."""
    tagged = dict(row, design="vary_start")
    for field in ("Context1", "Context2"):
        tagged[field] = row[field].replace("Alex has 1 coins", "Alex has 1 coin")
    return tagged


def context(initial, actor, op):
    if op in boundary.OPERATIONS:
        gold = boundary.arithmetic_gold(initial, op, actor)
        action = boundary.OPERATIONS[op]["text"]
    elif op in ("add_two", "subtract_two"):
        kind = "external_gain" if op == "add_two" else "external_loss"
        gold = add.update_gold(initial, dict(kind=kind, actor=actor, amount=2))
        action = boundary.OPERATIONS[op.replace("_two", "_zero")]["text"].replace("zero", "two")
    elif op in ("multiply_two", "divide_two"):
        gold = scale.scale_gold(initial, "double" if op == "multiply_two" else "halve", actor)
        action = boundary.OPERATIONS[op.replace("_two", "_one")]["text"].replace("by one", "by two")
    elif op in scale.OPERATIONS:
        gold = scale.scale_gold(initial, op, actor)
        action = scale.OPERATIONS[op]["text"]
    else:
        kind, amount = op[:-1], int(op[-1])
        if kind in ("give", "take"):
            other = "B" if actor == "A" else "A"
            giver, receiver = (actor, other) if kind == "give" else (other, actor)
            event = dict(kind="transfer", giver=giver, receiver=receiver, amount=amount)
        else:
            event = dict(kind="external_" + kind, actor=actor, amount=amount)
        return add.render_context(initial, event, "no_other_changes"), add.update_gold(initial, event)
    noun = "coin" if initial["A"] == 1 else "coins"
    start = f"Alex has {initial['A']} {noun}; Sam has {initial['B']}. "
    return start + action.format(name=add.NAMES[actor]) + " No other changes occur.", gold


def build(name, subcategory):
    rows = []
    for prop, left, right, count, refs in SPECS[name]:
        family = f"event__{left}__{right}"
        for actor, other in (("A", "B"), ("B", "A")):
            for ref in refs:
                initial = {actor: count, other: ref}
                contexts = {}
                for op in (left, right):
                    text, gold = context(initial, actor, op)
                    if gold["initial"] != initial or len(text.split()) > 20:
                        raise ValueError(f"Invalid fixed-inventory context for {family}")
                    contexts[gold["relation_A_to_B"]] = (op, text, gold)
                if len(contexts) != 2:
                    raise ValueError(f"Event change did not change the relation for {family}")
                for comparison, order in product(add.COMPARISONS, add.ORDERS):
                    contrast, direction, first, second = comparison
                    if {first, second} != set(contexts):
                        continue
                    pid = "__".join((family, actor, contrast, direction, order))
                    row = dict(pair_id=pid, version="event_pairs_v1", Domain="custom-quantitative-properties",
                               subcategory=subcategory, design="vary_event", family_id=family,
                               scene_cluster_id=family, actor=actor, contrast_id=contrast,
                               comparison_direction=direction, target_entity_order=order,
                               target_template_id="plain", review_status="pending_user_review",
                               TargetDiff="concept swap")
                    if prop:
                        row["property_id"] = prop
                    for i, relation in enumerate((first, second), 1):
                        op, text, gold = contexts[relation]
                        label = "unequal" if i == 2 and contrast == "equal_unequal" else relation
                        row[f"operation{i}"] = op
                        row[f"Context{i}"] = text
                        row[f"context{i}_id"] = f"{op}_{actor}_{initial['A']}_{initial['B']}"
                        row[f"context{i}_words"] = len(text.split())
                        row[f"gold{i}"] = gold
                        row[f"Target{i}"] = add.target(label, order, "plain")
                        row[f"target{i}_relation"] = add.subject_relation(label, order)
                        row["ConceptA" if i == 1 else "ConceptB"] = row[f"target{i}_relation"]
                        row[f"correct_target_for_context{i}"] = f"Target{i}"
                    rows.append(row)
    if len(rows) != 20 * len(SPECS[name]) or len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError(f"Incomplete comparison design for {name}")
    return rows


def zero_input_check(items):
    """Do both operations on zero get both directions right for the same comparison?"""
    groups = defaultdict(dict)
    for item in items:
        if item.get("property_id") == "zero_input":
            key = tuple(item[k] for k in ("actor", "contrast_id", "comparison_direction",
                                          "target_entity_order", "target_template_id"))
            groups[key][item["operation"]] = item["correct1"] and item["correct2"]
    if not groups or any(set(g) != {"zero_multiply_two", "zero_divide_two"} for g in groups.values()):
        raise ValueError("Missing matched operations on zero")
    correct = sum(all(g.values()) for g in groups.values())
    return dict(matched_groups=len(groups), all_four_correct=correct, accuracy=correct / len(groups))
