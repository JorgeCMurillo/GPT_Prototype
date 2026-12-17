#!/usr/bin/env python3
"""Generate the custom physical-relations qualitative size minimal-pair suite."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"

DOMAIN = "custom-physical-relations"
CATEGORY = "size"
VERSION = "0.8-size-area-controls-pilot"
MAX_CONTEXT_WORDS = 20
MAX_TARGET_WORDS = 12
MAX_CONTEXT_WORD_DIFF = 2
MAX_TARGET_WORD_DIFF = 2

VALID_FAMILIES = (
    "1d_extent",
    "area",
    "volume",
    "capacity",
)
FAMILY_DESCRIPTIONS = {
    "1d_extent": (
        "Qualitative one-dimensional linear span (length, width, height, thickness, diameter): "
        "crossed axes and converse, physical alignment, rigid-motion invariance vs. material/height change, "
        "and circular/spherical 1D coupling."
    ),
    "area": (
        "Qualitative two-dimensional surface extent: flat 2D covering, single-axis rectangular and round "
        "surface scaling, thickness-vs.-top-area dissociation, and non-overlapping tiling/cutting conservation."
    ),
    "volume": "Qualitative three-dimensional occupied space (planned).",
    "capacity": "Qualitative interior volume available to hold contents (planned).",
}
# Skills define the scoring strata; scenes and wording variants share their weight.
SKILLS = {
    "axis_comparison": ("1d_extent", "Track comparative relations along the queried axis."),
    "alignment": ("1d_extent", "Infer linear extent from endpoints aligned to a shared reference."),
    "length_invariance": ("1d_extent", "Distinguish intrinsic length conservation from material or height changes."),
    "circular_extent_relations": ("1d_extent", "Relate radius, diameter, and circumference qualitatively."),
    "covering_area": ("area", "Infer area from complete covering and predict covering for similar shapes."),
    "dimension_area": ("area", "Relate in-plane dimensions to area with other dimensions controlled."),
    "thickness_area_dissociation": ("area", "Separate thickness changes from changes to surface area."),
    "area_conservation": ("area", "Track area under tiling, rearrangement, cutting, and removal."),
}
# Explicit assignments keep matched target-subject variants in the same scene.
SCENES = {
    "plank_length_width": ("axis_comparison", ("S01a",)),
    "shelf_width": ("axis_comparison", ("S01b",)),
    "board_length_thickness": ("axis_comparison", ("S01c",)),
    "tile_width": ("axis_comparison", ("S01d", "S01f")),
    "book_thickness_transfer": ("axis_comparison", ("S01e",)),
    "nail_key_endpoints": ("alignment", ("S02a", "S02k")),
    "pencil_endpoints": ("alignment", ("S02b", "S02f")),
    "vase_tops": ("alignment", ("S02c", "S02g")),
    "book_tops": ("alignment", ("S02d",)),
    "board_edges": ("alignment", ("S02e", "S02h", "S02i", "S02j")),
    "pencil_rotation_tip": ("length_invariance", ("S03a", "S03e")),
    "pencil_length_height": ("length_invariance", ("S03b",)),
    "block_flip_sanding": ("length_invariance", ("S03c",)),
    "board_turn_sawing": ("length_invariance", ("S03d",)),
    "ball_circumference_diameter": ("circular_extent_relations", ("S04a", "S04e")),
    "plate_diameter_perimeter": ("circular_extent_relations", ("S04b", "S04f")),
    "coaster_radius_equality": ("circular_extent_relations", ("S04c",)),
    "hoop_radius_diameter": ("circular_extent_relations", ("S04d",)),
    "towel_covering": ("covering_area", ("S05a", "S05e", "S05f", "S05g", "S05i", "S05j")),
    "rug_overhang_equality": ("covering_area", ("S05b",)),
    "square_napkin_covering": ("covering_area", ("S05c", "S05h", "S05k", "S05l", "S05n", "S05o", "S05p", "S05q")),
    "centered_coaster_covering": ("covering_area", ("S05d", "S05m")),
    "rug_width_area": ("dimension_area", ("S06a", "S06g", "S06j", "S06k", "S06l")),
    "tabletop_length_area": ("dimension_area", ("S06b", "S06m")),
    "poster_width_area": ("dimension_area", ("S06c",)),
    "mat_area_width": ("dimension_area", ("S06d", "S06n")),
    "round_tabletop_paint": ("dimension_area", ("S06e", "S06h")),
    "garden_bed_ground_area": ("dimension_area", ("S06f", "S06i", "S06o")),
    "board_thickness_top_area": ("thickness_area_dissociation", ("S07a", "S07e")),
    "book_thickness_cover_area": ("thickness_area_dissociation", ("S07b", "S07f")),
    "tile_sanding_top_area": ("thickness_area_dissociation", ("S07c", "S07g", "S07h", "S07i", "S07j")),
    "tray_thickness_usable_area": ("thickness_area_dissociation", ("S07d",)),
    "tile_rearrangement": ("area_conservation", ("S08a", "S08b", "S08o", "S08p", "S08r", "S08s")),
    "paper_cutting": ("area_conservation", ("S08c", "S08h", "S08k", "S08l", "S08m", "S08n", "S08q")),
    "paper_overlap": ("area_conservation", ("S08t", "S08u")),
    "patio_tiling": ("area_conservation", ("S08d", "S08e", "S08f", "S08g", "S08i", "S08j")),
}


def scene_for_pair(pair_id):
    matches = [scene for scene, (_, ids) in SCENES.items() if pair_id in ids]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one scene assignment for {pair_id}")
    return matches[0]


VALID_CONTEXT_DIFFS = ("antonym", "variable swap", "negation", "other")
VALID_TARGET_DIFFS = ("concept swap", "variable swap")
VALID_MANIPULATIONS = (
    "polarity_flip",
    "role_swap",
    "negation",
    "action_change",
    "dimension_query_flip",
    "dimension_change",
    "outcome_flip",
    "action_assignment_swap",
)
VALID_INFERENCE_DIRECTIONS = ("forward", "reverse_diagnostic")
VALID_ENTITY_ORDERS = ("A_B", "B_A", "swapped", "not_applicable")
VALID_EVIDENCE_TYPES = ("nonnumeric",)

CASES = []


def add_case(
    *,
    pair_id,
    family,
    skill_id,
    rule,
    contexts,
    targets,
    evidence,
    context_diff,
    target_diff,
    context_manipulation,
    inference_direction,
    context_entity_order,
    target_template_id,
    review_note,
    evidence_type="nonnumeric",
    target_entity_order="not_applicable",
    polarity_id="affirmative",
):
    CASES.append(
        dict(
            pair_id=pair_id,
            category=CATEGORY,
            family=family,
            skill_id=skill_id,
            rule=rule,
            contexts=contexts,
            targets=targets,
            evidence=evidence,
            ContextDiff=context_diff,
            TargetDiff=target_diff,
            context_manipulation=context_manipulation,
            inference_direction=inference_direction,
            context_entity_order=context_entity_order,
            target_entity_order=target_entity_order,
            target_template_id=target_template_id,
            evidence_type=evidence_type,
            polarity_id=polarity_id,
            review_note=review_note,
        )
    )


# Matched controls reuse the original targets and keep each context aligned
# with the same gold answer. Only the patio variants need different evidence.
CONTROLS = {}


def add_control(original, variant, field, before, after, contexts, note, **changes):
    source = next(c for c in CASES if c["pair_id"] == original)
    if original in CONTROLS or variant in CONTROLS:
        raise ValueError(f"Duplicate control assignment for {original} or {variant}")
    CONTROLS[original] = {field: before, "matched_pair_id": variant}
    CONTROLS[variant] = {field: after, "matched_pair_id": original}
    CASES.append(dict(source, pair_id=variant, contexts=contexts, review_note=note, **changes))


# =============================================================================
# Original length items and matched wording controls; further contrasts below.
# =============================================================================

# --- S01: 1d_extent / axis_comparison ---
add_case(
    pair_id="S01a",
    family="1d_extent",
    skill_id="axis_comparison",
    rule="subject_lt_on_axis",
    contexts=[
        "The oak plank is longer than the pine plank, while the pine plank is wider than the oak plank.",
        "The pine plank is longer than the oak plank, while the oak plank is wider than the pine plank.",
    ],
    targets=[
        "The pine plank is shorter than the oak plank.",
        "The oak plank is shorter than the pine plank.",
    ],
    evidence=[
        dict(queried_axis="length", subject_vs_other=dict(length="less", width="greater")),
        dict(queried_axis="length", subject_vs_other=dict(length="greater", width="less")),
    ],
    context_diff="variable swap",
    target_diff="variable swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Crossed length/width to length converse; exact word-bag swap in both contexts and targets, with shorter absent from contexts.",
)
add_case(
    pair_id="S01b",
    family="1d_extent",
    skill_id="axis_comparison",
    rule="subject_lt_on_axis",
    contexts=[
        "The cedar shelf is shorter than the maple shelf, and wider than the maple shelf.",
        "The cedar shelf is shorter than the maple shelf, and narrower than the maple shelf.",
    ],
    targets=[
        "The maple shelf is narrower than the cedar shelf.",
        "The maple shelf is wider than the cedar shelf.",
    ],
    evidence=[
        dict(queried_axis="width", subject_vs_other=dict(length="greater", width="less")),
        dict(queried_axis="width", subject_vs_other=dict(length="greater", width="greater")),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Crossed length/width querying width with reversed target subject (maple shelf), flipping wider/narrower polarity.",
)
add_case(
    pair_id="S01c",
    family="1d_extent",
    skill_id="axis_comparison",
    rule="subject_lt_on_axis",
    contexts=[
        "The walnut board is longer than the birch board, while the birch board is thicker than the walnut board.",
        "The birch board is longer than the walnut board, while the walnut board is thicker than the birch board.",
    ],
    targets=[
        "The walnut board is thinner than the birch board.",
        "The birch board is thinner than the walnut board.",
    ],
    evidence=[
        dict(queried_axis="thickness", subject_vs_other=dict(length="greater", thickness="less")),
        dict(queried_axis="thickness", subject_vs_other=dict(length="less", thickness="greater")),
    ],
    context_diff="variable swap",
    target_diff="variable swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Crossed length/thickness to thickness converse; exact word-bag swap in both contexts and targets, with thinner absent from contexts.",
)
add_case(
    pair_id="S01d",
    family="1d_extent",
    skill_id="axis_comparison",
    rule="subject_gt_on_axis",
    contexts=[
        "The slate tile is narrower than the clay tile.",
        "The slate tile is wider than the clay tile.",
    ],
    targets=[
        "The clay tile is wider than the slate tile.",
        "The clay tile is narrower than the slate tile.",
    ],
    evidence=[
        dict(queried_axis="width", subject_vs_other=dict(width="greater")),
        dict(queried_axis="width", subject_vs_other=dict(width="less")),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Distractor-free width converse baseline with reversed target subject.",
)
add_case(
    pair_id="S01e",
    family="1d_extent",
    skill_id="axis_comparison",
    rule="equality_transfer_gt",
    contexts=[
        "The red book is as thick as the blue book, and thicker than the green book.",
        "The red book is as thick as the blue book, and not thicker than the green book.",
    ],
    targets=[
        "The blue book is thicker than the green book.",
        "The blue book is no thicker than the green book.",
    ],
    evidence=[
        dict(axis="thickness", ref_eq_target=True, ref_vs_other="greater"),
        dict(axis="thickness", ref_eq_target=True, ref_vs_other="less_or_equal"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Boundary-safe thickness negation via equality transfer (no thicker than includes equality).",
)

# --- S02: 1d_extent / alignment ---
add_case(
    pair_id="S02a",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_lt_on_axis",
    contexts=[
        "Lined up side by side at one end, the straight nail sticks out past the brass key.",
        "Lined up side by side at one end, the straight nail stops short of the brass key.",
    ],
    targets=[
        "The brass key is shorter than the nail.",
        "The brass key is longer than the nail.",
    ],
    evidence=[
        dict(queried_axis="length", subject_vs_other=dict(length="less")),
        dict(queried_axis="length", subject_vs_other=dict(length="greater")),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Aligned endpoint overhang diagnoses length; reversed target subject (brass key) flips polarity.",
)
add_case(
    pair_id="S02b",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_lt_on_axis",
    contexts=[
        "Lined up side by side at one end, Sam's pencil is shorter than Maya's pencil.",
        "Lined up side by side at one end, Maya's pencil is shorter than Sam's pencil.",
    ],
    targets=[
        "Sam's pencil stops short of Maya's pencil.",
        "Sam's pencil sticks out past Maya's pencil.",
    ],
    evidence=[
        dict(queried_axis="length", subject_vs_other=dict(length="less")),
        dict(queried_axis="length", subject_vs_other=dict(length="greater")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="reverse_diagnostic",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Reverse observable prediction from comparative length to aligned endpoint overhang; exact word-bag swap with negative cue shorter.",
)
add_case(
    pair_id="S02f",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_gt_on_axis",
    contexts=[
        "Lined up side by side at one end, Sam's pencil is shorter than Maya's pencil.",
        "Lined up side by side at one end, Maya's pencil is shorter than Sam's pencil.",
    ],
    targets=[
        "Maya's pencil sticks out past Sam's pencil.",
        "Maya's pencil stops short of Sam's pencil.",
    ],
    evidence=[
        dict(queried_axis="length", subject_vs_other=dict(length="greater")),
        dict(queried_axis="length", subject_vs_other=dict(length="less")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="reverse_diagnostic",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Matched B_A target-subject twin of S02b (Maya's pencil first in targets) on the same variable-swap contexts.",
)
add_case(
    pair_id="S02c",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_lt_on_axis",
    contexts=[
        "Both vases stand upright on the same flat floor. The green vase is shorter than the white vase.",
        "Both vases stand upright on the same flat floor. The white vase is shorter than the green vase.",
    ],
    targets=[
        "The green vase's top sits lower than the white vase's top.",
        "The green vase's top sits higher than the white vase's top.",
    ],
    evidence=[
        dict(queried_axis="height", subject_vs_other=dict(height="less")),
        dict(queried_axis="height", subject_vs_other=dict(height="greater")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="reverse_diagnostic",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse observable prediction on a shared flat floor from height to top position; exact word-bag swap with negative cue shorter.",
)
add_case(
    pair_id="S02g",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_gt_on_axis",
    contexts=[
        "Both vases stand upright on the same flat floor. The green vase is shorter than the white vase.",
        "Both vases stand upright on the same flat floor. The white vase is shorter than the green vase.",
    ],
    targets=[
        "The white vase's top sits higher than the green vase's top.",
        "The white vase's top sits lower than the green vase's top.",
    ],
    evidence=[
        dict(queried_axis="height", subject_vs_other=dict(height="greater")),
        dict(queried_axis="height", subject_vs_other=dict(height="less")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="reverse_diagnostic",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Matched B_A target-subject twin of S02c (white vase first in targets) on the same variable-swap contexts.",
)
add_case(
    pair_id="S02d",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_lt_on_axis",
    contexts=[
        "Both closed books lie flat on the same table. The brown book's top sits higher than the gray book's.",
        "Both closed books lie flat on the same table. The brown book's top sits lower than the gray book's.",
    ],
    targets=[
        "The gray book is thinner than the brown book.",
        "The gray book is thicker than the brown book.",
    ],
    evidence=[
        dict(queried_axis="thickness", subject_vs_other=dict(thickness="less")),
        dict(queried_axis="thickness", subject_vs_other=dict(thickness="greater")),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Flat-table height observable diagnoses book thickness; reversed target subject flips higher/lower to thinner/thicker.",
)
add_case(
    pair_id="S02e",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_lt_on_axis",
    contexts=[
        "Stacked straight with left edges lined up, the bamboo board extends past the maple board's right edge.",
        "Stacked straight with left edges lined up, the maple board extends past the bamboo board's right edge.",
    ],
    targets=[
        "The maple board is narrower than the bamboo board.",
        "The maple board is wider than the bamboo board.",
    ],
    evidence=[
        dict(queried_axis="width", subject_vs_other=dict(width="less")),
        dict(queried_axis="width", subject_vs_other=dict(width="greater")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Aligned left-edge overhang diagnoses width; exact word-bag swap with maple board as fixed target subject.",
)
add_case(
    pair_id="S02h",
    family="1d_extent",
    skill_id="alignment",
    rule="subject_gt_on_axis",
    contexts=[
        "Stacked straight with left edges lined up, the bamboo board extends past the maple board's right edge.",
        "Stacked straight with left edges lined up, the maple board extends past the bamboo board's right edge.",
    ],
    targets=[
        "The bamboo board is wider than the maple board.",
        "The bamboo board is narrower than the maple board.",
    ],
    evidence=[
        dict(queried_axis="width", subject_vs_other=dict(width="greater")),
        dict(queried_axis="width", subject_vs_other=dict(width="less")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Matched A_B target-subject twin of S02e (bamboo board first in targets) on the same variable-swap contexts.",
)

for original, variant in (("S02e", "S02i"), ("S02h", "S02j")):
    add_control(
        original, variant, "reference_edge", "left", "right",
        [
            "Stacked straight with right edges lined up, the bamboo board extends past the maple board's left edge.",
            "Stacked straight with right edges lined up, the maple board extends past the bamboo board's left edge.",
        ],
        "Align the right edges instead of the left. The board extending farther left is wider.",
    )

# --- S03: 1d_extent / length_invariance ---
add_case(
    pair_id="S03a",
    family="1d_extent",
    skill_id="length_invariance",
    rule="dimension_preserved",
    contexts=[
        "The red pencil and blue pencil have equal length. Alex turns the red pencil sideways.",
        "The red pencil and blue pencil have equal length. Alex breaks the tip off the red pencil.",
    ],
    targets=[
        "The red pencil is still as long as the blue pencil.",
        "The red pencil is now shorter than the blue pencil.",
    ],
    evidence=[
        dict(manipulation="rotate", property_type="intrinsic_1d", axis_affected=None, queried_axis="length"),
        dict(manipulation="material_remove", property_type="intrinsic_1d", axis_affected="length", queried_axis="length"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="action_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Rigid rotation preserves pencil length, whereas breaking off the tip shortens it.",
)
add_case(
    pair_id="S03b",
    family="1d_extent",
    skill_id="length_invariance",
    rule="dimension_preserved",
    contexts=[
        "Sam lays a standing pencil flat on the desk, then checks its length tip to eraser.",
        "Sam lays a standing pencil flat on the desk, then checks its height above the desk.",
    ],
    targets=[
        "That distance stays the same.",
        "That distance becomes smaller.",
    ],
    evidence=[
        dict(manipulation="rotate", property_type="intrinsic_1d", axis_affected=None, queried_axis="length"),
        dict(manipulation="rotate", property_type="vertical_height", axis_affected="height", queried_axis="height"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="dimension_query_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Same rotation action in both contexts; dissociates intrinsic tip-to-eraser length (preserved) from height above desk (decreases).",
)
add_case(
    pair_id="S03c",
    family="1d_extent",
    skill_id="length_invariance",
    rule="dimension_preserved",
    contexts=[
        "The pine block and oak block have equal thickness. Nora flips the pine block upside down.",
        "The pine block and oak block have equal thickness. Nora sands the pine block's top down.",
    ],
    targets=[
        "The pine block is still as thick as the oak block.",
        "The pine block is now thinner than the oak block.",
    ],
    evidence=[
        dict(manipulation="rotate", property_type="intrinsic_1d", axis_affected=None, queried_axis="thickness"),
        dict(manipulation="material_remove", property_type="intrinsic_1d", axis_affected="thickness", queried_axis="thickness"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="action_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Flipping a block upside down preserves thickness, whereas sanding its top down makes it thinner.",
)
add_case(
    pair_id="S03d",
    family="1d_extent",
    skill_id="length_invariance",
    rule="dimension_preserved",
    contexts=[
        "The gray board and white board have equal width. Leo turns the gray board around on the table.",
        "The gray board and white board have equal width. Leo saws a strip off the gray board's long side.",
    ],
    targets=[
        "The gray board is still as wide as the white board.",
        "The gray board is now narrower than the white board.",
    ],
    evidence=[
        dict(manipulation="rotate", property_type="intrinsic_1d", axis_affected=None, queried_axis="width"),
        dict(manipulation="material_remove", property_type="intrinsic_1d", axis_affected="width", queried_axis="width"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="action_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Turning a flat board around preserves width, whereas sawing a strip off its long side narrows it.",
)

# --- S04: 1d_extent / circular_extent_relations ---
add_case(
    pair_id="S04a",
    family="1d_extent",
    skill_id="circular_extent_relations",
    rule="circle_scale_lt",
    contexts=[
        "Both balls are solid spheres. The red ball has a smaller circumference than the blue ball.",
        "Both balls are solid spheres. The blue ball has a smaller circumference than the red ball.",
    ],
    targets=[
        "The red ball has a smaller diameter than the blue ball.",
        "The red ball has a larger diameter than the blue ball.",
    ],
    evidence=[
        dict(shape="sphere", given_measure="circumference", subject_vs_other="less"),
        dict(shape="sphere", given_measure="circumference", subject_vs_other="greater"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Sphere circumference to diameter coupling; exact word-bag swap using negative cue smaller.",
)
add_case(
    pair_id="S04e",
    family="1d_extent",
    skill_id="circular_extent_relations",
    rule="circle_scale_gt",
    contexts=[
        "Both balls are solid spheres. The red ball has a smaller circumference than the blue ball.",
        "Both balls are solid spheres. The blue ball has a smaller circumference than the red ball.",
    ],
    targets=[
        "The blue ball has a larger diameter than the red ball.",
        "The blue ball has a smaller diameter than the red ball.",
    ],
    evidence=[
        dict(shape="sphere", given_measure="circumference", subject_vs_other="greater"),
        dict(shape="sphere", given_measure="circumference", subject_vs_other="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Matched B_A target-subject twin of S04a (blue ball first in targets) on the same variable-swap contexts.",
)
add_case(
    pair_id="S04b",
    family="1d_extent",
    skill_id="circular_extent_relations",
    rule="circle_scale_lt",
    contexts=[
        "Both plates are flat circles. The green plate has a larger diameter than the yellow plate.",
        "Both plates are flat circles. The green plate has a smaller diameter than the yellow plate.",
    ],
    targets=[
        "The distance around the yellow plate is shorter than the green plate's.",
        "The distance around the yellow plate is longer than the green plate's.",
    ],
    evidence=[
        dict(shape="circle", given_measure="diameter", subject_vs_other="less"),
        dict(shape="circle", given_measure="diameter", subject_vs_other="greater"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="A_B",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Diameter to plain-English circumference (distance around); reversed target subject flips larger/smaller to shorter/longer.",
)
add_case(
    pair_id="S04c",
    family="1d_extent",
    skill_id="circular_extent_relations",
    rule="circle_scale_equal",
    contexts=[
        "Both coasters are flat circles. The red coaster and blue coaster have equal radii.",
        "Both coasters are flat circles. The red coaster and blue coaster do not have equal radii.",
    ],
    targets=[
        "The two coasters have the same span across the center.",
        "The two coasters have different spans across the center.",
    ],
    evidence=[
        dict(shape="circle", given_measure="radius", equal=True),
        dict(shape="circle", given_measure="radius", equal=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Boundary-safe negation on circle radii mapped to plain-English diameter (span across the center).",
)
add_case(
    pair_id="S04d",
    family="1d_extent",
    skill_id="circular_extent_relations",
    rule="circle_scale_gt",
    contexts=[
        "Both hoops are flat circles. Mia's hoop has a shorter radius than Ben's hoop.",
        "Both hoops are flat circles. Mia's hoop has a longer radius than Ben's hoop.",
    ],
    targets=[
        "Ben's hoop is wider across the center than Mia's hoop.",
        "Ben's hoop is narrower across the center than Mia's hoop.",
    ],
    evidence=[
        dict(shape="circle", given_measure="radius", subject_vs_other="greater"),
        dict(shape="circle", given_measure="radius", subject_vs_other="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Circle radius to plain-English diameter (wider/narrower across the center) with reversed target subject.",
)


# =============================================================================
# Family 2: area (4 skills, 31 pairs)
# =============================================================================

# --- S05: area / covering_area ---
add_case(
    pair_id="S05a",
    family="area",
    skill_id="covering_area",
    rule="cover_area_lt",
    contexts=[
        "Laid flat without folding, the red towel completely covers the blue towel with extra cloth sticking out.",
        "Laid flat without folding, the blue towel completely covers the red towel with extra cloth sticking out.",
    ],
    targets=[
        "The blue towel has a smaller surface area than the red towel.",
        "The blue towel has a larger surface area than the red towel.",
    ],
    evidence=[
        dict(flat_unfolded=True, subject_vs_other="less"),
        dict(flat_unfolded=True, subject_vs_other="greater"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Flat unfolded covering with overhang diagnoses 2D surface area; exact word-bag swap with reversed target subject.",
)
add_case(
    pair_id="S05e",
    family="area",
    skill_id="covering_area",
    rule="cover_area_gt",
    contexts=[
        "Laid flat without folding, the red towel completely covers the blue towel with extra cloth sticking out.",
        "Laid flat without folding, the blue towel completely covers the red towel with extra cloth sticking out.",
    ],
    targets=[
        "The red towel has a larger surface area than the blue towel.",
        "The red towel has a smaller surface area than the blue towel.",
    ],
    evidence=[
        dict(flat_unfolded=True, subject_vs_other="greater"),
        dict(flat_unfolded=True, subject_vs_other="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Matched A_B target-subject twin of S05a (red towel first in targets) on the same variable-swap contexts.",
)
add_case(
    pair_id="S05b",
    family="area",
    skill_id="covering_area",
    rule="cover_strictly_greater",
    contexts=[
        "Laid flat on the floor, the green rug covers the tan rug with extra rug past every edge.",
        "Laid flat on the floor, the green rug matches the tan rug edge for edge with no overhang.",
    ],
    targets=[
        "The green rug has a larger area than the tan rug.",
        "The green rug has the same area as the tan rug.",
    ],
    evidence=[
        dict(flat_unfolded=True, relation="greater"),
        dict(flat_unfolded=True, relation="equal"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Contrasts complete overhang against exact edge-for-edge alignment (larger vs. equal area).",
)
add_case(
    pair_id="S05c",
    family="area",
    skill_id="covering_area",
    rule="similar_shape_can_cover",
    contexts=[
        "Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.",
        "Both paper napkins are flat squares. The white napkin has a smaller area than the yellow napkin.",
    ],
    targets=[
        "Laid flat, the white napkin can completely cover the yellow napkin.",
        "Laid flat, the white napkin cannot completely cover the yellow napkin.",
    ],
    evidence=[
        dict(shape="square", area_a_vs_b="greater"),
        dict(shape="square", area_a_vs_b="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Reverse covering prediction restricted to similar shapes (flat squares), where larger area strictly implies covering.",
)
add_case(
    pair_id="S05d",
    family="area",
    skill_id="covering_area",
    rule="similar_shape_cover_ge",
    contexts=[
        "Both coasters are flat circles. Centered on top, the oak coaster hides the pine coaster completely.",
        "Both coasters are flat circles. Centered on top, the oak coaster does not hide the pine coaster completely.",
    ],
    targets=[
        "The oak coaster's area is no smaller than the pine coaster's.",
        "The oak coaster's area is smaller than the pine coaster's.",
    ],
    evidence=[
        dict(shape="circle", centered=True, covers_completely=True),
        dict(shape="circle", centered=True, covers_completely=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Boundary-safe negation on centered flat circles (hiding completely implies >= area; not hiding implies < area).",
)

for original, variant in (("S05a", "S05f"), ("S05e", "S05g")):
    add_control(
        original, variant, "context_voice", "active", "passive",
        [
            "Laid flat without folding, the blue towel is completely covered by the red towel with extra cloth sticking out.",
            "Laid flat without folding, the red towel is completely covered by the blue towel with extra cloth sticking out.",
        ],
        "In the passive covering clause the smaller towel is the grammatical subject.",
    )

# --- S06: area / dimension_area ---
add_case(
    pair_id="S06a",
    family="area",
    skill_id="dimension_area",
    rule="rect_top_area_lt",
    contexts=[
        "Both rectangular rugs have equal length. The red rug is wider than the blue rug.",
        "Both rectangular rugs have equal length. The blue rug is wider than the red rug.",
    ],
    targets=[
        "The blue rug covers less floor area than the red rug.",
        "The blue rug covers more floor area than the red rug.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="less", thickness_rel="equal"),
        dict(length_rel="equal", width_rel="greater", thickness_rel="equal"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Single-axis rectangular scaling (fixed length, varied width); exact word-bag swap with reversed target subject.",
)
add_case(
    pair_id="S06g",
    family="area",
    skill_id="dimension_area",
    rule="rect_top_area_gt",
    contexts=[
        "Both rectangular rugs have equal length. The red rug is wider than the blue rug.",
        "Both rectangular rugs have equal length. The blue rug is wider than the red rug.",
    ],
    targets=[
        "The red rug covers more floor area than the blue rug.",
        "The red rug covers less floor area than the blue rug.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="greater", thickness_rel="equal"),
        dict(length_rel="equal", width_rel="less", thickness_rel="equal"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Matched A_B target-subject twin of S06a (red rug first in targets) on the same variable-swap contexts.",
)
add_case(
    pair_id="S06b",
    family="area",
    skill_id="dimension_area",
    rule="rect_top_area_gt",
    contexts=[
        "Both rectangular tabletops have equal width. Maya's tabletop is shorter than Leo's tabletop.",
        "Both rectangular tabletops have equal width. Maya's tabletop is longer than Leo's tabletop.",
    ],
    targets=[
        "Leo's tabletop has a larger top area than Maya's tabletop.",
        "Leo's tabletop has a smaller top area than Maya's tabletop.",
    ],
    evidence=[
        dict(length_rel="greater", width_rel="equal", thickness_rel="equal"),
        dict(length_rel="less", width_rel="equal", thickness_rel="equal"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Single-axis rectangular scaling (fixed width, varied length) with reversed target subject flipping shorter/longer to larger/smaller.",
)
add_case(
    pair_id="S06c",
    family="area",
    skill_id="dimension_area",
    rule="rect_top_area_gt",
    contexts=[
        "Both rectangular posters have equal length. Sam's poster is narrower than Nia's poster.",
        "Both rectangular posters have equal length. Nia's poster is narrower than Sam's poster.",
    ],
    targets=[
        "Nia's poster has a larger area than Sam's poster.",
        "Sam's poster has a larger area than Nia's poster.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="greater", thickness_rel="equal"),
        dict(length_rel="equal", width_rel="less", thickness_rel="equal"),
    ],
    context_diff="variable swap",
    target_diff="variable swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Exact word-bag swap in both contexts and targets; negative cue narrower maps to larger area on the other poster.",
)
add_case(
    pair_id="S06d",
    family="area",
    skill_id="dimension_area",
    rule="rect_width_lt_from_area",
    contexts=[
        "Both rectangular mats have equal length. The gray mat has a smaller area than the tan mat.",
        "Both rectangular mats have equal length. The gray mat has a larger area than the tan mat.",
    ],
    targets=[
        "The gray mat is narrower than the tan mat.",
        "The gray mat is wider than the tan mat.",
    ],
    evidence=[
        dict(length_rel="equal", area_rel="less"),
        dict(length_rel="equal", area_rel="greater"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="A_B",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse diagnosis: equal rectangular length plus comparative area determines comparative width.",
)
add_case(
    pair_id="S06e",
    family="area",
    skill_id="dimension_area",
    rule="circle_area_lt",
    contexts=[
        "Both flat circular tabletops get the same thickness of paint. Ana's tabletop is wider than Ben's.",
        "Both flat circular tabletops get the same thickness of paint. Ben's tabletop is wider than Ana's.",
    ],
    targets=[
        "Ben's tabletop needs less paint for one even coat than Ana's tabletop.",
        "Ben's tabletop needs more paint for one even coat than Ana's tabletop.",
    ],
    evidence=[
        dict(shape="circle", diameter_subject_vs_other="less", even_coat=True),
        dict(shape="circle", diameter_subject_vs_other="greater", even_coat=True),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Circular area scaling with explicitly equal paint thickness on both tops; exact word-bag swap with reversed target subject.",
)
add_case(
    pair_id="S06h",
    family="area",
    skill_id="dimension_area",
    rule="circle_area_gt",
    contexts=[
        "Both flat circular tabletops get the same thickness of paint. Ana's tabletop is wider than Ben's.",
        "Both flat circular tabletops get the same thickness of paint. Ben's tabletop is wider than Ana's.",
    ],
    targets=[
        "Ana's tabletop needs more paint for one even coat than Ben's tabletop.",
        "Ana's tabletop needs less paint for one even coat than Ben's tabletop.",
    ],
    evidence=[
        dict(shape="circle", diameter_subject_vs_other="greater", even_coat=True),
        dict(shape="circle", diameter_subject_vs_other="less", even_coat=True),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Matched A_B target-subject twin of S06e (Ana's tabletop first in targets) on the same variable-swap contexts.",
)
add_case(
    pair_id="S06f",
    family="area",
    skill_id="dimension_area",
    rule="rect_top_area_gt",
    contexts=[
        "Both flat garden beds are rectangles of equal width. Sam's bed is longer than Maya's bed.",
        "Both flat garden beds are rectangles of equal width. Maya's bed is longer than Sam's bed.",
    ],
    targets=[
        "Sam's bed has more ground space to plant flowers than Maya's.",
        "Sam's bed has less ground space to plant flowers than Maya's.",
    ],
    evidence=[
        dict(length_rel="greater", width_rel="equal", thickness_rel="equal"),
        dict(length_rel="less", width_rel="equal", thickness_rel="equal"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Functional everyday area consequence (ground space to plant flowers avoids discrete packing and vertical stacking loopholes); exact word-bag swap.",
)
add_case(
    pair_id="S06i",
    family="area",
    skill_id="dimension_area",
    rule="rect_top_area_lt",
    contexts=[
        "Both flat garden beds are rectangles of equal width. Sam's bed is longer than Maya's bed.",
        "Both flat garden beds are rectangles of equal width. Maya's bed is longer than Sam's bed.",
    ],
    targets=[
        "Maya's bed has less ground space to plant flowers than Sam's.",
        "Maya's bed has more ground space to plant flowers than Sam's.",
    ],
    evidence=[
        dict(length_rel="less", width_rel="equal", thickness_rel="equal"),
        dict(length_rel="greater", width_rel="equal", thickness_rel="equal"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Matched B_A target-subject twin of S06f (Maya's bed first in targets) on the same variable-swap contexts.",
)

for original, variant in (("S06a", "S06j"), ("S06g", "S06k")):
    add_control(
        original, variant, "width_comparative", "wider", "narrower",
        [
            "Both rectangular rugs have equal length. The blue rug is narrower than the red rug.",
            "Both rectangular rugs have equal length. The red rug is narrower than the blue rug.",
        ],
        "Reverse the subjects and use narrower to preserve the width ordering and the area targets.",
    )

# --- S07: area / thickness_area_dissociation ---
add_case(
    pair_id="S07a",
    family="area",
    skill_id="thickness_area_dissociation",
    rule="rect_top_area_eq",
    contexts=[
        "Two flat rectangular boards match in length and width, but the oak board is thicker than the pine board.",
        "Two flat rectangular boards match in length and thickness, but the oak board is wider than the pine board.",
    ],
    targets=[
        "Both boards have the same top surface area.",
        "The oak board has a larger top surface area.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="equal", thickness_rel="greater"),
        dict(length_rel="equal", width_rel="greater", thickness_rel="equal"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Thickness dissociation: both contexts use positive comparatives (thicker vs. wider), but only width increases top surface area.",
)
add_case(
    pair_id="S07b",
    family="area",
    skill_id="thickness_area_dissociation",
    rule="rect_top_area_eq",
    contexts=[
        "Two rectangular books match in length and width, while the green book is thinner than the red book.",
        "Two rectangular books match in width and thickness, while the green book is shorter than the red book.",
    ],
    targets=[
        "Both books have the same front cover area.",
        "The green book has a smaller front cover area.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="equal", thickness_rel="less"),
        dict(length_rel="less", width_rel="equal", thickness_rel="equal"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Negative-comparative thickness dissociation (thinner vs. shorter) on everyday front cover area.",
)
add_case(
    pair_id="S07c",
    family="area",
    skill_id="thickness_area_dissociation",
    rule="top_area_preserved_under_sanding",
    contexts=[
        "Two identical rectangular tiles lie flat. Mia sands the clay tile's bottom to make it thinner.",
        "Two identical rectangular tiles lie flat. Mia sands the clay tile's side edge to make it narrower.",
    ],
    targets=[
        "The clay tile's top area stays the same.",
        "The clay tile's top area becomes smaller.",
    ],
    evidence=[
        dict(axis_reduced="thickness"),
        dict(axis_reduced="width"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Same verb (sands) in both contexts; reducing thickness preserves top area whereas reducing width shrinks it.",
)
add_case(
    pair_id="S07d",
    family="area",
    skill_id="thickness_area_dissociation",
    rule="rect_top_area_eq",
    contexts=[
        "Both trays have rectangular inside bottoms of equal length and width. The blue tray is thicker than the gray tray.",
        "Both trays have rectangular inside bottoms of equal length. The blue tray's inside bottom is narrower than the gray tray's.",
    ],
    targets=[
        "Both trays have the same inside bottom area.",
        "The blue tray has less inside bottom area.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="equal", thickness_rel="greater"),
        dict(length_rel="equal", width_rel="less", thickness_rel="equal"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Inside-bottom dimensions determine the queried area; tray thickness is irrelevant and no cup-packing inference is required.",
)

add_control(
    "S07a", "S07e", "clause_order", "equality_first", "comparison_first",
    [
        "The oak board is thicker than the pine board, but both flat rectangular boards match in length and width.",
        "The oak board is wider than the pine board, but both flat rectangular boards match in length and thickness.",
    ],
    "Move the comparative before but and the equal dimensions after it. Keep the board targets fixed.",
)
add_control(
    "S07b", "S07f", "clause_order", "equality_first", "comparison_first",
    [
        "The green book is thinner than the red book, while both rectangular books match in length and width.",
        "The green book is shorter than the red book, while both rectangular books match in width and thickness.",
    ],
    "Move the comparative before while and the equal dimensions after it. Keep the book targets fixed.",
)

# --- S08: area / area_conservation ---
add_case(
    pair_id="S08a",
    family="area",
    skill_id="area_conservation",
    rule="area_conserved",
    contexts=[
        "Keeping matching square tiles flat with no overlap, Sam moves them all from a long row into a square.",
        "Keeping matching square tiles flat with no overlap, Sam lays them in a long row, then removes one.",
    ],
    targets=[
        "The total covered area stays the same.",
        "The total covered area becomes smaller.",
    ],
    evidence=[
        dict(operation="rearrange_nonoverlapping", queried_property="covered_area"),
        dict(operation="remove_tile", queried_property="covered_area"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="action_change",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Rearranging identical flat non-overlapping tiles preserves total area, whereas removing a tile reduces it.",
)
add_case(
    pair_id="S08b",
    family="area",
    skill_id="area_conservation",
    rule="area_conserved",
    contexts=[
        "Keeping matching square tiles flat with no overlap, Maya rearranges a row into a square, checking the covered area.",
        "Keeping matching square tiles flat with no overlap, Maya rearranges a row into a square, checking the overall length.",
    ],
    targets=[
        "That measurement stays the same.",
        "That measurement becomes smaller.",
    ],
    evidence=[
        dict(operation="rearrange_row_to_square", queried_property="covered_area"),
        dict(operation="rearrange_row_to_square", queried_property="layout_length"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="dimension_query_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Same rearrangement action in both contexts; dissociates covered area (preserved) from overall layout length (decreases).",
)
add_case(
    pair_id="S08c",
    family="area",
    skill_id="area_conservation",
    rule="area_conserved",
    contexts=[
        "Leo cuts a flat sheet of paper in half and lays both pieces flat side by side without overlap.",
        "Leo cuts a flat sheet of paper in half and throws one piece away into the trash bin.",
    ],
    targets=[
        "The remaining paper's total area stays the same.",
        "The remaining paper's total area becomes smaller.",
    ],
    evidence=[
        dict(operation="cut_keep_all_flat", queried_property="total_area"),
        dict(operation="cut_discard_piece", queried_property="total_area"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="action_change",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Both contexts include cutting the paper in half (blocking a cut->smaller shortcut); keeping both pieces flat vs. discarding one drives the contrast.",
)
add_case(
    pair_id="S08d",
    family="area",
    skill_id="area_conservation",
    rule="tile_count_area_lt",
    contexts=[
        "Using identical flat tiles with no gaps or overlap, Ana's patio uses fewer tiles than Ben's patio.",
        "Using identical flat tiles with no gaps or overlap, Ben's patio uses fewer tiles than Ana's patio.",
    ],
    targets=[
        "Ana's patio has a smaller area than Ben's patio.",
        "Ana's patio has a larger area than Ben's patio.",
    ],
    evidence=[
        dict(identical_nonoverlapping_tiles=True, tile_count_a_vs_b="less"),
        dict(identical_nonoverlapping_tiles=True, tile_count_a_vs_b="greater"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Qualitative tiling comparison with no gaps or overlap; exact word-bag swap using negative cue fewer.",
)
add_case(
    pair_id="S08e",
    family="area",
    skill_id="area_conservation",
    rule="tile_count_area_gt",
    contexts=[
        "Using identical flat tiles with no gaps or overlap, Ana's patio uses fewer tiles than Ben's patio.",
        "Using identical flat tiles with no gaps or overlap, Ben's patio uses fewer tiles than Ana's patio.",
    ],
    targets=[
        "Ben's patio has a larger area than Ana's patio.",
        "Ben's patio has a smaller area than Ana's patio.",
    ],
    evidence=[
        dict(identical_nonoverlapping_tiles=True, tile_count_a_vs_b="greater"),
        dict(identical_nonoverlapping_tiles=True, tile_count_a_vs_b="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Matched B_A target-subject twin of S08d (Ben's patio first in targets) on the same variable-swap contexts.",
)


for original, variant, direction in (("S08d", "S08f", "lt"), ("S08e", "S08g", "gt")):
    # C1 leaves Ana more tiles than Ben, so Ana covered the smaller patio.
    remaining = ("greater", "less") if direction == "lt" else ("less", "greater")
    add_control(
        original, variant, "tile_count_basis", "used", "remaining",
        [
            "Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ben has fewer left than Ana.",
            "Both tiled patios using identical packs of uniform tiles without gaps, overlaps or waste. Ana has fewer left than Ben.",
        ],
        "Fewer tiles left means more tiles laid, given equal starting packs and no waste.",
        rule=f"remaining_tiles_area_{direction}",
        evidence=[dict(equal_start=True, no_waste=True, identical_nonoverlapping_tiles=True,
                       subject_remaining_vs_other=rel) for rel in remaining],
    )

CONTROL_FIELDS = ("context_voice", "target_voice", "reference_edge", "width_comparative", "clause_order", "tile_count_basis")


def add_contrast(source_pair_id, **updates):
    """Supplement a scene while retaining the source's unchanged fields."""
    source = next(c for c in CASES if c["pair_id"] == source_pair_id)
    case = copy.deepcopy(source)
    case.update(updates, source_pair_id=source_pair_id)
    CASES.append(case)


add_contrast(
    "S01d", pair_id="S01f",
    contexts=[
        "The slate tile is narrower than the clay tile.",
        "The clay tile is narrower than the slate tile.",
    ],
    ContextDiff="variable swap", context_manipulation="role_swap", context_entity_order="swapped",
    review_note="Role-swap counterpart to S01d: narrower stays fixed while the tile roles switch.",
)
add_contrast(
    "S02a", pair_id="S02k",
    contexts=[
        "Lined up side by side at one end, the straight nail sticks out past the brass key.",
        "Lined up side by side at one end, the brass key sticks out past the straight nail.",
    ],
    ContextDiff="variable swap", context_manipulation="role_swap", context_entity_order="swapped",
    review_note="Role-swap counterpart to S02a: the shared reference and sticks-out-past observable stay fixed.",
)
add_contrast(
    "S04b", pair_id="S04f",
    contexts=[
        "Both plates are flat circles. The green plate has a larger diameter than the yellow plate.",
        "Both plates are flat circles. The yellow plate has a larger diameter than the green plate.",
    ],
    ContextDiff="variable swap", context_manipulation="role_swap", context_entity_order="swapped",
    review_note="Role-swap counterpart to S04b; retains its circumference targets and reverse-diagnostic direction.",
)
add_contrast(
    "S05c", pair_id="S05h",
    contexts=[
        "Both paper napkins are flat squares. The white napkin has a larger area than the yellow napkin.",
        "Both paper napkins are flat squares. The yellow napkin has a larger area than the white napkin.",
    ],
    ContextDiff="variable swap", context_manipulation="role_swap", context_entity_order="swapped",
    review_note="Role-swap counterpart to S05c; similar square shapes make the covering inference determinate.",
)
add_contrast(
    "S06a", pair_id="S06l",
    targets=[
        "The blue rug covers less floor area than the red rug.",
        "The red rug covers less floor area than the blue rug.",
    ],
    TargetDiff="variable swap", target_entity_order="swapped", target_template_id="relation_swap",
    review_note="Target entity-swap counterpart to S06a/g; retains the rug-width contexts and less-floor-area predicate.",
)
add_contrast(
    "S03a", pair_id="S03e", rule="assigned_action_quantity_gt",
    contexts=[
        "Both pencils start equally long. Alex turns the red pencil sideways and breaks off the blue pencil's tip.",
        "Both pencils start equally long. Alex turns the blue pencil sideways and breaks off the red pencil's tip.",
    ],
    targets=[
        "The red pencil is longer than the blue pencil.",
        "The blue pencil is longer than the red pencil.",
    ],
    evidence=[
        dict(initial_equal=True, quantity="length", subject_operation="rotate", other_operation="remove_tip"),
        dict(initial_equal=True, quantity="length", subject_operation="remove_tip", other_operation="rotate"),
    ],
    ContextDiff="variable swap", TargetDiff="variable swap", context_manipulation="action_assignment_swap",
    context_entity_order="swapped", target_entity_order="swapped", target_template_id="relation_swap",
    review_note="Both contexts contain rotation and tip removal; swap the affected pencils. Rotation preserves length, tip loss reduces it.",
)
add_contrast(
    "S07c", pair_id="S07g", rule="assigned_action_quantity_gt",
    contexts=[
        "Identical rectangular tiles lie flat. Mia sands the red tile thinner and the blue tile narrower.",
        "Identical rectangular tiles lie flat. Mia sands the blue tile thinner and the red tile narrower.",
    ],
    targets=[
        "The red tile has a larger top area than the blue tile.",
        "The blue tile has a larger top area than the red tile.",
    ],
    evidence=[
        dict(initial_equal=True, quantity="top_area", subject_operation="thin", other_operation="narrow"),
        dict(initial_equal=True, quantity="top_area", subject_operation="narrow", other_operation="thin"),
    ],
    ContextDiff="variable swap", TargetDiff="variable swap", context_manipulation="action_assignment_swap",
    context_entity_order="swapped", target_entity_order="swapped", target_template_id="relation_swap",
    review_note="Assign thinning and narrowing to opposite tiles. Thickness reduction preserves top area; width reduction shrinks it.",
)
add_contrast(
    "S08c", pair_id="S08h", rule="assigned_action_quantity_gt",
    contexts=[
        "Sam cuts identical red and blue sheets in half, keeps both red halves, and discards one blue half.",
        "Sam cuts identical red and blue sheets in half, keeps both blue halves, and discards one red half.",
    ],
    targets=[
        "The remaining red paper has more area than the blue paper.",
        "The remaining blue paper has more area than the red paper.",
    ],
    evidence=[
        dict(initial_equal=True, quantity="paper_area", subject_operation="keep_both_halves", other_operation="discard_half"),
        dict(initial_equal=True, quantity="paper_area", subject_operation="discard_half", other_operation="keep_both_halves"),
    ],
    ContextDiff="variable swap", TargetDiff="variable swap", context_manipulation="action_assignment_swap",
    context_entity_order="swapped", target_entity_order="swapped", target_template_id="relation_swap",
    review_note="Both sheets are cut; swap which retains both halves. Compare remaining material area, independent of arrangement.",
)


# Nine target entity-swap pairs preserve their source contexts and gold evidence.
TARGET_SWAP_ADDITIONS = {
    "S05i": ("S05a", [
        "The blue towel has a smaller surface area than the red towel.",
        "The red towel has a smaller surface area than the blue towel."]),
    "S05j": ("S05f", [
        "The blue towel has a smaller surface area than the red towel.",
        "The red towel has a smaller surface area than the blue towel."]),
    "S05k": ("S05c", [
        "Laid flat, the white napkin can completely cover the yellow napkin.",
        "Laid flat, the yellow napkin can completely cover the white napkin."]),
    "S05l": ("S05h", [
        "Laid flat, the white napkin can completely cover the yellow napkin.",
        "Laid flat, the yellow napkin can completely cover the white napkin."]),
    "S06m": ("S06b", [
        "Leo's tabletop has a larger top area than Maya's tabletop.",
        "Maya's tabletop has a larger top area than Leo's tabletop."]),
    "S06n": ("S06d", [
        "The gray mat is narrower than the tan mat.",
        "The tan mat is narrower than the gray mat."]),
    "S06o": ("S06f", [
        "Sam's bed has more ground space to plant flowers than Maya's.",
        "Maya's bed has more ground space to plant flowers than Sam's."]),
    "S08i": ("S08d", [
        "Ana's patio has a smaller area than Ben's patio.",
        "Ben's patio has a smaller area than Ana's patio."]),
    "S08j": ("S08f", [
        "Ana's patio has a smaller area than Ben's patio.",
        "Ben's patio has a smaller area than Ana's patio."]),
}
for pair_id, (source, targets) in TARGET_SWAP_ADDITIONS.items():
    add_contrast(source, pair_id=pair_id, targets=targets, TargetDiff="variable swap",
                 target_entity_order="swapped", target_template_id="relation_swap",
                 review_note=f"Target entity-swap counterpart to {source}; preserve the contexts and geometric or inventory inference.")
CONTROLS["S05i"] = dict(context_voice="active", matched_pair_id="S05j")
CONTROLS["S05j"] = dict(context_voice="passive", matched_pair_id="S05i")


# Context voice controls: exact targets and gold evidence stay fixed.
add_control("S07c", "S07h", "context_voice", "active", "passive", [
    "Two identical rectangular tiles lie flat. The clay tile's bottom is sanded by Mia to make it thinner.",
    "Two identical rectangular tiles lie flat. The clay tile's side edge is sanded by Mia to make it narrower.",
], "Passive sanding counterpart to S07c; the affected surface and the inferred top area are unchanged.")
add_control("S07g", "S07i", "context_voice", "active", "passive", [
    "Identical rectangular tiles lie flat. The red tile is sanded thinner and the blue tile is sanded narrower by Mia.",
    "Identical rectangular tiles lie flat. The blue tile is sanded thinner and the red tile is sanded narrower by Mia.",
], "Passive action-assignment counterpart to S07g; both thinning and narrowing remain explicit.")

# Compact active baselines allow full passive clauses within the word cap.
add_contrast("S08c", pair_id="S08k", contexts=[
    "Leo halves a flat sheet of paper and lays both pieces flat side by side without overlap.",
    "Leo halves a flat sheet of paper and throws one piece away into the trash bin.",
], review_note="Compact active baseline for the matched paper-cutting voice comparison; halving retains the original meaning.")
add_control("S08k", "S08l", "context_voice", "active", "passive", [
    "A flat sheet of paper is halved by Leo; both pieces are laid flat side by side without overlap.",
    "A flat sheet of paper is halved by Leo; one piece is thrown away into the trash bin.",
], "Passive counterpart to S08k; keeping both halves versus discarding one is unchanged.")
add_contrast("S08h", pair_id="S08m", contexts=[
    "Sam halves identical red and blue sheets, keeps both red halves, and discards one blue half.",
    "Sam halves identical red and blue sheets, keeps both blue halves, and discards one red half.",
], review_note="Compact active baseline for the assigned-paper voice comparison; both contexts still contain the same operations.")
add_control("S08m", "S08n", "context_voice", "active", "passive", [
    "Identical red and blue sheets are halved by Sam; both red halves are kept and one blue half is discarded.",
    "Identical red and blue sheets are halved by Sam; both blue halves are kept and one red half is discarded.",
], "Passive counterpart to S08m; the retained paper colors and target entity swaps are preserved.")
add_control("S08a", "S08o", "context_voice", "active", "passive", [
    "Matching square tiles are moved by Sam from a long row into a square, staying flat with no overlap.",
    "Matching square tiles are laid by Sam in a long row, staying flat with no overlap, then one is removed.",
], "Passive counterpart to S08a; both layouts explicitly stay flat with no overlap, retaining the rearrangement/removal contrast.")
add_control("S08b", "S08p", "context_voice", "active", "passive", [
    "Matching flat square tiles are rearranged by Maya from a row into a square without overlap; she checks covered area.",
    "Matching flat square tiles are rearranged by Maya from a row into a square without overlap; she checks overall length.",
], "Passive counterpart to S08b; matching square tiles stay flat without overlap, while only the queried property changes.")
add_control("S05d", "S05m", "context_voice", "active", "passive", [
    "Both coasters are flat circles. Centered underneath, the pine coaster is completely hidden by the oak coaster.",
    "Both coasters are flat circles. Centered underneath, the pine coaster is not completely hidden by the oak coaster.",
], "Passive counterpart to S05d: the pine coaster is hidden by the oak, retaining centered alignment and the equality boundary.")

for source, active, passive in (("S05c", "S05n", "S05o"), ("S05h", "S05p", "S05q")):
    add_contrast(source, pair_id=active, targets=[
        "The white napkin can completely cover the yellow napkin.",
        "The white napkin cannot completely cover the yellow napkin.",
    ], review_note=f"Compact active-target baseline for {source}; flatness is already explicit in both contexts.")
    contexts = next(c["contexts"] for c in CASES if c["pair_id"] == active)
    add_control(active, passive, "target_voice", "active", "passive", contexts,
                f"Passive-target counterpart to {active}; hold the contexts and physical covering direction fixed.",
                targets=[
                    "The yellow napkin can be completely covered by the white napkin.",
                    "The yellow napkin cannot be completely covered by the white napkin.",
                ], target_entity_order="B_A")


# Diagnostic labels describe the wording of both contexts. See ANNOTATIONS.md.
# These groups never set the answer or the weight of a pair.
# Reverse the order of the operations while preserving their assignments.
add_contrast(
    "S07g", pair_id="S07j",
    contexts=[
        "Identical rectangular tiles lie flat. Mia sands the blue tile narrower and the red tile thinner.",
        "Identical rectangular tiles lie flat. Mia sands the red tile narrower and the blue tile thinner.",
    ],
    review_note="Narrowing comes first. The tile named second retains its original top area.",
)
add_contrast(
    "S08h", pair_id="S08q",
    contexts=[
        "Sam cuts identical red and blue sheets in half, discards one blue half, and keeps both red halves.",
        "Sam cuts identical red and blue sheets in half, discards one red half, and keeps both blue halves.",
    ],
    review_note="Discarding comes first. The sheet mentioned in the second operation retains more paper.",
)
ACTION_ORDER = {"S07g": "preserving_first", "S07j": "reducing_first",
                "S08h": "preserving_first", "S08q": "reducing_first"}

add_contrast(
    "S08a", pair_id="S08r",
    contexts=[
        "Keeping matching square tiles flat without overlap, Sam rearranges a square into a longer row using the same tiles.",
        "Keeping matching square tiles flat without overlap, Sam makes a longer row by adding tiles to one end.",
    ],
    targets=["The total covered area stays the same.", "The total covered area increases."],
    evidence=[dict(operation=op, queried_property="covered_area")
              for op in ("rearrange_square_to_row", "add_tiles")],
    review_note="Both layouts grow longer. Only adding tiles increases the covered area.",
)
add_contrast(
    "S08b", pair_id="S08s",
    contexts=[
        "Keeping matching square tiles flat without overlap, Maya rearranges a square into a single row, checking the covered area.",
        "Keeping matching square tiles flat without overlap, Maya rearranges a square into a single row, checking the overall length.",
    ],
    targets=["That measurement stays the same.", "That measurement increases."],
    evidence=[dict(operation="rearrange_square_to_row", queried_property=q)
              for q in ("covered_area", "layout_length")],
    review_note="Reverse the row-to-square transformation. The row grows longer without covering more area.",
)
for pid, op, setup, change in (
    ("S08t", "stack", "Two identical sheets lie side by side on a desk. Mia stacks them neatly, checking", "decreases"),
    ("S08u", "unstack", "Two identical sheets lie stacked on a desk. Mia lays them side by side, checking", "increases"),
):
    add_case(
        pair_id=pid, family="area", skill_id="area_conservation", rule="area_conserved",
        contexts=[f"{setup} the total paper area.", f"{setup} the desk area covered."],
        targets=["That area stays the same.", f"That area {change}."],
        evidence=[dict(operation=op, queried_property=q) for q in ("total_area", "covered_area")],
        context_diff="other", target_diff="concept swap", context_manipulation="dimension_query_flip",
        inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
        review_note="Changing overlap affects desk coverage while preserving the combined area of both sheets.",
    )


ANNOTATIONS = {}


def annotate(ids, reasoning, status, cue, note):
    for pid in ids.split():
        if pid in ANNOTATIONS:
            raise ValueError(f"Duplicate annotation for {pid}")
        ANNOTATIONS[pid] = dict(reasoning_type=reasoning, inference_status=status,
                                cue_design=cue, annotation_note=note)


annotate("S01a S01b S01c", "relational_inference", "entailed", "crossed_dimensions",
         "Track the queried axis. The other comparison points the opposite way in at least one context.")
annotate("S01d", "semantic_equivalence", "entailed", "none",
         "Reversing the subjects converts wider to narrower and vice versa.")
annotate("S01e", "relational_inference", "entailed", "none",
         "Transfer the thickness comparison through equality, including the non-strict case.")
annotate("S02a S02b S02c S02d S02e S02f S02g S02h S02i S02j",
         "geometric_reasoning", "entailed", "none",
         "A common reference lets the endpoint order determine relative extent or vice versa.")

annotate("S03a S03c S03d", "conservation", "entailed", "none",
         "Rigid motion preserves the queried length. Removing material along that axis reduces it.")
annotate("S03b", "property_dissociation", "entailed", "query_switch",
         "The same rotation preserves tip-to-eraser length and reduces vertical height.")
annotate("S04a S04b S04c S04d S04e", "geometric_reasoning", "entailed", "none",
         "Radius, diameter and circumference vary together for the stated shapes.")

annotate("S05a S05b S05c S05d S05e S05f S05g", "geometric_reasoning", "entailed", "none",
         "Use planar coverage. The reverse implication relies on the specified similar shapes.")
annotate("S06a S06b S06c S06d S06f S06g S06i S06j S06k", "geometric_reasoning", "entailed", "none",
         "For rectangles with one equal axis, the other axis orders the areas.")
annotate("S06e S06h", "geometric_reasoning", "entailed", "none",
         "The stated equal paint thickness makes paint needed for a coat track the circular top area in the intended idealized setting.")
annotate("S07a S07b S07c S07e S07f", "property_dissociation", "entailed", "irrelevant_dimension",
         "Thickness does not affect the face area. Changing an in-plane extent does.")
annotate("S07d", "property_dissociation", "entailed", "irrelevant_dimension",
         "The context specifies rectangular inside-bottom dimensions, so exterior rims and cup packing do not affect the queried area.")
annotate("S08r", "conservation", "entailed", "none",
         "Lengthening a layout only increases coverage here when extra tiles are added.")
annotate("S08s", "property_dissociation", "entailed", "query_switch",
         "Spreading a square into one row increases its length but preserves covered area.")
annotate("S08t S08u", "property_dissociation", "entailed", "query_switch",
         "Count both sheets for paper area. Count overlapping desk space only once for coverage.")
annotate("S08a S08c", "conservation", "entailed", "none",
         "Keeping all the material without overlap preserves total area. Removal reduces it.")
annotate("S08b", "property_dissociation", "entailed", "query_switch",
         "Matching square tiles stay flat with no overlap; rearrangement preserves covered area while shortening the row's overall span.")
annotate("S08d S08e", "geometric_reasoning", "entailed", "none",
         "With equal tiles and no gaps or overlaps, tile count orders covered area.")
annotate("S08f S08g", "relational_inference", "entailed", "none",
         "With equal stocks and no waste, fewer tiles left means a larger covered area.")
annotate("S01f", "semantic_equivalence", "entailed", "none",
         "The tile roles switch while narrower stays fixed; the target is the converse relation.")
annotate("S02k S04f S05h S06l", "geometric_reasoning", "entailed", "none",
         "The added role or target swaps retain the source scene's geometric constraint.")
annotate("S03e S08h", "conservation", "entailed", "none",
         "Both contexts contain a preserving and a reducing action; bind each action to its affected object.")
annotate("S07g", "property_dissociation", "entailed", "irrelevant_dimension",
         "Track which tile is thinned and which is narrowed; only the in-plane change reduces top area.")

# New linguistic renderings inherit their unchanged source task's diagnosis.
for case in CASES:
    pid = case["pair_id"]
    if pid not in ANNOTATIONS:
        source = case.get("source_pair_id") or CONTROLS.get(pid, {}).get("matched_pair_id")
        if source not in ANNOTATIONS:
            raise ValueError(f"Missing annotation source for {pid}: {source}")
        ANNOTATIONS[pid] = dict(ANNOTATIONS[source])


def word_count(text):
    return len(text.split())


def normalized_word_bag(text):
    tokens = [tok.strip(".,!?;:\"'").lower() for tok in text.split()]
    return Counter(tok for tok in tokens if tok)


def contrast_design(item):
    """Separate semantic contrast designs from their equivalent wordings."""
    design = item["context_manipulation"] + "__" + item["TargetDiff"].replace(" ", "_")
    if item["rule"].startswith("remaining_tiles_area_"):
        design += "__remaining_tiles"
    return design


def rect_top_area_rel(length_rel, width_rel):
    valid = ("less", "equal", "greater")
    assert length_rel in valid and width_rel in valid
    if length_rel == "equal" and width_rel == "equal":
        return "equal"
    if length_rel in ("greater", "equal") and width_rel in ("greater", "equal"):
        return "greater"
    if length_rel in ("less", "equal") and width_rel in ("less", "equal"):
        return "less"
    raise AssertionError(f"Undetermined rectangular top area: length={length_rel}, width={width_rel}")


def supports_first(rule, e):
    if rule == "assigned_action_quantity_gt":
        assert e["initial_equal"] is True
        effects = {
            "length": {"rotate": "preserved", "remove_tip": "reduced"},
            "top_area": {"thin": "preserved", "narrow": "reduced"},
            "paper_area": {"keep_both_halves": "preserved", "discard_half": "reduced"},
        }[e["quantity"]]
        first, second = effects[e["subject_operation"]], effects[e["other_operation"]]
        assert {first, second} == {"preserved", "reduced"}
        return first == "preserved"
    if rule == "subject_lt_on_axis":
        rel = e["subject_vs_other"][e["queried_axis"]]
        assert rel in ("less", "greater")
        return rel == "less"
    if rule == "subject_gt_on_axis":
        rel = e["subject_vs_other"][e["queried_axis"]]
        assert rel in ("less", "greater")
        return rel == "greater"
    if rule == "equality_transfer_gt":
        assert e["ref_eq_target"] is True
        assert e["ref_vs_other"] in ("greater", "less_or_equal")
        return e["ref_vs_other"] == "greater"
    if rule == "dimension_preserved":
        manip = e["manipulation"]
        prop = e["property_type"]
        assert manip in ("rotate", "material_remove")
        assert prop in ("intrinsic_1d", "vertical_height")
        if manip == "rotate":
            return prop == "intrinsic_1d"
        return e["axis_affected"] != e["queried_axis"]
    if rule == "circle_scale_lt":
        assert e["shape"] in ("circle", "sphere")
        assert e["given_measure"] in ("radius", "diameter", "circumference")
        assert e["subject_vs_other"] in ("less", "greater")
        return e["subject_vs_other"] == "less"
    if rule == "circle_scale_gt":
        assert e["shape"] in ("circle", "sphere")
        assert e["given_measure"] in ("radius", "diameter", "circumference")
        assert e["subject_vs_other"] in ("less", "greater")
        return e["subject_vs_other"] == "greater"
    if rule == "circle_scale_equal":
        assert e["shape"] in ("circle", "sphere")
        assert isinstance(e["equal"], bool)
        return e["equal"]
    if rule == "cover_area_lt":
        assert e["flat_unfolded"] is True
        assert e["subject_vs_other"] in ("less", "greater")
        return e["subject_vs_other"] == "less"
    if rule == "cover_area_gt":
        assert e["flat_unfolded"] is True
        assert e["subject_vs_other"] in ("less", "greater")
        return e["subject_vs_other"] == "greater"
    if rule == "cover_strictly_greater":
        assert e["flat_unfolded"] is True
        assert e["relation"] in ("greater", "equal")
        return e["relation"] == "greater"
    if rule == "similar_shape_can_cover":
        assert e["shape"] in ("square", "circle")
        assert e["area_a_vs_b"] in ("greater", "equal", "less")
        return e["area_a_vs_b"] in ("greater", "equal")
    if rule == "similar_shape_cover_ge":
        assert e["shape"] in ("square", "circle")
        assert e["centered"] is True
        assert isinstance(e["covers_completely"], bool)
        return e["covers_completely"]
    if rule == "rect_top_area_lt":
        # Deliberately ignores thickness_rel: 2D top area depends only on length and width.
        return rect_top_area_rel(e["length_rel"], e["width_rel"]) == "less"
    if rule == "rect_top_area_gt":
        return rect_top_area_rel(e["length_rel"], e["width_rel"]) == "greater"
    if rule == "rect_top_area_eq":
        return rect_top_area_rel(e["length_rel"], e["width_rel"]) == "equal"
    if rule == "rect_width_lt_from_area":
        assert e["length_rel"] == "equal"
        assert e["area_rel"] in ("less", "greater")
        return e["area_rel"] == "less"
    if rule == "circle_area_lt":
        assert e["shape"] == "circle" and e["even_coat"] is True
        assert e["diameter_subject_vs_other"] in ("less", "greater")
        return e["diameter_subject_vs_other"] == "less"
    if rule == "circle_area_gt":
        assert e["shape"] == "circle" and e["even_coat"] is True
        assert e["diameter_subject_vs_other"] in ("less", "greater")
        return e["diameter_subject_vs_other"] == "greater"
    if rule == "top_area_preserved_under_sanding":
        assert e["axis_reduced"] in ("thickness", "width", "length")
        return e["axis_reduced"] == "thickness"
    if rule == "area_conserved":
        op = e["operation"]
        prop = e["queried_property"]
        if op in ("stack", "unstack"):
            assert prop in ("total_area", "covered_area")
            return prop == "total_area"
        if op == "rearrange_square_to_row":
            assert prop in ("covered_area", "layout_length")
            return prop == "covered_area"
        if op == "add_tiles":
            assert prop == "covered_area"
            return False
        if op == "rearrange_nonoverlapping":
            assert prop == "covered_area"
            return True
        if op == "remove_tile":
            assert prop == "covered_area"
            return False
        if op == "rearrange_row_to_square":
            assert prop in ("covered_area", "layout_length")
            return prop == "covered_area"
        if op == "cut_keep_all_flat":
            assert prop == "total_area"
            return True
        if op == "cut_discard_piece":
            assert prop == "total_area"
            return False
        raise AssertionError(f"Unknown area conservation op: {e}")
    if rule in ("remaining_tiles_area_lt", "remaining_tiles_area_gt"):
        assert e["equal_start"] is True and e["no_waste"] is True
        assert e["identical_nonoverlapping_tiles"] is True
        assert e["subject_remaining_vs_other"] in ("less", "greater")
        # Equal starting counts reverse the ordering between remaining and used tiles.
        return e["subject_remaining_vs_other"] == ("greater" if rule == "remaining_tiles_area_lt" else "less")
    if rule == "tile_count_area_lt":
        assert e["identical_nonoverlapping_tiles"] is True
        assert e["tile_count_a_vs_b"] in ("less", "greater")
        return e["tile_count_a_vs_b"] == "less"
    if rule == "tile_count_area_gt":
        assert e["identical_nonoverlapping_tiles"] is True
        assert e["tile_count_a_vs_b"] in ("less", "greater")
        return e["tile_count_a_vs_b"] == "greater"
    raise ValueError(f"Unknown rule: {rule}")


def validate(rows):
    if not rows:
        raise ValueError("Expected non-empty rows")
    seen_ids = set()
    seen_tuples = set()
    for row in rows:
        pid = row["pair_id"]
        if pid in seen_ids:
            raise ValueError(f"Duplicate pair_id: {pid}")
        seen_ids.add(pid)
        # Frozen releases before the annotations remain valid for rescoring.
        if row.get("version") == VERSION:
            if row.get("action_order") != ACTION_ORDER.get(pid):
                raise ValueError(f"Unexpected action order in {pid}")
            if pid not in ANNOTATIONS or any(row.get(k) != v for k, v in ANNOTATIONS[pid].items()):
                raise ValueError(f"Missing or inconsistent diagnostic annotation for {pid}")
            if row.get("contrast_design_id") != contrast_design(row):
                raise ValueError(f"Missing or inconsistent contrast design for {pid}")
            controls = {k: row[k] for k in (*CONTROL_FIELDS, "matched_pair_id") if k in row}
            if controls != CONTROLS.get(pid, {}):
                raise ValueError(f"Missing or inconsistent wording control for {pid}")
        if row["category"] != CATEGORY:
            raise ValueError(f"Unexpected category in {pid}: {row['category']}")
        if row["family"] not in VALID_FAMILIES:
            raise ValueError(f"Unknown family in {pid}: {row['family']}")
        skill = row.get("skill_id")
        if skill not in SKILLS or SKILLS[skill][0] != row["family"]:
            raise ValueError(f"Unknown or mismatched skill in {pid}: {skill}")
        scene = row["scenario_group_id"]
        if scene != scene_for_pair(pid) or SCENES[scene][0] != skill:
            raise ValueError(f"Scene/skill assignment mismatch in {pid}")
        if row["scene_cluster_id"] != scene:
            raise ValueError(f"Scene cluster mismatch in {pid}")
        if row["ContextDiff"] not in VALID_CONTEXT_DIFFS:
            raise ValueError(f"Unknown ContextDiff in {pid}: {row['ContextDiff']}")
        if row["TargetDiff"] not in VALID_TARGET_DIFFS:
            raise ValueError(f"Unknown TargetDiff in {pid}: {row['TargetDiff']}")
        if row["context_manipulation"] not in VALID_MANIPULATIONS:
            raise ValueError(f"Unknown context_manipulation in {pid}: {row['context_manipulation']}")
        if row["inference_direction"] not in VALID_INFERENCE_DIRECTIONS:
            raise ValueError(f"Unknown inference_direction in {pid}: {row['inference_direction']}")
        if row["context_entity_order"] not in VALID_ENTITY_ORDERS:
            raise ValueError(f"Unknown context_entity_order in {pid}: {row['context_entity_order']}")
        if row["target_entity_order"] not in VALID_ENTITY_ORDERS:
            raise ValueError(f"Unknown target_entity_order in {pid}: {row['target_entity_order']}")
        if row["evidence_type"] not in VALID_EVIDENCE_TYPES:
            raise ValueError(f"Unknown evidence_type in {pid}: {row['evidence_type']}")
        if [row["correct_target_for_context1"], row["correct_target_for_context2"]] != ["Target1", "Target2"]:
            raise ValueError(f"Expected C1/T1 and C2/T2 alignment in {pid}")

        c1, c2 = row["Context1"], row["Context2"]
        t1, t2 = row["Target1"], row["Target2"]
        if c1 == c2 or t1 == t2:
            raise ValueError(f"Identical contexts or targets in {pid}")
        if any(ch.isdigit() for ch in (c1 + c2 + t1 + t2)):
            raise ValueError(f"Digits are disallowed in qualitative size suite ({pid})")
        c1_w, c2_w = word_count(c1), word_count(c2)
        t1_w, t2_w = word_count(t1), word_count(t2)
        if row["context1_words"] != c1_w or row["context2_words"] != c2_w:
            raise ValueError(f"Recorded context word counts mismatch in {pid}")
        if c1_w > MAX_CONTEXT_WORDS or c2_w > MAX_CONTEXT_WORDS:
            raise ValueError(f"Context exceeds {MAX_CONTEXT_WORDS}-word cap in {pid}: {c1_w}, {c2_w}")
        if abs(c1_w - c2_w) > MAX_CONTEXT_WORD_DIFF:
            raise ValueError(f"Context length gap exceeds {MAX_CONTEXT_WORD_DIFF} words in {pid}: {c1_w} vs {c2_w}")
        if t1_w > MAX_TARGET_WORDS or t2_w > MAX_TARGET_WORDS:
            raise ValueError(f"Target exceeds {MAX_TARGET_WORDS}-word cap in {pid}: {t1_w}, {t2_w}")
        if abs(t1_w - t2_w) > MAX_TARGET_WORD_DIFF:
            raise ValueError(f"Target length gap exceeds {MAX_TARGET_WORD_DIFF} words in {pid}: {t1_w} vs {t2_w}")

        if row["ContextDiff"] == "variable swap":
            if normalized_word_bag(c1) != normalized_word_bag(c2):
                raise ValueError(f"Context variable swap must preserve word bag in {pid}: {c1!r} vs {c2!r}")
        if row["TargetDiff"] == "variable swap":
            b1 = normalized_word_bag(t1)
            b2 = normalized_word_bag(t2)
            for bag in (b1, b2):
                bag["be"] = bag.pop("is", 0) + bag.pop("are", 0)
            if b1 != b2:
                raise ValueError(f"Target variable swap must preserve word bag in {pid}: {t1!r} vs {t2!r}")

        if not supports_first(row["rule"], row["gold1"]["evidence"]):
            raise ValueError(f"gold1 does not support Target1 in {pid}")
        if supports_first(row["rule"], row["gold2"]["evidence"]):
            raise ValueError(f"gold2 unexpectedly supports Target1 in {pid}")

        key = (c1, c2, t1, t2)
        if key in seen_tuples:
            raise ValueError(f"Duplicate pair tuple in {pid}")
        seen_tuples.add(key)

    scenario_families = {}
    for row in rows:
        sg = row["scenario_group_id"]
        if sg in scenario_families and scenario_families[sg] != row["family"]:
            raise ValueError(f"Scenario {sg} spans multiple families")
        scenario_families[sg] = row["family"]


def build():
    missing_or_stale = {c["pair_id"] for c in CASES} ^ set(ANNOTATIONS)
    if missing_or_stale:
        raise ValueError(f"Check annotation coverage for {sorted(missing_or_stale)}")
    rows = []
    for c in CASES:
        judgments = [supports_first(c["rule"], e) for e in c["evidence"]]
        assert sorted(judgments) == [False, True], c["pair_id"]
        order = [judgments.index(True), judgments.index(False)]
        c1, c2 = c["contexts"][order[0]], c["contexts"][order[1]]
        t1, t2 = c["targets"][0], c["targets"][1]
        scene = scene_for_pair(c["pair_id"])
        row = dict(
            pair_id=c["pair_id"],
            Domain=DOMAIN,
            version=VERSION,
            review_status="pending_human_review",
            category=c["category"],
            family=c["family"],
            skill_id=c["skill_id"],
            scenario_group_id=scene,
            scene_cluster_id=scene,
            contrast_design_id=contrast_design(c),
            rule=c["rule"],
            Context1=c1,
            Context2=c2,
            Target1=t1,
            Target2=t2,
            correct_target_for_context1="Target1",
            correct_target_for_context2="Target2",
            ContextDiff=c["ContextDiff"],
            TargetDiff=c["TargetDiff"],
            context_manipulation=c["context_manipulation"],
            inference_direction=c["inference_direction"],
            context_entity_order=c["context_entity_order"],
            target_entity_order=c["target_entity_order"],
            target_template_id=c["target_template_id"],
            evidence_type=c["evidence_type"],
            polarity_id=c["polarity_id"],
            context1_words=word_count(c1),
            context2_words=word_count(c2),
            target1_words=word_count(t1),
            target2_words=word_count(t2),
            gold1=dict(evidence=c["evidence"][order[0]], correct_target="Target1"),
            gold2=dict(evidence=c["evidence"][order[1]], correct_target="Target2"),
            review_note=c["review_note"],
            **ANNOTATIONS[c["pair_id"]],
            **CONTROLS.get(c["pair_id"], {}),
        )
        if "source_pair_id" in c:
            row["source_pair_id"] = c["source_pair_id"]
        if c["pair_id"] in ACTION_ORDER:
            row["action_order"] = ACTION_ORDER[c["pair_id"]]
        rows.append(row)
    validate(rows)
    return rows


def render_review(rows):
    families = {}
    for row in rows:
        families.setdefault(row["family"], []).append(row)
    scenarios = len({row["scenario_group_id"] for row in rows})
    variant_counts = Counter(row["scenario_group_id"] for row in rows)
    lines = [
        f"# Physical relations — qualitative size ({len(rows)} minimal pairs)",
        "",
        "Tests whether a model tracks **qualitative linear extent and 2D surface area** "
        "from physical observables and geometric relations "
        "without digits, unit conversions, or area/volume multiplication.",
        "",
        f"Currently implements **{len(families)} principles (`family`)**, **{len({r['skill_id'] for r in rows})} skills**, "
        f"and **{scenarios} scenes (`scenario_group_id`)**, "
        f"with {min(variant_counts.values())}–{max(variant_counts.values())} wording/contrast variants per scenario "
        "(volume and capacity remain planned).",
        f"Constraints: contexts <= {MAX_CONTEXT_WORDS} words (|C1-C2| <= {MAX_CONTEXT_WORD_DIFF}), "
        f"targets <= {MAX_TARGET_WORDS} words (|T1-T2| <= {MAX_TARGET_WORD_DIFF}), qualitative only (no digits).",
        "",
        "Context1 supports Target1; Context2 supports Target2. Human wording review is pending.",
        "See the [annotation guide](../../ANNOTATIONS.md) for the provisional reasoning, support and cue labels.",
        "",
        f"## Active principles ({len(families)})",
        "",
        "| Principle (`family`) | What it tests | Scenarios | Pairs |",
        "| --- | --- | ---: | ---: |",
    ]
    for family, family_rows in families.items():
        fam_scenarios = sorted({r["scenario_group_id"] for r in family_rows})
        lines.append(
            f"| `{family}` | {FAMILY_DESCRIPTIONS[family]} | {len(fam_scenarios)} | {len(family_rows)} |"
        )
    lines.append("")
    lines += [
        "## Skill weighting", "",
        "Equal family weights, then equal skills within each family, then equal scenes within each skill, "
        "then equal contrast designs within each scene, then equal paired variants within each design. "
        "Both directional judgments receive equal weight; ties are incorrect.",
        "", "| Family | Skill | What it tests | Scenes | Pairs | Share of size score |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for skill, (family, description) in SKILLS.items():
        skill_rows = [r for r in rows if r["skill_id"] == skill]
        if not skill_rows:
            continue
        family_skills = {r["skill_id"] for r in families[family]}
        share = 1 / len(families) / len(family_skills)
        lines.append(
            f"| `{family}` | `{skill}` | {description} | "
            f"{len({r['scenario_group_id'] for r in skill_rows})} | {len(skill_rows)} | {share:.2%} |"
        )
    lines.append("")
    for family, family_rows in families.items():
        fam_scenarios = sorted({r["scenario_group_id"] for r in family_rows})
        lines += [f"## Family: `{family}` ({len(fam_scenarios)} scenarios, {len(family_rows)} pairs)", ""]
        for row in family_rows:
            meta = (
                f"skill=`{row['skill_id']}` | "
                f"`{row['scenario_group_id']}` | "
                f"design=`{row['contrast_design_id']}` | "
                f"ContextDiff=`{row['ContextDiff']}` | "
                f"TargetDiff=`{row['TargetDiff']}` | "
                f"manip=`{row['context_manipulation']}` | "
                f"dir=`{row['inference_direction']}` | "
                f"words=C:{row['context1_words']}/{row['context2_words']}, T:{row['target1_words']}/{row['target2_words']}"
            )
            if "matched_pair_id" in row:
                field = next(k for k in CONTROL_FIELDS if k in row)
                meta += f" | {field}=`{row[field]}` | matched=`{row['matched_pair_id']}`"
            if "source_pair_id" in row:
                meta += f" | source=`{row['source_pair_id']}`"
            if "action_order" in row:
                meta += f" | action_order=`{row['action_order']}`"
            lines += [
                f"### {row['pair_id']} ({meta})",
                "",
                f"**Context1:** {row['Context1']}",
                "",
                f"**Context2:** {row['Context2']}",
                "",
                f"**Target1:** {row['Target1']}",
                "",
                f"**Target2:** {row['Target2']}",
                "",
                f"Review: {row['review_note']}",
                "",
                f"**Diagnostics** · `{row['reasoning_type']}` · `{row['inference_status']}` · "
                f"`{row['cue_design']}` — {row['annotation_note']}",
                "",
            ]
    return "\n".join(lines)


def main():
    rows = build()
    OUT.mkdir(exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (OUT / "pairs.jsonl").write_text(payload, encoding="utf-8")
    (OUT / "review.md").write_text(render_review(rows), encoding="utf-8")
    manifest = dict(
        version=VERSION,
        category=CATEGORY,
        pairs=len(rows),
        scenarios=len({r["scenario_group_id"] for r in rows}),
        families=dict(Counter(r["family"] for r in rows)),
        skills={
            skill: dict(
                family=family,
                description=description,
                scenes=len({r["scenario_group_id"] for r in rows if r["skill_id"] == skill}),
                pairs=sum(r["skill_id"] == skill for r in rows),
                weight_share=1 / len({r["family"] for r in rows})
                / len({r["skill_id"] for r in rows if r["family"] == family}),
            )
            for skill, (family, description) in SKILLS.items()
            if any(r["skill_id"] == skill for r in rows)
        },
        hierarchy_levels=["category", "family", "skill_id", "scenario_group_id", "contrast_design_id", "pair_id"],
        weighting="Equal families -> skills within family -> scenes within skill -> contrast designs within scene -> paired variants within design",
        contrast_designs=dict(Counter(r["contrast_design_id"] for r in rows)),
        context_diffs=dict(Counter(r["ContextDiff"] for r in rows)),
        target_diffs=dict(Counter(r["TargetDiff"] for r in rows)),
        inference_directions=dict(Counter(r["inference_direction"] for r in rows)),
        diagnostic_counts={field: dict(Counter(r[field] for r in rows if field in r))
                           for field in ("reasoning_type", "inference_status", "cue_design", "action_order", *CONTROL_FIELDS)},
        distinct_context_texts=len({r[f"Context{c}"] for r in rows for c in (1, 2)}),
        max_context_words=max(max(r["context1_words"], r["context2_words"]) for r in rows),
        max_target_words=max(max(r["target1_words"], r["target2_words"]) for r in rows),
        status="in_progress_1d_extent_and_area_implemented",
        source="New custom cases; official EWoK physical-relations items were not consulted.",
        pairs_sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(rows)} size pairs across {manifest['scenarios']} scenarios and {len(manifest['families'])} families.")


if __name__ == "__main__":
    main()
