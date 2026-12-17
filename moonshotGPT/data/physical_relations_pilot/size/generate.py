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
VERSION = "0.12-size-updates-pilot"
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
    "volume": (
        "Qualitative three-dimensional occupied space and interior capacity: controlled prism/cylinder/similar-shape "
        "scaling, pouring and unit-filling capacity observables, liquid/clay/slicing/cube conservation, and "
        "dissociations from wall thickness, surface area, container height, weight, and fill fraction."
    ),
    "capacity": "Qualitative interior volume available to hold contents (merged into volume for v0.9).",
}
# Skills define the scoring strata; sub-scenarios, scenes, and wording variants share their weight.
SKILLS = {
    "axis_comparison": ("1d_extent", "Track comparative relations along the queried axis."),
    "alignment": ("1d_extent", "Infer linear extent from endpoints aligned to a shared reference."),
    "length_invariance": ("1d_extent", "Track changes and conservation of length, width, height and overall size."),
    "circular_extent_relations": ("1d_extent", "Relate radius, diameter, and circumference qualitatively."),
    "covering_area": ("area", "Infer area from complete covering and predict covering for similar shapes."),
    "dimension_area": ("area", "Relate in-plane dimensions to area with other dimensions controlled."),
    "thickness_area_dissociation": ("area", "Separate thickness changes from changes to surface area."),
    "area_conservation": ("area", "Track area under tiling, rearrangement, cutting, and removal."),
    "dimension_volume": ("volume", "Relate 3D dimensions and similar shapes to volume with other axes controlled."),
    "capacity_and_transfer": ("volume", "Infer capacity and liquid depth from pouring, overflow, cross-section, and unit filling."),
    "volume_conservation": ("volume", "Track volume under liquid transfer, reshaping, slicing, and cube restacking."),
    "volume_dissociation": ("volume", "Separate volume from wall thickness, surface area, container height, weight, and fill fraction."),
}
# Explicit assignments keep matched target-subject variants in the same everyday scene.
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
    "snowball_jar_opening": ("length_invariance", ("S03f", "S03g")),
    "doll_sweater_width": ("length_invariance", ("S03h", "S03i")),
    "doll_skirt_length": ("length_invariance", ("S03j",)),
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
    # Volume everyday scenes (27 scenes grouped under 15 balanced sub-scenarios).
    "walnut_birch_blocks": ("dimension_volume", ("S09a", "S09b", "S09e", "S09f", "S09r")),
    "ivory_green_soap_bars": ("dimension_volume", ("S09c",)),
    "slate_marble_slabs": ("dimension_volume", ("S09d",)),
    "brass_copper_prisms": ("dimension_volume", ("S09g",)),
    "wax_candles": ("dimension_volume", ("S09h", "S09i", "S09q")),
    "wooden_dowels": ("dimension_volume", ("S09j",)),
    "metal_rods": ("dimension_volume", ("S09k",)),
    "steel_granite_cubes": ("dimension_volume", ("S09l",)),
    "amber_cobalt_spheres": ("dimension_volume", ("S09m", "S09p")),
    "bronze_iron_cubes": ("dimension_volume", ("S09n", "S09o")),
    "yellow_teal_mugs": ("capacity_and_transfer", ("S10a", "S10b")),
    "pitcher_jug_lemonade": ("capacity_and_transfer", ("S10c", "S10d")),
    "bottle_carafe_pour": ("capacity_and_transfer", ("S10e",)),
    "thermos_kettle_headroom": ("capacity_and_transfer", ("S10f",)),
    "rectangular_water_tanks": ("capacity_and_transfer", ("S10g", "S10h", "S10i", "S10o", "S10p")),
    "straight_jar_broth": ("capacity_and_transfer", ("S10j",)),
    "broth_pot_ladles": ("capacity_and_transfer", ("S10k", "S10l", "S10m")),
    "cube_carton_packing": ("capacity_and_transfer", ("S10n",)),
    "juice_leftover_conservation": ("volume_conservation", ("S11a", "S11b", "S11q")),
    "milk_jar_depth_query": ("volume_conservation", ("S11c", "S11d")),
    "clay_ball_flatten_discard": ("volume_conservation", ("S11e", "S11f", "S11g")),
    "clay_ball_roll_rod": ("volume_conservation", ("S11h",)),
    "butter_slice_keep_discard": ("volume_conservation", ("S11i", "S11j")),
    "butter_assigned_slicing": ("volume_conservation", ("S11k", "S11p")),
    "wooden_cube_tower_slab": ("volume_conservation", ("S11l", "S11m", "S11n", "S11o")),
    "oak_pine_box_walls": ("volume_dissociation", ("S12a", "S12b", "S12c", "S12o")),
    "wax_block_cut_surface": ("volume_dissociation", ("S12d", "S12e")),
    "silver_black_tin_cans": ("volume_dissociation", ("S12f", "S12g")),
    "olive_gold_tin_cans": ("volume_dissociation", ("S12h", "S12p", "S12q")),
    "submerged_metal_spheres": ("volume_dissociation", ("S12i", "S12j", "S12k", "S12n", "S12r")),
    "cider_glass_pitcher_fullness": ("volume_dissociation", ("S12l", "S12m")),
}
# Sub-scenarios balance distinct physical sub-mechanisms within each skill while preserving
# per-scene inspection. Earlier 1d_extent and area scenes map 1-to-1 to themselves.
SCENE_SUBSCENARIOS = {
    "snowball_jar_opening": "size_change_against_fixed_reference",
    "doll_sweater_width": "size_change_against_fixed_reference",
    "doll_skirt_length": "size_change_against_fixed_reference",
    "walnut_birch_blocks": "prism_dimensions",
    "ivory_green_soap_bars": "prism_dimensions",
    "slate_marble_slabs": "prism_dimensions",
    "brass_copper_prisms": "prism_dimensions",
    "wax_candles": "cylinder_dimensions",
    "wooden_dowels": "cylinder_dimensions",
    "metal_rods": "cylinder_dimensions",
    "steel_granite_cubes": "similar_3d_shapes",
    "amber_cobalt_spheres": "similar_3d_shapes",
    "bronze_iron_cubes": "similar_3d_shapes",
    "yellow_teal_mugs": "pour_transfer",
    "pitcher_jug_lemonade": "pour_transfer",
    "bottle_carafe_pour": "pour_transfer",
    "thermos_kettle_headroom": "pour_transfer",
    "rectangular_water_tanks": "depth_compensation",
    "straight_jar_broth": "depth_compensation",
    "broth_pot_ladles": "unit_filling",
    "cube_carton_packing": "unit_filling",
    "juice_leftover_conservation": "liquid_pour_conservation",
    "milk_jar_depth_query": "liquid_pour_conservation",
    "clay_ball_flatten_discard": "clay_reshaping",
    "clay_ball_roll_rod": "clay_reshaping",
    "butter_slice_keep_discard": "butter_block_slicing",
    "butter_assigned_slicing": "butter_block_slicing",
    "wooden_cube_tower_slab": "cube_restacking",
    "oak_pine_box_walls": "wall_thickness_capacity",
    "wax_block_cut_surface": "volume_vs_surface_area",
    "silver_black_tin_cans": "container_height_vs_liquid",
    "olive_gold_tin_cans": "container_height_vs_liquid",
    "submerged_metal_spheres": "weight_vs_displacement",
    "cider_glass_pitcher_fullness": "fullness_vs_liquid_volume",
}


def scene_for_pair(pair_id):
    matches = [scene for scene, (_, ids) in SCENES.items() if pair_id in ids]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one scene assignment for {pair_id}")
    return matches[0]


def subscenario_for_scene(scene):
    return SCENE_SUBSCENARIOS.get(scene, scene)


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
    "quantity_change",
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
    if variant in CONTROLS:
        raise ValueError(f"Duplicate control assignment for {variant}")
    if original in CONTROLS:
        existing = CONTROLS[original]
        if field in existing:
            raise ValueError(f"Duplicate control field {field} for {original}")
        existing[field] = before
        if "matched_pair_ids" in existing:
            existing["matched_pair_ids"].append(variant)
        else:
            existing["matched_pair_ids"] = [existing.pop("matched_pair_id"), variant]
    else:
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

CONTROL_FIELDS = (
    "context_voice", "target_voice", "reference_edge", "width_comparative",
    "clause_order", "time_order", "tile_count_basis",
    "height_comparative", "wall_comparative", "ladle_count_basis",
    "pour_target_form", "cue_alignment", "synonym_predicate",
)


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
ACTION_ORDER = {
    "S07g": "preserving_first", "S07j": "reducing_first",
    "S08h": "preserving_first", "S08q": "reducing_first",
    "S11e": "preserving_first", "S11f": "reducing_first",
    "S11k": "preserving_first", "S11p": "reducing_first",
}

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


# =============================================================================
# Volume family (v0.9): 4 skills, 15 balanced sub-scenarios, 27 everyday scenes, 56 pairs.
# =============================================================================

# --- S09: volume / dimension_volume ---
add_case(
    pair_id="S09a", family="volume", skill_id="dimension_volume", rule="prism_volume_lt",
    contexts=[
        "Two solid rectangular blocks share the same length and width. The walnut block is taller than the birch block.",
        "Two solid rectangular blocks share the same length and width. The birch block is taller than the walnut block.",
    ],
    targets=[
        "The birch block's volume is smaller than the walnut block's.",
        "The birch block's volume is larger than the walnut block's.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="equal", height_rel="less"),
        dict(length_rel="equal", width_rel="equal", height_rel="greater"),
    ],
    context_diff="variable swap", target_diff="concept swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Rectangular prism height scaling with equal length and width; exact word-bag swap and reversed target subject.",
)
add_case(
    pair_id="S09b", family="volume", skill_id="dimension_volume", rule="prism_volume_gt",
    contexts=[
        "Two solid rectangular blocks share the same length and width. The walnut block is taller than the birch block.",
        "Two solid rectangular blocks share the same length and width. The birch block is taller than the walnut block.",
    ],
    targets=[
        "The walnut block's volume is larger than the birch block's.",
        "The walnut block's volume is smaller than the birch block's.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="equal", height_rel="greater"),
        dict(length_rel="equal", width_rel="equal", height_rel="less"),
    ],
    context_diff="variable swap", target_diff="concept swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Matched A_B target-subject twin of S09a on identical walnut/birch contexts.",
)
add_case(
    pair_id="S09c", family="volume", skill_id="dimension_volume", rule="prism_volume_gt",
    contexts=[
        "The ivory bar is thinner than the green bar; these two solid rectangular soap bars match in length and height.",
        "The green bar is thinner than the ivory bar; these two solid rectangular soap bars match in length and height.",
    ],
    targets=[
        "The green bar contains more soap than the ivory bar.",
        "The ivory bar contains more soap than the green bar.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="greater", height_rel="equal"),
        dict(length_rel="equal", width_rel="less", height_rel="equal"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Comparison-first rectangular scaling with exact word-bag swaps in contexts and targets; thinner maps to more soap on the other bar.",
)
add_case(
    pair_id="S09d", family="volume", skill_id="dimension_volume", rule="prism_axis_lt_from_volume",
    contexts=[
        "For two solid rectangular slabs of equal length and width, the slate slab occupies less space than the marble slab.",
        "For two solid rectangular slabs of equal length and width, the slate slab occupies more space than the marble slab.",
    ],
    targets=[
        "The slate slab is thinner than the marble slab.",
        "The slate slab is thicker than the marble slab.",
    ],
    evidence=[
        dict(other_axes_equal=True, volume_rel="less"),
        dict(other_axes_equal=True, volume_rel="greater"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="polarity_flip",
    inference_direction="reverse_diagnostic", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse diagnostic: equal length and width plus comparative volume determines comparative thickness.",
)
add_control(
    "S09a", "S09e", "clause_order", "equality_first", "comparison_first",
    [
        "The walnut block is taller than the birch block; these two solid rectangular blocks share equal length and width.",
        "The birch block is taller than the walnut block; these two solid rectangular blocks share equal length and width.",
    ],
    "Matched clause-order counterpart to S09a placing the height comparison before the matching length and width.",
)
add_control(
    "S09a", "S09f", "height_comparative", "taller", "shorter",
    [
        "Two solid rectangular blocks share the same length and width. The birch block is shorter than the walnut block.",
        "Two solid rectangular blocks share the same length and width. The walnut block is shorter than the birch block.",
    ],
    "Matched comparative-polarity counterpart to S09a replacing taller with shorter and reversing subjects.",
)
add_case(
    pair_id="S09g", family="volume", skill_id="dimension_volume", rule="prism_volume_gt",
    contexts=[
        "The brass prism is shorter than the copper prism, while the two solid upright prisms share equal base area.",
        "The copper prism is shorter than the brass prism, while the two solid upright prisms share equal base area.",
    ],
    targets=[
        "The copper prism occupies more space than the brass prism.",
        "The brass prism occupies more space than the copper prism.",
    ],
    evidence=[
        dict(base_area_rel="equal", height_rel="greater"),
        dict(base_area_rel="equal", height_rel="less"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Bridges 2D base area to 3D prism volume; exact word-bag swap in contexts and targets.",
)
add_case(
    pair_id="S09h", family="volume", skill_id="dimension_volume", rule="cylinder_volume_lt",
    contexts=[
        "Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is wider than Ben's candle.",
        "Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is wider than Ana's candle.",
    ],
    targets=[
        "Ben's candle takes up less space than Ana's candle.",
        "Ben's candle takes up more space than Ana's candle.",
    ],
    evidence=[
        dict(diameter_rel="less", height_rel="equal"),
        dict(diameter_rel="greater", height_rel="equal"),
    ],
    context_diff="variable swap", target_diff="concept swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Cylindrical diameter scaling with equal height and reversed target subject.",
)
add_case(
    pair_id="S09i", family="volume", skill_id="dimension_volume", rule="cylinder_volume_gt",
    contexts=[
        "Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is wider than Ben's candle.",
        "Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is wider than Ana's candle.",
    ],
    targets=[
        "Ana's candle takes up more space than Ben's candle.",
        "Ana's candle takes up less space than Ben's candle.",
    ],
    evidence=[
        dict(diameter_rel="greater", height_rel="equal"),
        dict(diameter_rel="less", height_rel="equal"),
    ],
    context_diff="variable swap", target_diff="concept swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Matched A_B target-subject twin of S09h on identical candle contexts.",
)
add_case(
    pair_id="S09j", family="volume", skill_id="dimension_volume", rule="cylinder_volume_gt",
    contexts=[
        "Matching in diameter, the solid cylindrical cedar dowel is longer than the solid cylindrical ash dowel.",
        "Matching in diameter, the solid cylindrical ash dowel is longer than the solid cylindrical cedar dowel.",
    ],
    targets=[
        "The cedar dowel takes up more room than the ash dowel.",
        "The ash dowel takes up more room than the cedar dowel.",
    ],
    evidence=[
        dict(diameter_rel="equal", height_rel="greater"),
        dict(diameter_rel="equal", height_rel="less"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Cylindrical length scaling with equal diameter; exact word-bag swap in both contexts and targets.",
)
add_case(
    pair_id="S09k", family="volume", skill_id="dimension_volume", rule="cylinder_diameter_lt_from_volume",
    contexts=[
        "Two solid cylindrical metal rods share equal length, and the brass rod occupies less space than the steel rod.",
        "Two solid cylindrical metal rods share equal length, and the brass rod occupies more space than the steel rod.",
    ],
    targets=[
        "The brass rod is narrower than the steel rod.",
        "The brass rod is wider than the steel rod.",
    ],
    evidence=[
        dict(height_rel="equal", volume_rel="less"),
        dict(height_rel="equal", volume_rel="greater"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="polarity_flip",
    inference_direction="reverse_diagnostic", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse diagnostic: equal cylinder length plus comparative volume orders diameter.",
)
add_case(
    pair_id="S09l", family="volume", skill_id="dimension_volume", rule="similar_3d_scale_gt_boundary",
    contexts=[
        "The solid steel cube is larger in volume than the solid granite cube.",
        "The solid steel cube is not larger in volume than the solid granite cube.",
    ],
    targets=[
        "The steel cube's edges are longer than the granite cube's.",
        "The steel cube's edges are no longer than the granite cube's.",
    ],
    evidence=[
        dict(shape="cube", given_measure="volume", subject_vs_other="greater"),
        dict(shape="cube", given_measure="volume", subject_vs_other="less_or_equal"),
    ],
    context_diff="negation", target_diff="concept swap", context_manipulation="negation",
    inference_direction="reverse_diagnostic", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Similar 3D cube reverse inference with boundary-safe negation (no longer than includes equality).",
)
add_case(
    pair_id="S09m", family="volume", skill_id="dimension_volume", rule="similar_3d_scale_gt",
    contexts=[
        "The solid amber glass sphere is wider across than the solid cobalt glass sphere.",
        "The solid cobalt glass sphere is wider across than the solid amber glass sphere.",
    ],
    targets=[
        "The amber sphere occupies more space than the cobalt sphere.",
        "The cobalt sphere occupies more space than the amber sphere.",
    ],
    evidence=[
        dict(shape="sphere", given_measure="diameter", subject_vs_other="greater"),
        dict(shape="sphere", given_measure="diameter", subject_vs_other="less"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Uniform 3D sphere diameter-to-volume scaling; exact word-bag swap in both contexts and targets.",
)
add_case(
    pair_id="S09n", family="volume", skill_id="dimension_volume", rule="similar_3d_scale_lt",
    contexts=[
        "The solid bronze cube's edges are shorter than the solid iron cube's edges.",
        "The solid bronze cube's edges are longer than the solid iron cube's edges.",
    ],
    targets=[
        "The bronze cube takes up less space than the iron cube.",
        "The bronze cube takes up more space than the iron cube.",
    ],
    evidence=[
        dict(shape="cube", given_measure="edge", subject_vs_other="less"),
        dict(shape="cube", given_measure="edge", subject_vs_other="greater"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="polarity_flip",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Forward cube edge-to-volume scaling.",
)
add_contrast(
    "S09n", pair_id="S09o",
    targets=[
        "The iron cube takes up more space than the bronze cube.",
        "The bronze cube takes up more space than the iron cube.",
    ],
    TargetDiff="variable swap", target_entity_order="swapped", target_template_id="relation_swap",
    review_note="Target entity-swap counterpart to S09n preserving the cube edge contexts and gold evidence.",
)

# --- S10: volume / capacity_and_transfer ---
add_case(
    pair_id="S10a", family="volume", skill_id="capacity_and_transfer", rule="pour_capacity_gt",
    contexts=[
        "Pouring tea from the yellow mug fills the empty teal mug with tea left over.",
        "Pouring tea from the teal mug fills the empty yellow mug with tea left over.",
    ],
    targets=[
        "The yellow mug holds more tea than the teal mug.",
        "The teal mug holds more tea than the yellow mug.",
    ],
    evidence=[
        dict(outcome="fills_target_with_source_leftover", target_started_empty=True, subject_is="source"),
        dict(outcome="fills_target_with_source_leftover", target_started_empty=True, subject_is="target"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Empty-to-full transfer leaving liquid in the source strictly entails larger source capacity; exact word-bag swap.",
)
add_contrast(
    "S10a", pair_id="S10b", rule="pour_capacity_lt",
    targets=[
        "The teal mug holds less tea than the yellow mug.",
        "The teal mug holds more tea than the yellow mug.",
    ],
    evidence=[
        dict(outcome="fills_target_with_source_leftover", target_started_empty=True, subject_is="target"),
        dict(outcome="fills_target_with_source_leftover", target_started_empty=True, subject_is="source"),
    ],
    TargetDiff="concept swap", target_entity_order="B_A", target_template_id="relation_antonym",
    review_note="Concept-swap counterpart to S10a fixing the teal mug as target subject.",
)
add_case(
    pair_id="S10c", family="volume", skill_id="capacity_and_transfer", rule="pour_all_fits",
    contexts=[
        "The glass pitcher holds less lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.",
        "The glass pitcher holds more lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.",
    ],
    targets=[
        "All the lemonade fits inside the metal jug.",
        "Not all the lemonade fits inside the metal jug.",
    ],
    evidence=[
        dict(source_started_full=True, target_started_empty=True, slow_pour=True, source_vs_target="less"),
        dict(source_started_full=True, target_started_empty=True, slow_pour=True, source_vs_target="greater"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="polarity_flip",
    inference_direction="reverse_diagnostic", context_entity_order="A_B", target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Reverse diagnostic predicting pour fit from relative container capacities.",
)
add_control(
    "S10c", "S10d", "pour_target_form", "fits_not_all", "stays_overflows",
    [
        "The glass pitcher holds less lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.",
        "The glass pitcher holds more lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.",
    ],
    "Matched negation-free target wording counterpart to S10c using stays inside versus overflows.",
    targets=[
        "The lemonade stays inside the metal jug.",
        "The lemonade overflows the metal jug.",
    ],
)
add_case(
    pair_id="S10e", family="volume", skill_id="capacity_and_transfer", rule="pour_capacity_lt",
    contexts=[
        "When Sam slowly empties the full amber bottle into the empty clear carafe, the carafe overflows.",
        "When Sam slowly empties the full amber bottle into the empty clear carafe, the carafe does not overflow.",
    ],
    targets=[
        "The clear carafe holds less than the amber bottle.",
        "The clear carafe holds no less than the amber bottle.",
    ],
    evidence=[
        dict(outcome="overflows", source_started_full=True, target_started_empty=True, slow_pour=True, subject_is="target"),
        dict(outcome="no_overflow", source_started_full=True, target_started_empty=True, slow_pour=True, subject_is="target"),
    ],
    context_diff="negation", target_diff="concept swap", context_manipulation="negation",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Boundary-safe overflow negation: not overflowing entails capacity at least as large as the full source.",
)
add_case(
    pair_id="S10f", family="volume", skill_id="capacity_and_transfer", rule="pour_capacity_gt",
    contexts=[
        "Without spilling, emptying the full blue thermos fails to fill the empty white kettle.",
        "Without spilling, emptying the full white kettle fails to fill the empty blue thermos.",
    ],
    targets=[
        "The white kettle holds more than the blue thermos.",
        "The blue thermos holds more than the white kettle.",
    ],
    evidence=[
        dict(outcome="source_emptied_leaves_target_headroom", source_started_full=True, target_started_empty=True, no_spill=True, subject_is="target"),
        dict(outcome="source_emptied_leaves_target_headroom", source_started_full=True, target_started_empty=True, no_spill=True, subject_is="source"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Headroom mirror of overflow: emptying a full vessel without spilling and failing to fill an empty target entails larger target capacity.",
)
add_case(
    pair_id="S10g", family="volume", skill_id="capacity_and_transfer", rule="equal_liquid_depth_lt",
    contexts=[
        "Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.",
        "Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.",
    ],
    targets=[
        "The water is shallower in tank A than in tank B.",
        "The water is deeper in tank A than in tank B.",
    ],
    evidence=[
        dict(equal_liquid=True, upright_uniform_walls=True, subject_base_vs_other="greater"),
        dict(equal_liquid=True, upright_uniform_walls=True, subject_base_vs_other="less"),
    ],
    context_diff="variable swap", target_diff="concept swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Inverse cross-section to liquid depth relation in upright rectangular tanks with matching inside length.",
)
add_case(
    pair_id="S10h", family="volume", skill_id="capacity_and_transfer", rule="equal_liquid_depth_gt",
    contexts=[
        "Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.",
        "Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.",
    ],
    targets=[
        "The water is deeper in tank B than in tank A.",
        "The water is shallower in tank B than in tank A.",
    ],
    evidence=[
        dict(equal_liquid=True, upright_uniform_walls=True, subject_base_vs_other="less"),
        dict(equal_liquid=True, upright_uniform_walls=True, subject_base_vs_other="greater"),
    ],
    context_diff="variable swap", target_diff="concept swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Matched B_A target-subject twin of S10g on identical rectangular tank contexts.",
)
add_contrast(
    "S10g", pair_id="S10i",
    targets=[
        "The water is shallower in tank A than in tank B.",
        "The water is shallower in tank B than in tank A.",
    ],
    TargetDiff="variable swap", target_entity_order="swapped", target_template_id="relation_swap",
    review_note="Target entity-swap counterpart to S10g preserving tank contexts and inverse width-depth inference.",
)
add_case(
    pair_id="S10j", family="volume", skill_id="capacity_and_transfer", rule="equal_liquid_width_gt_from_depth",
    contexts=[
        "Holding equal broth, two round straight-sided jars sit upright; broth is shallower in the white jar than the gray jar.",
        "Holding equal broth, two round straight-sided jars sit upright; broth is deeper in the white jar than the gray jar.",
    ],
    targets=[
        "The white jar is wider inside than the gray jar.",
        "The white jar is narrower inside than the gray jar.",
    ],
    evidence=[
        dict(equal_liquid=True, upright_uniform_walls=True, subject_depth_vs_other="less"),
        dict(equal_liquid=True, upright_uniform_walls=True, subject_depth_vs_other="greater"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="polarity_flip",
    inference_direction="reverse_diagnostic", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse diagnostic: equal broth in round straight-sided jars implies shallower broth sits in the wider jar.",
)
add_case(
    pair_id="S10k", family="volume", skill_id="capacity_and_transfer", rule="unit_fill_capacity_lt",
    contexts=[
        "Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Eli's pot than Cora's.",
        "Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Cora's pot than Eli's.",
    ],
    targets=[
        "Eli's pot can hold less broth than Cora's pot.",
        "Cora's pot can hold less broth than Eli's pot.",
    ],
    evidence=[
        dict(identical_units=True, no_gaps=True, subject_units_vs_other="less"),
        dict(identical_units=True, no_gaps=True, subject_units_vs_other="greater"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Unit-ladle capacity ordering; exact word-bag swap in both contexts and targets.",
)
add_contrast(
    "S10k", pair_id="S10l",
    targets=[
        "Eli's pot can hold less broth than Cora's pot.",
        "Eli's pot can hold more broth than Cora's pot.",
    ],
    TargetDiff="concept swap", target_entity_order="A_B", target_template_id="relation_antonym",
    review_note="Concept-swap counterpart to S10k fixing Eli's pot as target subject.",
)
add_control(
    "S10k", "S10m", "ladle_count_basis", "used", "remaining",
    [
        "From identical full kettles of broth, filling Eli's empty pot completely leaves fewer ladles left than filling Cora's.",
        "From identical full kettles of broth, filling Cora's empty pot completely leaves fewer ladles left than filling Eli's.",
    ],
    "Leftover-stock inventory inversion: from identical full kettles, fewer ladles left means a larger pot capacity.",
    rule="remaining_ladles_capacity_lt",
    targets=[
        "Cora's pot can hold less broth than Eli's pot.",
        "Eli's pot can hold less broth than Cora's pot.",
    ],
    evidence=[
        dict(equal_start=True, no_waste=True, identical_units=True, subject_remaining_vs_other="greater"),
        dict(equal_start=True, no_waste=True, identical_units=True, subject_remaining_vs_other="less"),
    ],
)
add_case(
    pair_id="S10n", family="volume", skill_id="capacity_and_transfer", rule="unit_fill_capacity_gt",
    contexts=[
        "Packing identical wooden cubes with no gaps to fill empty rectangular cartons takes more cubes for carton A than B.",
        "Packing identical wooden cubes with no gaps to fill empty rectangular cartons takes more cubes for carton B than A.",
    ],
    targets=[
        "Carton A fits more inside than carton B.",
        "Carton B fits more inside than carton A.",
    ],
    evidence=[
        dict(identical_units=True, no_gaps=True, subject_units_vs_other="greater"),
        dict(identical_units=True, no_gaps=True, subject_units_vs_other="less"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Gapless 3D unit-cube packing analogue of liquid ladle filling; exact word-bag swap.",
)

# --- S11: volume / volume_conservation ---
add_case(
    pair_id="S11a", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "Without spilling, Maya fills an empty bottle from a bowl of juice and keeps the leftover juice.",
        "Without spilling, Maya fills an empty bottle from a bowl of juice and dumps the leftover juice.",
    ],
    targets=[
        "The volume of juice kept stays the same.",
        "The volume of juice kept becomes smaller.",
    ],
    evidence=[
        dict(operation="transfer_keep_leftover", queried_property="kept_volume"),
        dict(operation="transfer_dump_leftover", queried_property="kept_volume"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="action_change",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="Minimal 1-word keeps/dumps contrast for liquid volume split across two containers.",
)
add_control(
    "S11a", "S11b", "context_voice", "active", "passive",
    [
        "Without spilling, an empty bottle is filled by Maya from a bowl of juice, and the leftover juice is kept.",
        "Without spilling, an empty bottle is filled by Maya from a bowl of juice, and the leftover juice is dumped.",
    ],
    "Passive-voice counterpart to S11a preserving exact targets and conservation evidence.",
)
add_case(
    pair_id="S11c", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "Pouring without spilling between round straight-sided jars, Maya moves all the milk to one narrower inside and checks milk volume.",
        "Pouring without spilling between round straight-sided jars, Maya moves all the milk to one narrower inside and checks milk depth.",
    ],
    targets=[
        "That measurement stays the same.",
        "That measurement becomes greater.",
    ],
    evidence=[
        dict(operation="pour_to_narrower_jar", queried_property="volume"),
        dict(operation="pour_to_narrower_jar", queried_property="liquid_depth"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="dimension_query_flip",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="Piagetian liquid conservation query switch: pouring into a narrower straight-sided jar preserves volume while increasing depth.",
)
add_control(
    "S11c", "S11d", "context_voice", "active", "passive",
    [
        "Between round straight-sided jars, all milk is moved by Maya without spilling to one narrower inside; she checks milk volume.",
        "Between round straight-sided jars, all milk is moved by Maya without spilling to one narrower inside; she checks milk depth.",
    ],
    "Passive-voice counterpart to S11c preserving the round straight-sided jar geometry and query switch.",
)
add_case(
    pair_id="S11e", family="volume", skill_id="volume_conservation", rule="assigned_action_quantity_gt",
    contexts=[
        "With identical solid clay balls, Leo flattens the brown ball and pinches off and discards part of the tan ball.",
        "With identical solid clay balls, Leo flattens the tan ball and pinches off and discards part of the brown ball.",
    ],
    targets=[
        "More volume remains in the brown clay than the tan clay.",
        "More volume remains in the tan clay than the brown clay.",
    ],
    evidence=[
        dict(initial_equal=True, quantity="clay_volume", subject_operation="flatten", other_operation="discard_chunk"),
        dict(initial_equal=True, quantity="clay_volume", subject_operation="discard_chunk", other_operation="flatten"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="action_assignment_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Action-assignment swap contrasting solid clay reshaping (conserves volume) with pinching off and discarding clay (reduces volume).",
)
add_contrast(
    "S11e", pair_id="S11f",
    contexts=[
        "With identical solid clay balls, Leo pinches off and discards part of the tan ball and flattens the brown ball.",
        "With identical solid clay balls, Leo pinches off and discards part of the brown ball and flattens the tan ball.",
    ],
    review_note="Reversed action order counterpart to S11e: pinching off and discarding comes before flattening while preserving assignments.",
)
add_control(
    "S11e", "S11g", "context_voice", "active", "passive",
    [
        "Identical solid clay balls: the brown is flattened, and part of the tan is pinched off and discarded by Leo.",
        "Identical solid clay balls: the tan is flattened, and part of the brown is pinched off and discarded by Leo.",
    ],
    "Passive-voice counterpart to S11e preserving both flattening and pinching-off assignments.",
)
add_case(
    pair_id="S11h", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "Without removing any clay, Leo rolls a solid clay ball into a long thin rod and checks total volume.",
        "Without removing any clay, Leo rolls a solid clay ball into a long thin rod and checks overall length.",
    ],
    targets=[
        "That measurement stays the same.",
        "That measurement becomes greater.",
    ],
    evidence=[
        dict(operation="roll_ball_to_rod", queried_property="total_volume"),
        dict(operation="roll_ball_to_rod", queried_property="overall_length"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="dimension_query_flip",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="Reshaping query switch: rolling solid clay into a thin rod conserves total volume while increasing length.",
)
add_case(
    pair_id="S11i", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "Sam slices a solid butter block in half and keeps both pieces on the plate.",
        "Sam slices a solid butter block in half and throws one piece in the trash.",
    ],
    targets=[
        "The volume of butter kept stays the same.",
        "The volume of butter kept becomes smaller.",
    ],
    evidence=[
        dict(operation="slice_keep_both", queried_property="kept_volume"),
        dict(operation="slice_discard_half", queried_property="kept_volume"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="action_change",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="Slicing a solid butter block avoids sawdust loss; keeping both halves preserves volume while discarding one reduces it.",
)
add_control(
    "S11i", "S11j", "context_voice", "active", "passive",
    [
        "A solid butter block is sliced in half by Sam, and both pieces are kept on the plate.",
        "A solid butter block is sliced in half by Sam, and one piece is thrown in the trash.",
    ],
    "Passive-voice counterpart to S11i preserving exact butter-slicing targets and evidence.",
)
add_case(
    pair_id="S11k", family="volume", skill_id="volume_conservation", rule="assigned_action_quantity_gt",
    contexts=[
        "Sam slices identical white and yellow butter blocks, keeps both white halves, and discards one yellow half.",
        "Sam slices identical white and yellow butter blocks, keeps both yellow halves, and discards one white half.",
    ],
    targets=[
        "More volume remains in the white butter than the yellow butter.",
        "More volume remains in the yellow butter than the white butter.",
    ],
    evidence=[
        dict(initial_equal=True, quantity="butter_volume", subject_operation="keep_both_halves", other_operation="discard_half"),
        dict(initial_equal=True, quantity="butter_volume", subject_operation="discard_half", other_operation="keep_both_halves"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="action_assignment_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Exact word-bag action-assignment swap for solid slicing conservation.",
)
add_contrast(
    "S11k", pair_id="S11p",
    contexts=[
        "Sam slices identical white and yellow butter blocks, discards one yellow half, and keeps both white halves.",
        "Sam slices identical white and yellow butter blocks, discards one white half, and keeps both yellow halves.",
    ],
    review_note="Reversed action order counterpart to S11k: discarding precedes keeping while preserving butter assignments.",
)
add_case(
    pair_id="S11l", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "Nia restacks a tower of wooden cubes into a flat slab using every single cube.",
        "Nia restacks a tower of wooden cubes into a flat slab after removing one cube.",
    ],
    targets=[
        "The total cube volume in the shape stays the same.",
        "The total cube volume in the shape becomes smaller.",
    ],
    evidence=[
        dict(operation="restack_all_cubes", queried_property="total_volume"),
        dict(operation="restack_remove_cube", queried_property="total_volume"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="action_change",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="3D cube restacking preserves total cube volume when all cubes are kept and reduces it when one is removed.",
)
add_case(
    pair_id="S11m", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "Using every cube, Nia restacks a tall tower of wooden cubes into a flat slab and checks total cube volume.",
        "Using every cube, Nia restacks a tall tower of wooden cubes into a flat slab and checks overall stack height.",
    ],
    targets=[
        "That measurement stays the same.",
        "That measurement becomes smaller.",
    ],
    evidence=[
        dict(operation="restack_all_cubes", queried_property="total_volume"),
        dict(operation="restack_all_cubes", queried_property="overall_height"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="dimension_query_flip",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="Cube-restacking query switch: moving all cubes from a tall tower to a flat slab preserves volume while shrinking height.",
)
add_case(
    pair_id="S11n", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "To make a taller shape, Nia restacks the existing wooden cubes from a flat slab into a narrow tower.",
        "To make a taller shape, Nia keeps the flat slab of wooden cubes and stacks extra cubes on top.",
    ],
    targets=[
        "The total cube volume stays the same.",
        "The total cube volume becomes greater.",
    ],
    evidence=[
        dict(operation="restack_to_taller_tower", queried_property="total_volume"),
        dict(operation="stack_extra_cubes", queried_property="total_volume"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="action_change",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="Growth-side contrast: both actions make the stack taller, but only adding cubes increases total cube volume.",
)

# --- S12: volume / volume_dissociation ---
add_case(
    pair_id="S12a", family="volume", skill_id="volume_dissociation", rule="wall_thickness_inside_space_lt",
    contexts=[
        "Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thicker all around than the pine box's.",
        "Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thicker all around than the oak box's.",
    ],
    targets=[
        "The oak box leaves less room inside than the pine box.",
        "The pine box leaves less room inside than the oak box.",
    ],
    evidence=[
        dict(outside_dimensions_equal=True, uniform_walls=True, subject_wall_vs_other="greater"),
        dict(outside_dimensions_equal=True, uniform_walls=True, subject_wall_vs_other="less"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Dissociates identical outside box dimensions from interior capacity; thicker walls all around leave less room inside.",
)
add_contrast(
    "S12a", pair_id="S12b", rule="wall_thickness_inside_space_gt",
    targets=[
        "The pine box leaves more room inside than the oak box.",
        "The pine box leaves less room inside than the oak box.",
    ],
    evidence=[
        dict(outside_dimensions_equal=True, uniform_walls=True, subject_wall_vs_other="less"),
        dict(outside_dimensions_equal=True, uniform_walls=True, subject_wall_vs_other="greater"),
    ],
    TargetDiff="concept swap", target_entity_order="B_A", target_template_id="relation_antonym",
    review_note="Concept-swap counterpart to S12a fixing the pine box as target subject.",
)
add_control(
    "S12a", "S12c", "wall_comparative", "thicker", "thinner",
    [
        "Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thinner all around than the oak box's.",
        "Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thinner all around than the pine box's.",
    ],
    "Matched comparative-polarity counterpart to S12a replacing thicker with thinner and reversing subjects.",
)
add_case(
    pair_id="S12d", family="volume", skill_id="volume_dissociation", rule="volume_conserved",
    contexts=[
        "Tessa cuts a solid wax block in two, keeping both halves, and checks total volume.",
        "Tessa cuts a solid wax block in two, keeping both halves, and checks total surface area.",
    ],
    targets=[
        "That measurement stays the same.",
        "That measurement becomes greater.",
    ],
    evidence=[
        dict(operation="cut_wax_keep_both", queried_property="total_volume"),
        dict(operation="cut_wax_keep_both", queried_property="surface_area"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="dimension_query_flip",
    inference_direction="forward", context_entity_order="not_applicable", target_template_id="relation_antonym",
    review_note="Dissociates 3D solid volume (conserved on cutting) from 2D total surface area (increases as new cut faces appear).",
)
add_control(
    "S12d", "S12e", "context_voice", "active", "passive",
    [
        "A solid wax block is cut in two by Tessa, keeping both halves, and she checks total volume.",
        "A solid wax block is cut in two by Tessa, keeping both halves, and she checks total surface area.",
    ],
    "Passive-voice counterpart to S12d preserving the volume-versus-surface-area query switch.",
)
add_case(
    pair_id="S12f", family="volume", skill_id="volume_dissociation", rule="upright_container_liquid_eq",
    contexts=[
        "Two upright tin cans match in inside width and oil depth; the silver can is taller than the black can.",
        "Two upright tin cans match in inside width and height; the silver can holds deeper oil than the black can.",
    ],
    targets=[
        "Both tin cans hold the same amount of oil.",
        "The silver tin can holds more oil than the black.",
    ],
    evidence=[
        dict(inside_width_rel="equal", liquid_depth_rel="equal", container_height_rel="greater"),
        dict(inside_width_rel="equal", liquid_depth_rel="greater", container_height_rel="equal"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="dimension_change",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Overall tin-can height is irrelevant to oil volume when inside width and oil depth match.",
)
add_control(
    "S12f", "S12g", "clause_order", "equality_first", "comparison_first",
    [
        "The silver can is taller than the black can; both upright tin cans match in inside width and oil depth.",
        "The silver can holds deeper oil than the black can; both upright tin cans match in inside width and height.",
    ],
    "Matched clause-order counterpart to S12f placing the silver-versus-black comparison before the matching dimensions.",
)
add_case(
    pair_id="S12h", family="volume", skill_id="volume_dissociation", rule="upright_container_liquid_gt",
    contexts=[
        "Matching in inside width, the upright olive tin can is taller yet holds shallower oil than the gold tin can.",
        "Matching in inside width, the upright gold tin can is taller yet holds shallower oil than the olive tin can.",
    ],
    targets=[
        "The gold tin can holds more oil than the olive tin can.",
        "The olive tin can holds more oil than the gold tin can.",
    ],
    evidence=[
        dict(inside_width_rel="equal", liquid_depth_rel="greater", container_height_rel="less"),
        dict(inside_width_rel="equal", liquid_depth_rel="less", container_height_rel="greater"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Crossed container height versus oil depth; taller overall opposes holding more oil, with exact word-bag swaps.",
)
add_case(
    pair_id="S12i", family="volume", skill_id="volume_dissociation", rule="submerged_displacement_gt",
    contexts=[
        "Fully submerged in water, the solid metal red sphere is wider and heavier than the solid metal blue sphere.",
        "Fully submerged in water, the solid metal red sphere is narrower and lighter than the solid metal blue sphere.",
    ],
    targets=[
        "The red sphere displaces more water.",
        "The red sphere displaces less water.",
    ],
    evidence=[
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="greater", weight_subject_vs_other="greater"),
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="less", weight_subject_vs_other="less"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="polarity_flip",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Aligned competing-cue baseline for submerged displacement: weight agrees with external sphere volume.",
)
add_control(
    "S12i", "S12j", "cue_alignment", "aligned", "conflicting",
    [
        "Fully submerged in water, the solid metal red sphere is wider and lighter than the solid metal blue sphere.",
        "Fully submerged in water, the solid metal red sphere is narrower and heavier than the solid metal blue sphere.",
    ],
    "Conflicting competing-cue counterpart to S12i: weight opposes external volume, while full submersion makes volume decisive.",
    evidence=[
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="greater", weight_subject_vs_other="less"),
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="less", weight_subject_vs_other="greater"),
    ],
)
add_case(
    pair_id="S12k", family="volume", skill_id="volume_dissociation", rule="submerged_displacement_gt",
    contexts=[
        "Fully submerged in water, the solid metal red sphere is wider and lighter than the solid metal blue sphere.",
        "Fully submerged in water, the solid metal blue sphere is wider and lighter than the solid metal red sphere.",
    ],
    targets=[
        "The red sphere displaces more water than the blue.",
        "The blue sphere displaces more water than the red.",
    ],
    evidence=[
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="greater", weight_subject_vs_other="less"),
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="less", weight_subject_vs_other="greater"),
    ],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Exact word-bag swap counterpart to S12j in both contexts and targets, controlling for subject anchoring.",
)
add_case(
    pair_id="S12l", family="volume", skill_id="volume_dissociation", rule="fill_fraction_liquid_eq",
    contexts=[
        "Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with one cup.",
        "Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with two cups.",
    ],
    targets=[
        "The pitcher now contains as much cider as the glass.",
        "The pitcher now contains more cider than the glass.",
    ],
    evidence=[
        dict(identical_units=True, started_empty=True, subject_units_vs_other="equal", subject_fullness="partly_full", other_fullness="completely_full"),
        dict(identical_units=True, started_empty=True, subject_units_vs_other="greater", subject_fullness="partly_full", other_fullness="completely_full"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="quantity_change",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Compare the amounts of cider poured into the glass and pitcher. The glass is full in both cases.",
)
add_case(
    pair_id="S12m", family="volume", skill_id="volume_dissociation", rule="fill_fraction_liquid_eq",
    contexts=[
        "Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with one cup.",
        "Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with two cups.",
    ],
    targets=[
        "The glass now contains as much cider as the pitcher.",
        "The glass now contains less cider than the pitcher.",
    ],
    evidence=[
        dict(identical_units=True, started_empty=True, subject_units_vs_other="equal", subject_fullness="completely_full", other_fullness="partly_full"),
        dict(identical_units=True, started_empty=True, subject_units_vs_other="less", subject_fullness="completely_full", other_fullness="partly_full"),
    ],
    context_diff="other", target_diff="concept swap", context_manipulation="quantity_change",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Matched glass-first target-subject twin of S12l reversing more to less.",
)

# Volume target-voice (active/passive) and matched synonym-predicate controls.
add_control(
    "S09m", "S09p", "target_voice", "active", "passive",
    next(c["contexts"] for c in CASES if c["pair_id"] == "S09m"),
    "Passive-target counterpart to S09m holding the solid sphere contexts and gold evidence fixed.",
    targets=[
        "More space is occupied by the amber sphere than the cobalt.",
        "More space is occupied by the cobalt sphere than the amber.",
    ],
)
add_control(
    "S12j", "S12n", "target_voice", "active", "passive",
    next(c["contexts"] for c in CASES if c["pair_id"] == "S12j"),
    "Passive-target counterpart to S12j holding the conflicting submerged-sphere contexts fixed.",
    targets=[
        "More water is displaced by the red sphere.",
        "Less water is displaced by the red sphere.",
    ],
)
add_control(
    "S09h", "S09q", "synonym_predicate", "base", "synonym",
    [
        "Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is broader than Ben's candle.",
        "Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is broader than Ana's candle.",
    ],
    "Matched synonym-predicate counterpart to S09h using broader and smaller/larger in volume.",
    targets=[
        "Ben's candle is smaller in volume than Ana's candle.",
        "Ben's candle is larger in volume than Ana's candle.",
    ],
)
add_control(
    "S10g", "S10o", "synonym_predicate", "base", "synonym",
    [
        "Holding equal water, two upright rectangular tanks match in inside length; tank A is broader inside than tank B.",
        "Holding equal water, two upright rectangular tanks match in inside length; tank B is broader inside than tank A.",
    ],
    "Matched synonym-predicate counterpart to S10g using broader inside and water's depth is less/greater.",
    targets=[
        "The water's depth is less in tank A than tank B.",
        "The water's depth is greater in tank A than tank B.",
    ],
)
add_control(
    "S11l", "S11o", "synonym_predicate", "base", "synonym",
    [
        "Nia rebuilds a tower of wooden cubes into a flat slab keeping every single cube.",
        "Nia rebuilds a tower of wooden cubes into a flat slab leaving one cube out.",
    ],
    "Matched synonym-predicate counterpart to S11l using rebuilds/leaving out and remains unchanged/shrinks.",
    targets=[
        "The combined volume of the cubes remains unchanged.",
        "The combined volume of the cubes shrinks.",
    ],
)
add_control(
    "S12a", "S12o", "synonym_predicate", "base", "synonym",
    [
        "Two rectangular boxes share identical outer size, yet the oak box's walls are thicker all around than the pine box's.",
        "Two rectangular boxes share identical outer size, yet the pine box's walls are thicker all around than the oak box's.",
    ],
    "Matched synonym-predicate counterpart to S12a using outer size and holds less inside.",
    targets=[
        "The oak box holds less inside than the pine box.",
        "The pine box holds less inside than the oak box.",
    ],
)
add_case(
    pair_id="S12p", family="volume", skill_id="volume_dissociation", rule="upright_container_liquid_gt",
    contexts=[
        "Matching in inside width, the upright olive tin can is taller and holds deeper oil than the gold tin can.",
        "Matching in inside width, the upright olive tin can is shorter and holds shallower oil than the gold tin can.",
    ],
    targets=[
        "The olive tin can holds more oil than the gold tin can.",
        "The olive tin can holds less oil than the gold tin can.",
    ],
    evidence=[
        dict(inside_width_rel="equal", liquid_depth_rel="greater", container_height_rel="greater"),
        dict(inside_width_rel="equal", liquid_depth_rel="less", container_height_rel="less"),
    ],
    context_diff="antonym", target_diff="concept swap", context_manipulation="polarity_flip",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Aligned competing-cue baseline for upright tin cans: container height agrees with oil depth.",
)
add_control(
    "S12p", "S12q", "cue_alignment", "aligned", "conflicting",
    [
        "Matching in inside width, the upright olive tin can is shorter and holds deeper oil than the gold tin can.",
        "Matching in inside width, the upright olive tin can is taller and holds shallower oil than the gold tin can.",
    ],
    "Conflicting competing-cue counterpart to S12p: container height opposes oil depth while inside width stays equal.",
    evidence=[
        dict(inside_width_rel="equal", liquid_depth_rel="greater", container_height_rel="less"),
        dict(inside_width_rel="equal", liquid_depth_rel="less", container_height_rel="greater"),
    ],
)

# Boundary-safe minimal negation pairs across all four volume skills.
add_case(
    pair_id="S09r", family="volume", skill_id="dimension_volume", rule="prism_volume_gt_boundary",
    contexts=[
        "Two solid rectangular blocks share equal length and width. The walnut block is taller than the birch block.",
        "Two solid rectangular blocks share equal length and width. The walnut block is not taller than the birch block.",
    ],
    targets=[
        "The walnut block's volume is larger than the birch block's.",
        "The walnut block's volume is no larger than the birch block's.",
    ],
    evidence=[
        dict(length_rel="equal", width_rel="equal", height_rel="greater"),
        dict(length_rel="equal", width_rel="equal", height_rel="less_or_equal"),
    ],
    context_diff="negation", target_diff="concept swap", context_manipulation="negation",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Boundary-safe prism height negation: not taller includes equal height and entails volume no larger.",
)
add_case(
    pair_id="S10p", family="volume", skill_id="capacity_and_transfer", rule="equal_liquid_depth_lt_boundary",
    contexts=[
        "Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.",
        "Holding equal water, two upright rectangular tanks match in inside length; tank A is not wider inside than tank B.",
    ],
    targets=[
        "The water is shallower in tank A than in tank B.",
        "The water is no shallower in tank A than in tank B.",
    ],
    evidence=[
        dict(equal_liquid=True, upright_uniform_walls=True, subject_base_vs_other="greater"),
        dict(equal_liquid=True, upright_uniform_walls=True, subject_base_vs_other="less_or_equal"),
    ],
    context_diff="negation", target_diff="concept swap", context_manipulation="negation",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Boundary-safe negation on inverse width-depth compensation: not wider inside entails water no shallower.",
)
add_case(
    pair_id="S11q", family="volume", skill_id="volume_conservation", rule="volume_conserved",
    contexts=[
        "Maya empties a bowl of juice into an empty tall pitcher, spilling no juice.",
        "Maya empties a bowl of juice into an empty tall pitcher, spilling some juice.",
    ],
    targets=[
        "The volume of juice kept stays the same.",
        "The volume of juice kept becomes smaller.",
    ],
    evidence=[
        dict(operation="pour_spill_none", queried_property="kept_volume"),
        dict(operation="pour_spill_some", queried_property="kept_volume"),
    ],
    context_diff="negation", target_diff="concept swap", context_manipulation="negation",
    inference_direction="forward", context_entity_order="not_applicable", target_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Minimal 1-word no/some spill negation testing liquid volume conservation across containers.",
)
add_case(
    pair_id="S12r", family="volume", skill_id="volume_dissociation", rule="submerged_displacement_gt_boundary",
    contexts=[
        "Fully submerged in water, the solid metal red sphere is lighter and wider than the solid metal blue sphere.",
        "Fully submerged in water, the solid metal red sphere is lighter and not wider than the solid metal blue sphere.",
    ],
    targets=[
        "The red sphere displaces more water than the blue.",
        "The red sphere displaces no more water than the blue.",
    ],
    evidence=[
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="greater", weight_subject_vs_other="less"),
        dict(fully_submerged=True, solid=True, shape="sphere", diameter_subject_vs_other="less_or_equal", weight_subject_vs_other="less"),
    ],
    context_diff="negation", target_diff="concept swap", context_manipulation="negation",
    inference_direction="forward", context_entity_order="A_B", target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Boundary-safe negation with conflicting weight cue held fixed: lighter and not wider entails displacing no more water.",
)


# Size change relative to a fixed reference (G06 and G07).
add_case(
    pair_id="S03f", family="1d_extent", skill_id="length_invariance",
    rule="diameter_increased_from_fit",
    contexts=("The round snowball used to fit through the jar opening. Now it's too wide.",
              "The round snowball used to be too wide for the jar opening. Now it fits."),
    targets=("The snowball got bigger.", "The snowball got smaller."),
    evidence=(dict(fit_before=True, fit_now=False), dict(fit_before=False, fit_now=True)),
    context_diff="other", target_diff="concept swap", context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic", context_entity_order="not_applicable",
    target_template_id="snowball_size_change",
    review_note="Use the same opening and a round snowball tested without squeezing.",
)
add_control(
    "S03f", "S03g", "time_order", "earlier_first", "later_first",
    ("The round snowball is too wide for the jar opening now. It used to fit.",
     "The round snowball fits through the jar opening now. It used to be too wide."),
    "Report the same fit changes in reverse chronological order.",
)
add_case(
    pair_id="S03h", family="1d_extent", skill_id="length_invariance",
    rule="narrower_from_fit",
    contexts=("The sweater now fits more tightly around the same plastic doll's waist.",
              "The sweater now fits more loosely around the same plastic doll's waist."),
    targets=("The sweater got narrower at the waist.", "The sweater got wider at the waist."),
    evidence=(dict(fit_change="tighter"), dict(fit_change="looser")),
    context_diff="antonym", target_diff="concept swap", context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic", context_entity_order="not_applicable",
    target_template_id="sweater_width_change",
    review_note="Assume the sweater's stretch and the layers underneath stay the same.",
)
add_case(
    pair_id="S03i", family="1d_extent", skill_id="length_invariance",
    rule="tighter_from_width",
    contexts=("The sweater got narrower at the waist. Mia puts it back on the same plastic doll.",
              "The sweater got wider at the waist. Mia puts it back on the same plastic doll."),
    targets=("It fits more tightly now.", "It fits more loosely now."),
    evidence=(dict(width_change="narrower"), dict(width_change="wider")),
    context_diff="antonym", target_diff="concept swap", context_manipulation="dimension_change",
    inference_direction="forward", context_entity_order="not_applicable",
    target_template_id="sweater_fit_change",
    review_note="Reverse the question in S03h with the same assumptions about stretch and layers.",
)
add_case(
    pair_id="S03j", family="1d_extent", skill_id="length_invariance",
    rule="longer_from_hem",
    contexts=("The skirt sits at the doll's waist. It used to reach her knees. Now it reaches her ankles.",
              "The skirt sits at the doll's waist. It used to reach her ankles. Now it reaches her knees."),
    targets=("The skirt got longer.", "The skirt got shorter."),
    evidence=(dict(before="knees", now="ankles"), dict(before="ankles", now="knees")),
    context_diff="variable swap", target_diff="concept swap", context_manipulation="role_swap",
    inference_direction="reverse_diagnostic", context_entity_order="swapped",
    target_template_id="skirt_length_change",
    review_note="Hold the waistband at the same height and swap the earlier and later hem positions.",
)

# S03k–z. Each scene has one matched wording control. Keep both versions
# in the same design so neither repetition nor sentence order changes its share.
def add_temporal_size(base, variant, scene, subject, smaller, larger, targets,
                      template, *, earlier="Earlier", later="Now", shrink_first=False):
    SCENES[scene] = ("length_invariance", (base, variant))
    SCENE_SUBSCENARIOS[scene] = "temporal_size_comparison"
    states = ((smaller, larger), (larger, smaller))
    add_case(
        pair_id=base, family="1d_extent", skill_id="length_invariance",
        rule="extent_decreased_over_time" if shrink_first else "extent_increased_over_time",
        contexts=tuple(f"{earlier} the {subject} was {start}. {later} it's {end}."
                       for start, end in states),
        targets=targets[::-1] if shrink_first else targets,
        evidence=tuple(dict(before=start, now=end, smaller=smaller, larger=larger)
                       for start, end in states),
        context_diff="variable swap", target_diff="concept swap",
        context_manipulation="role_swap", inference_direction="forward",
        context_entity_order="not_applicable", target_template_id=template,
        review_note="Compare the same object's two sizes. Only the assignment to earlier and later changes.",
    )
    add_control(
        base, variant, "time_order", "earlier_first", "later_first",
        tuple(f"{later} the {subject} is {end}. {earlier} it was {start}."
              for start, end in states),
        "Mention the later size first while preserving both observations and outcomes.",
    )


add_temporal_size(
    "S03k", "S03l", "balloon_fruit_sizes", "balloon",
    "the size of a grape", "the size of a melon",
    ("The balloon grew.", "The balloon shrank."), "balloon_size_change",
)
add_temporal_size(
    "S03m", "S03n", "toy_train_bridge", "toy train",
    "shorter than the bridge", "longer than the bridge",
    ("The train got longer.", "The train got shorter."), "train_length_change",
    earlier="At first", shrink_first=True,
)
add_temporal_size(
    "S03o", "S03p", "book_stack_lamp", "stack of books",
    "shorter than the lamp", "taller than the lamp",
    ("The stack got taller.", "The stack got shorter."), "stack_height_change",
    earlier="Yesterday", later="Today",
)
add_temporal_size(
    "S03q", "S03r", "puddle_bench_width", "puddle",
    "narrower than the bench", "wider than the bench",
    ("The puddle got wider.", "The puddle got narrower."), "puddle_width_change",
    earlier="This morning", shrink_first=True,
)


def add_size_action(base, variant, scene, subject, material, contexts, synonyms, assumption, *, shrink_first=False):
    SCENES[scene] = ("length_invariance", (base, variant))
    SCENE_SUBSCENARIOS[scene] = "addition_and_removal"
    targets = (f"The {subject} gets bigger.", f"The {subject} gets smaller.")
    add_case(
        pair_id=base, family="1d_extent", skill_id="length_invariance",
        rule="extent_decreased_by_action" if shrink_first else "extent_increased_by_action",
        contexts=contexts, targets=targets[::-1] if shrink_first else targets,
        evidence=tuple(dict(material=material, action=action) for action in ("add", "remove")),
        context_diff="other", target_diff="concept swap", context_manipulation="action_change",
        inference_direction="forward", context_entity_order="not_applicable",
        target_template_id="object_gets_bigger_smaller", review_note=assumption,
    )
    add_control(base, variant, "synonym_predicate", "base", "synonym", synonyms,
                "Change the action wording. " + assumption)


add_size_action(
    "S03s", "S03t", "snowball_outer_layer", "snowball", "snow",
    ("Maya adds a layer of snow to the snowball.",
     "Maya removes a layer of snow from the snowball."),
    ("Maya puts a layer of snow on the snowball.",
     "Maya takes a layer of snow off the snowball."),
    "Adding or removing an outer layer changes the snowball's diameter.",
)
add_size_action(
    "S03u", "S03v", "party_balloon_air", "balloon", "air",
    ("Leo blows air into a partly filled balloon.",
     "Leo lets air out of a partly filled balloon."),
    ("Leo pumps air into a partly filled balloon.",
     "Leo releases air from a partly filled balloon."),
    "Assume a stretchy party balloon with room to expand.", shrink_first=True,
)
add_size_action(
    "S03w", "S03x", "leaf_pile_raking", "pile", "leaves",
    ("Mia rakes leaves onto the pile.", "Mia rakes leaves off the pile."),
    ("Mia puts leaves on the pile.", "Mia takes leaves off the pile."),
    "Assume loose leaves without packing down the pile.",
)
add_size_action(
    "S03y", "S03z", "yarn_ball_winding", "ball of yarn", "yarn",
    ("Ben winds a layer onto his ball of yarn.",
     "Ben unwinds a layer from his ball of yarn."),
    ("Ben wraps a layer around his ball of yarn.",
     "Ben takes a layer off his ball of yarn."),
    "Assume a roughly round ball with each layer wound equally tightly.", shrink_first=True,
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

annotate("S03f S03g", "geometric_reasoning", "entailed", "none",
         "A change in passage through a fixed opening implies a change in diameter for a round object.")
annotate("S03h S03i", "physical_relation", "plausible", "none",
         "The direction of fit depends on unchanged stretch and layers around the same doll.")
annotate("S03j", "geometric_reasoning", "entailed", "none",
         "The ankles are farther from the waist than the knees on the same doll.")
annotate("S03k S03m S03o S03q", "relational_inference", "entailed", "none",
         "The direction of change follows from the earlier and later sizes against fixed references.")
annotate("S03s", "physical_relation", "entailed", "none",
         "Adding an outer layer increases diameter and removing one decreases it.")
annotate("S03u S03w S03y", "physical_relation", "plausible", "none",
         "The expected size change depends on ordinary elasticity or packing conditions.")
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

# Volume family annotations (v0.9).
annotate("S09a S09b S09c S09d S09g S09r", "geometric_reasoning", "entailed", "none",
         "For solid prisms with two equal axes or equal base area, the remaining axis orders volume.")
annotate("S09h S09i S09j S09k", "geometric_reasoning", "entailed", "none",
         "For solid cylinders with one equal dimension, the other dimension orders volume and vice versa.")
annotate("S09l S09m S09n S09o", "geometric_reasoning", "entailed", "none",
         "For similar solid 3D shapes (cubes or spheres), a single linear dimension orders volume in both directions.")
annotate("S10a S10b S10c S10e S10f", "physical_relation", "entailed", "none",
         "Slow full-to-empty or empty-to-full transfer without spilling orders container capacities, including the non-overflow boundary.")
annotate("S10g S10h S10i S10j S10p", "geometric_reasoning", "entailed", "none",
         "Holding equal liquid in upright uniform-wall vessels makes inside cross-section and liquid depth inversely ordered.")
annotate("S10k S10l S10n", "geometric_reasoning", "entailed", "none",
         "Filling empty vessels completely with identical gapless units orders interior capacity by unit count.")
annotate("S10m", "relational_inference", "entailed", "none",
         "From identical full stocks without waste, fewer ladles remaining means a larger pot capacity.")
annotate("S11a S11e S11f S11i S11k S11l S11n S11q", "conservation", "entailed", "none",
         "Transferring, reshaping, slicing, or restacking without losing material preserves volume; removing or adding material changes it.")
annotate("S11c S11h S11m", "property_dissociation", "entailed", "query_switch",
         "The same liquid transfer, clay rolling, or cube restacking preserves volume while changing depth, length, or height.")
annotate("S12a S12b", "property_dissociation", "entailed", "crossed_dimensions",
         "With identical outside box dimensions, uniformly thicker walls leave less interior space.")
annotate("S12d", "property_dissociation", "entailed", "query_switch",
         "Cutting a solid block in two and keeping both halves preserves total volume while exposing new surface area.")
annotate("S12f", "property_dissociation", "entailed", "irrelevant_dimension",
         "Overall container height does not change oil volume when inside width and oil depth match.")
annotate("S12h S12q", "property_dissociation", "entailed", "crossed_dimensions",
         "Matching inside width makes oil depth decisive even when the other upright tin can is taller overall.")
annotate("S12p", "property_dissociation", "entailed", "none",
         "Matching inside width makes oil depth decisive; here overall can height agrees with oil depth.")
annotate("S12i", "property_dissociation", "entailed", "none",
         "Full submersion makes external sphere volume decisive; here weight agrees with volume.")
annotate("S12j S12k S12r", "property_dissociation", "entailed", "crossed_dimensions",
         "Full submersion makes external sphere volume decisive even when the wider sphere is lighter.")
annotate("S12l S12m", "property_dissociation", "entailed", "crossed_dimensions",
         "Each vessel starts empty. The number of cupfuls poured determines the amount of cider in it now.")

# New linguistic renderings inherit their unchanged source task's diagnosis.
for case in CASES:
    pid = case["pair_id"]
    if pid not in ANNOTATIONS:
        ctrl = CONTROLS.get(pid, {})
        source = case.get("source_pair_id") or ctrl.get("matched_pair_id")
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
    elif item["rule"].startswith("remaining_ladles_capacity_"):
        design += "__remaining_ladles"
    if item["rule"] == "submerged_displacement_gt" and item["context_manipulation"] == "polarity_flip":
        ev = item["evidence"][0] if "evidence" in item else item["gold1"]["evidence"]
        aligned = ev["diameter_subject_vs_other"] == ev["weight_subject_vs_other"]
        design += "__aligned" if aligned else "__conflicting"
    elif item["rule"] == "upright_container_liquid_gt" and item["context_manipulation"] == "polarity_flip":
        ev = item["evidence"][0] if "evidence" in item else item["gold1"]["evidence"]
        aligned = ev["liquid_depth_rel"] == ev["container_height_rel"]
        design += "__aligned" if aligned else "__conflicting"
    return design


def monotone_rel(*rels):
    valid = ("less", "equal", "greater")
    assert all(r in valid for r in rels), f"Invalid relation in {rels}"
    if all(r == "equal" for r in rels):
        return "equal"
    if all(r in ("greater", "equal") for r in rels):
        return "greater"
    if all(r in ("less", "equal") for r in rels):
        return "less"
    raise AssertionError(f"Undetermined monotone product: {rels}")


def rect_top_area_rel(length_rel, width_rel):
    return monotone_rel(length_rel, width_rel)


def supports_first(rule, e):
    if rule == "assigned_action_quantity_gt":
        assert e["initial_equal"] is True
        effects = {
            "length": {"rotate": "preserved", "remove_tip": "reduced"},
            "top_area": {"thin": "preserved", "narrow": "reduced"},
            "paper_area": {"keep_both_halves": "preserved", "discard_half": "reduced"},
            "clay_volume": {"flatten": "preserved", "discard_chunk": "reduced"},
            "butter_volume": {"keep_both_halves": "preserved", "discard_half": "reduced"},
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
    if rule in ("prism_volume_lt", "prism_volume_gt"):
        if "base_area_rel" in e:
            rel = monotone_rel(e["base_area_rel"], e["height_rel"])
        else:
            rel = monotone_rel(e["length_rel"], e["width_rel"], e["height_rel"])
        assert rel in ("less", "greater")
        return rel == ("less" if rule == "prism_volume_lt" else "greater")
    if rule == "prism_volume_gt_boundary":
        assert e["length_rel"] == "equal" and e["width_rel"] == "equal"
        assert e["height_rel"] in ("greater", "less_or_equal")
        return e["height_rel"] == "greater"
    if rule == "prism_axis_lt_from_volume":
        assert e["other_axes_equal"] is True
        assert e["volume_rel"] in ("less", "greater")
        return e["volume_rel"] == "less"
    if rule in ("cylinder_volume_lt", "cylinder_volume_gt"):
        rel = monotone_rel(e["diameter_rel"], e["height_rel"])
        assert rel in ("less", "greater")
        return rel == ("less" if rule == "cylinder_volume_lt" else "greater")
    if rule == "cylinder_diameter_lt_from_volume":
        assert e["height_rel"] == "equal"
        assert e["volume_rel"] in ("less", "greater")
        return e["volume_rel"] == "less"
    if rule in ("similar_3d_scale_lt", "similar_3d_scale_gt"):
        assert e["shape"] in ("cube", "sphere")
        assert e["given_measure"] in ("edge", "diameter", "volume")
        assert e["subject_vs_other"] in ("less", "greater")
        return e["subject_vs_other"] == ("less" if rule == "similar_3d_scale_lt" else "greater")
    if rule == "similar_3d_scale_gt_boundary":
        assert e["shape"] in ("cube", "sphere")
        assert e["given_measure"] in ("edge", "diameter", "volume")
        assert e["subject_vs_other"] in ("greater", "less_or_equal")
        return e["subject_vs_other"] == "greater"
    if rule in ("pour_capacity_lt", "pour_capacity_gt"):
        outcome = e["outcome"]
        subj = e["subject_is"]
        assert subj in ("source", "target")
        if outcome == "fills_target_with_source_leftover":
            assert e["target_started_empty"] is True
            rel = "greater" if subj == "source" else "less"
        elif outcome == "source_emptied_leaves_target_headroom":
            assert e["source_started_full"] is True and e["target_started_empty"] is True and e["no_spill"] is True
            rel = "greater" if subj == "target" else "less"
        elif outcome == "overflows":
            assert e["source_started_full"] is True and e["target_started_empty"] is True and e["slow_pour"] is True
            rel = "greater" if subj == "source" else "less"
        elif outcome == "no_overflow":
            assert e["source_started_full"] is True and e["target_started_empty"] is True and e["slow_pour"] is True
            rel = "greater_or_equal" if subj == "target" else "less_or_equal"
        else:
            raise AssertionError(f"Unknown pour outcome: {outcome}")
        return rel == ("less" if rule == "pour_capacity_lt" else "greater")
    if rule == "pour_all_fits":
        assert e["source_started_full"] is True and e["target_started_empty"] is True and e["slow_pour"] is True
        assert e["source_vs_target"] in ("less", "equal", "greater")
        return e["source_vs_target"] in ("less", "equal")
    if rule in ("equal_liquid_depth_lt", "equal_liquid_depth_gt"):
        assert e["equal_liquid"] is True and e["upright_uniform_walls"] is True
        assert e["subject_base_vs_other"] in ("less", "greater")
        # Larger inside base area makes equal liquid shallower.
        depth_rel = "less" if e["subject_base_vs_other"] == "greater" else "greater"
        return depth_rel == ("less" if rule == "equal_liquid_depth_lt" else "greater")
    if rule == "equal_liquid_depth_lt_boundary":
        assert e["equal_liquid"] is True and e["upright_uniform_walls"] is True
        assert e["subject_base_vs_other"] in ("greater", "less_or_equal")
        return e["subject_base_vs_other"] == "greater"
    if rule == "equal_liquid_width_gt_from_depth":
        assert e["equal_liquid"] is True and e["upright_uniform_walls"] is True
        assert e["subject_depth_vs_other"] in ("less", "greater")
        return e["subject_depth_vs_other"] == "less"
    if rule in ("unit_fill_capacity_lt", "unit_fill_capacity_gt"):
        assert e["identical_units"] is True and e["no_gaps"] is True
        assert e["subject_units_vs_other"] in ("less", "greater")
        return e["subject_units_vs_other"] == ("less" if rule == "unit_fill_capacity_lt" else "greater")
    if rule == "remaining_ladles_capacity_lt":
        assert e["equal_start"] is True and e["no_waste"] is True and e["identical_units"] is True
        assert e["subject_remaining_vs_other"] in ("less", "greater")
        return e["subject_remaining_vs_other"] == "greater"
    if rule == "volume_conserved":
        op = e["operation"]
        prop = e["queried_property"]
        if op in ("transfer_keep_leftover", "slice_keep_both", "pour_spill_none"):
            assert prop == "kept_volume"
            return True
        if op in ("transfer_dump_leftover", "slice_discard_half", "pour_spill_some"):
            assert prop == "kept_volume"
            return False
        if op == "pour_to_narrower_jar":
            assert prop in ("volume", "liquid_depth")
            return prop == "volume"
        if op == "roll_ball_to_rod":
            assert prop in ("total_volume", "overall_length")
            return prop == "total_volume"
        if op == "restack_all_cubes":
            assert prop in ("total_volume", "overall_height")
            return prop == "total_volume"
        if op == "restack_remove_cube":
            assert prop == "total_volume"
            return False
        if op == "restack_to_taller_tower":
            assert prop == "total_volume"
            return True
        if op == "stack_extra_cubes":
            assert prop == "total_volume"
            return False
        if op == "cut_wax_keep_both":
            assert prop in ("total_volume", "surface_area")
            return prop == "total_volume"
        raise AssertionError(f"Unknown volume conservation op: {e}")
    if rule in ("wall_thickness_inside_space_lt", "wall_thickness_inside_space_gt"):
        assert e["outside_dimensions_equal"] is True and e["uniform_walls"] is True
        assert e["subject_wall_vs_other"] in ("less", "greater")
        inside_rel = "less" if e["subject_wall_vs_other"] == "greater" else "greater"
        return inside_rel == ("less" if rule == "wall_thickness_inside_space_lt" else "greater")
    if rule == "upright_container_liquid_eq":
        assert e["inside_width_rel"] == "equal"
        assert e["liquid_depth_rel"] in ("equal", "greater")
        # Deliberately ignores container_height_rel.
        return e["liquid_depth_rel"] == "equal"
    if rule == "upright_container_liquid_gt":
        assert e["inside_width_rel"] == "equal"
        assert e["liquid_depth_rel"] in ("less", "greater")
        # Deliberately ignores container_height_rel.
        return e["liquid_depth_rel"] == "greater"
    if rule == "submerged_displacement_gt":
        assert e["fully_submerged"] is True and e["solid"] is True and e["shape"] == "sphere"
        assert e["diameter_subject_vs_other"] in ("less", "greater")
        # Deliberately ignores weight_subject_vs_other under full submersion.
        return e["diameter_subject_vs_other"] == "greater"
    if rule == "submerged_displacement_gt_boundary":
        assert e["fully_submerged"] is True and e["solid"] is True and e["shape"] == "sphere"
        assert e["diameter_subject_vs_other"] in ("greater", "less_or_equal")
        return e["diameter_subject_vs_other"] == "greater"
    if rule == "fill_fraction_liquid_eq":
        assert e["identical_units"] is True and e["started_empty"] is True
        assert e["subject_units_vs_other"] in ("equal", "less", "greater")
        # Deliberately ignores subject_fullness and other_fullness.
        return e["subject_units_vs_other"] == "equal"
    if rule in ("extent_increased_over_time", "extent_decreased_over_time"):
        assert e["smaller"] != e["larger"]
        assert {e["before"], e["now"]} == {e["smaller"], e["larger"]}
        return e["now"] == (e["larger"] if rule == "extent_increased_over_time" else e["smaller"])
    if rule in ("extent_increased_by_action", "extent_decreased_by_action"):
        assert e["action"] in ("add", "remove")
        assert e["material"] in ("snow", "air", "leaves", "yarn")
        return e["action"] == ("add" if rule == "extent_increased_by_action" else "remove")
    if rule == "diameter_increased_from_fit":
        assert (e["fit_before"], e["fit_now"]) in ((True, False), (False, True))
        return e["fit_before"] and not e["fit_now"]
    if rule == "narrower_from_fit":
        assert e["fit_change"] in ("tighter", "looser")
        return e["fit_change"] == "tighter"
    if rule == "tighter_from_width":
        assert e["width_change"] in ("narrower", "wider")
        return e["width_change"] == "narrower"
    if rule == "longer_from_hem":
        assert {e["before"], e["now"]} == {"knees", "ankles"}
        return e["now"] == "ankles"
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
            if row.get("subscenario_id") != subscenario_for_scene(row["scenario_group_id"]):
                raise ValueError(f"Missing or inconsistent subscenario_id for {pid}")
            controls = {k: row[k] for k in (*CONTROL_FIELDS, "matched_pair_id", "matched_pair_ids") if k in row}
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
            subscenario_id=subscenario_for_scene(scene),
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
        "Tests whether a model tracks **qualitative linear extent, 2D surface area, and 3D volume/capacity** "
        "from physical observables and geometric relations "
        "without digits, unit conversions, or area/volume multiplication.",
        "",
        f"Currently implements **{len(families)} principles (`family`)**, **{len({r['skill_id'] for r in rows})} skills**, "
        f"**{len({r['subscenario_id'] for r in rows})} sub-scenarios**, "
        f"and **{scenarios} scenes (`scenario_group_id`)**, "
        f"with {min(variant_counts.values())}–{max(variant_counts.values())} wording/contrast variants per scenario.",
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
        "Equal family weights, then equal skills within each family, then equal sub-scenarios within each skill, "
        "then equal everyday scenes within each sub-scenario, then equal contrast designs within each scene, "
        "then equal paired variants within each design. "
        "Both directional judgments receive equal weight; ties are incorrect.",
        "", "| Family | Skill | What it tests | Sub-scenarios | Scenes | Pairs | Share of size score |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for skill, (family, description) in SKILLS.items():
        skill_rows = [r for r in rows if r["skill_id"] == skill]
        if not skill_rows:
            continue
        family_skills = {r["skill_id"] for r in families[family]}
        share = 1 / len(families) / len(family_skills)
        lines.append(
            f"| `{family}` | `{skill}` | {description} | "
            f"{len({r['subscenario_id'] for r in skill_rows})} | "
            f"{len({r['scenario_group_id'] for r in skill_rows})} | {len(skill_rows)} | {share:.2%} |"
        )
    lines.append("")
    for family, family_rows in families.items():
        fam_scenarios = sorted({r["scenario_group_id"] for r in family_rows})
        lines += [f"## Family: `{family}` ({len(fam_scenarios)} scenarios, {len(family_rows)} pairs)", ""]
        for row in family_rows:
            sub_meta = (
                f"sub=`{row['subscenario_id']}` | "
                if row.get("subscenario_id") and row["subscenario_id"] != row["scenario_group_id"]
                else ""
            )
            meta = (
                f"skill=`{row['skill_id']}` | "
                f"{sub_meta}`{row['scenario_group_id']}` | "
                f"design=`{row['contrast_design_id']}` | "
                f"ContextDiff=`{row['ContextDiff']}` | "
                f"TargetDiff=`{row['TargetDiff']}` | "
                f"manip=`{row['context_manipulation']}` | "
                f"dir=`{row['inference_direction']}` | "
                f"words=C:{row['context1_words']}/{row['context2_words']}, T:{row['target1_words']}/{row['target2_words']}"
            )
            matched_fields = [k for k in CONTROL_FIELDS if k in row]
            if "matched_pair_id" in row:
                meta += " | " + " | ".join(f"{k}=`{row[k]}`" for k in matched_fields) + f" | matched=`{row['matched_pair_id']}`"
            elif "matched_pair_ids" in row:
                meta += " | " + " | ".join(f"{k}=`{row[k]}`" for k in matched_fields) + f" | matched=`{', '.join(row['matched_pair_ids'])}`"
            if "source_pair_id" in row:
                meta += f" | source=`{row['source_pair_id']}`"
            if "action_order" in row:
                meta += f" | action_order=`{row['action_order']}`"
            if row["pair_id"] == "S12l":
                lines += ["![Cider poured into the glass and pitcher for S12l and S12m](../cider.svg)", ""]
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
        subscenarios=len({r["subscenario_id"] for r in rows}),
        scenarios=len({r["scenario_group_id"] for r in rows}),
        families=dict(Counter(r["family"] for r in rows)),
        skills={
            skill: dict(
                family=family,
                description=description,
                subscenarios=len({r["subscenario_id"] for r in rows if r["skill_id"] == skill}),
                scenes=len({r["scenario_group_id"] for r in rows if r["skill_id"] == skill}),
                pairs=sum(r["skill_id"] == skill for r in rows),
                weight_share=1 / len({r["family"] for r in rows})
                / len({r["skill_id"] for r in rows if r["family"] == family}),
            )
            for skill, (family, description) in SKILLS.items()
            if any(r["skill_id"] == skill for r in rows)
        },
        hierarchy_levels=[
            "category", "family", "skill_id", "subscenario_id",
            "scenario_group_id", "contrast_design_id", "pair_id",
        ],
        weighting=(
            "Equal families -> skills within family -> sub-scenarios within skill -> "
            "scenes within sub-scenario -> contrast designs within scene -> paired variants within design"
        ),
        contrast_designs=dict(Counter(r["contrast_design_id"] for r in rows)),
        context_diffs=dict(Counter(r["ContextDiff"] for r in rows)),
        target_diffs=dict(Counter(r["TargetDiff"] for r in rows)),
        inference_directions=dict(Counter(r["inference_direction"] for r in rows)),
        diagnostic_counts={field: dict(Counter(r[field] for r in rows if field in r))
                           for field in ("reasoning_type", "inference_status", "cue_design", "action_order", *CONTROL_FIELDS)},
        distinct_context_texts=len({r[f"Context{c}"] for r in rows for c in (1, 2)}),
        max_context_words=max(max(r["context1_words"], r["context2_words"]) for r in rows),
        max_target_words=max(max(r["target1_words"], r["target2_words"]) for r in rows),
        status="in_progress_1d_extent_area_and_volume_implemented",
        source="New custom cases; official EWoK physical-relations items were not consulted.",
        pairs_sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(rows)} size pairs across {manifest['scenarios']} scenarios and {len(manifest['families'])} families.")


if __name__ == "__main__":
    main()
