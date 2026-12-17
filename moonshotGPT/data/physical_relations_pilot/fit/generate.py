#!/usr/bin/env python3
"""Generate the custom physical-relations fit & clearance minimal-pair suite."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"

DOMAIN = "custom-physical-relations"
CATEGORY = "fit"
VERSION = "0.23-rigid-fit-hallway-wording-pilot"
MAX_CONTEXT_WORDS = 20
MAX_TARGET_WORDS = 12
MAX_CONTEXT_WORD_DIFF = 2
MAX_TARGET_WORD_DIFF = 2

VALID_FAMILIES = (
    "1d_clearance",
    "orientation_clearance",
    "fitting_around",
    "containment_capacity",
    "path_obstruction",
)
FAMILY_DESCRIPTIONS = {
    "1d_clearance": "Fixed-orientation 1D passage/clearance along one constrained axis (overhead, underside, floor gap, grate bars, lateral posts/gates).",
    "orientation_clearance": "Fixed dimensions where rotating the object changes which dimension meets the opening (lengthwise vs. sideways; flat vs. upright; edge-first vs. flat).",
    "fitting_around": "Inverse clearance: an outer moving object must be larger than the inner object or opening it slides over or covers.",
    "containment_capacity": "Remaining storage capacity, rigid contents below a container rim, and whether remaining cube-shaped space can fully contain a rigid cube.",
    "path_obstruction": "Occupied space / bounded-path blocking: whether an obstacle inside a door's, driveway's, lane's, or track's path stops motion.",
}
VALID_CONTEXT_DIFFS = ("antonym", "variable swap", "negation", "number", "other")
VALID_TARGET_DIFFS = ("concept swap", "variable swap")
VALID_MANIPULATIONS = (
    "polarity_flip",
    "role_swap",
    "orientation_flip",
    "position_flip",
    "negation",
    "outcome_flip",
    "comparative_chain",
    "dimension_change",
)
VALID_INFERENCE_DIRECTIONS = ("forward", "reverse_diagnostic")
VALID_ENTITY_ORDERS = ("A_B", "B_A", "swapped", "not_applicable")
VALID_EVIDENCE_TYPES = ("nonnumeric", "numeric")

# Flexible-material and fluid cases F15/F18/F19/F20 are preserved in
# archive/nonrigid_v0_2/; their IDs remain reserved.
CASES = []


def add_case(
    *,
    pair_id,
    family,
    scenario_group_id,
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
            scenario_group_id=scenario_group_id,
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


# --- F01: 1d_clearance / bridge_truck ---
add_case(
    pair_id="F01a",
    family="1d_clearance",
    scenario_group_id="bridge_truck",
    rule="clearance_gt",
    contexts=[
        "The bridge sits higher than the top of the truck.",
        "The bridge sits lower than the top of the truck.",
    ],
    targets=[
        "The truck can pass under the bridge.",
        "The truck cannot pass under the bridge.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Overhead vertical clearance; bridge named first.",
)
add_case(
    pair_id="F01b",
    family="1d_clearance",
    scenario_group_id="bridge_truck",
    rule="clearance_gt",
    contexts=[
        "The top of the truck sits lower than the bridge.",
        "The top of the truck sits higher than the bridge.",
    ],
    targets=[
        "The truck can pass under the bridge.",
        "The truck cannot pass under the bridge.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Overhead clearance with truck first, flipping higher/lower polarity.",
)
add_case(
    pair_id="F01c",
    family="1d_clearance",
    scenario_group_id="bridge_truck",
    rule="clearance_gt",
    contexts=[
        "The bridge is higher than the top of the truck.",
        "The top of the truck is higher than the bridge.",
    ],
    targets=[
        "The truck clears the bridge.",
        "The truck hits the bridge.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="action_antonym",
    review_note="Same-word-bag entity swap with fixed comparative adjective.",
)
add_case(
    pair_id="F01d",
    family="1d_clearance",
    scenario_group_id="bridge_truck",
    rule="outcome_passes",
    contexts=[
        "Truck B has the same height as truck A. Truck A clears the bridge.",
        "Truck B has the same height as truck A. Truck A does not clear the bridge.",
    ],
    targets=[
        "Truck B can pass under the bridge.",
        "Truck B cannot pass under the bridge.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Boundary-safe context negation via identical-height reference truck.",
)
add_case(
    pair_id="F01e",
    family="1d_clearance",
    scenario_group_id="bridge_truck",
    rule="clearance_gt",
    contexts=[
        "The bridge sits above the top of the truck.",
        "The bridge sits below the top of the truck.",
    ],
    targets=[
        "The truck fits under the bridge.",
        "The truck is too tall for the bridge.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Synonym-contrast variant using above/below and fits under/too tall for instead of higher/lower and can/cannot pass.",
)

# --- F02: 1d_clearance / car_speed_bump ---
add_case(
    pair_id="F02a",
    family="1d_clearance",
    scenario_group_id="car_speed_bump",
    rule="clearance_gt",
    contexts=[
        "The bottom of the car sits higher than the speed bump.",
        "The bottom of the car sits lower than the speed bump.",
    ],
    targets=[
        "The bottom of the car clears the speed bump.",
        "The bottom of the car scrapes the speed bump.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Underside vertical clearance; car named first.",
)
add_case(
    pair_id="F02b",
    family="1d_clearance",
    scenario_group_id="car_speed_bump",
    rule="clearance_gt",
    contexts=[
        "The speed bump sits lower than the bottom of the car.",
        "The speed bump sits higher than the bottom of the car.",
    ],
    targets=[
        "The bottom of the car clears the speed bump.",
        "The bottom of the car scrapes the speed bump.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Underside clearance with speed bump first, flipping polarity.",
)
add_case(
    pair_id="F02c",
    family="1d_clearance",
    scenario_group_id="car_speed_bump",
    rule="clearance_gt",
    contexts=[
        "The bottom of the car is higher than the speed bump.",
        "The speed bump is higher than the bottom of the car.",
    ],
    targets=[
        "The car clears the speed bump.",
        "The car scrapes the speed bump.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="action_antonym",
    review_note="Same-word-bag entity swap for underside clearance.",
)
add_case(
    pair_id="F02d",
    family="1d_clearance",
    scenario_group_id="car_speed_bump",
    rule="outcome_passes",
    contexts=[
        "With its wheels straddling the narrow speed bump, the car's underside clears it.",
        "With its wheels straddling the narrow speed bump, the car's underside scrapes it.",
    ],
    targets=[
        "The car's underside is higher than the speed bump.",
        "The car's underside is no higher than the speed bump.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse/diagnostic underside clearance; straddling keeps chassis height fixed and 'no higher' includes equality.",
)

# --- F03: 1d_clearance / door_mat ---
add_case(
    pair_id="F03a",
    family="1d_clearance",
    scenario_group_id="door_mat",
    rule="clearance_gt",
    contexts=[
        "The mat is thinner than the gap under the door.",
        "The mat is thicker than the gap under the door.",
    ],
    targets=[
        "The door can swing over the mat.",
        "The door cannot swing over the mat.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Thin-gap floor clearance; mat named first.",
)
add_case(
    pair_id="F03b",
    family="1d_clearance",
    scenario_group_id="door_mat",
    rule="clearance_gt",
    contexts=[
        "The bottom of the door sits higher than the top of the mat.",
        "The bottom of the door sits lower than the top of the mat.",
    ],
    targets=[
        "The door swings smoothly over the mat.",
        "The door catches on the mat.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Door named first using vertical framing.",
)
add_case(
    pair_id="F03c",
    family="1d_clearance",
    scenario_group_id="door_mat",
    rule="outcome_passes",
    contexts=[
        "Swung open, the door's bottom edge clears the flat mat.",
        "Swung open, the door's bottom edge scrapes the flat mat.",
    ],
    targets=[
        "The mat is thinner than the gap under the door.",
        "The mat is no thinner than the gap under the door.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse/diagnostic inference from door-edge clearance to mat thickness; 'no thinner' includes equality.",
)

add_case(
    pair_id="F03d",
    family="1d_clearance",
    scenario_group_id="door_mat",
    rule="clearance_gt",
    contexts=[
        "The door's clearance is greater than the mat's thickness.",
        "The mat's thickness is greater than the door's clearance.",
    ],
    targets=[
        "The door can swing over the mat.",
        "The door cannot swing over the mat.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag swap of door clearance and mat thickness; greater supports opposite outcomes depending on the compared roles.",
)

# --- F04: 1d_clearance / marble_grate ---
add_case(
    pair_id="F04a",
    family="1d_clearance",
    scenario_group_id="marble_grate",
    rule="clearance_gt",
    contexts=[
        "The glass marble is narrower than the gaps in the metal grate.",
        "The glass marble is wider than the gaps in the metal grate.",
    ],
    targets=[
        "The marble falls through the grate.",
        "The marble stays on top of the grate.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Horizontal grate spacing; rigid spherical marble avoids orientation loopholes.",
)
add_case(
    pair_id="F04b",
    family="1d_clearance",
    scenario_group_id="marble_grate",
    rule="clearance_gt",
    contexts=[
        "The gaps in the metal grate are wider than the glass marble.",
        "The gaps in the metal grate are narrower than the glass marble.",
    ],
    targets=[
        "The marble falls through the grate.",
        "The marble stays on top of the grate.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Grate gaps named first, flipping wider/narrower polarity.",
)
add_case(
    pair_id="F04c",
    family="1d_clearance",
    scenario_group_id="marble_grate",
    rule="outcome_passes",
    contexts=[
        "The glass marble can fall through the grate's gaps without touching the bars.",
        "The glass marble cannot fall through the grate's gaps without touching the bars.",
    ],
    targets=[
        "The gaps in the grate are wider than the marble.",
        "The gaps in the grate are no wider than the marble.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Physical possibility of contact-free passage replaces one landing outcome; no wider includes equality.",
)

add_case(
    pair_id="F04d",
    family="1d_clearance",
    scenario_group_id="marble_grate",
    rule="clearance_gt",
    contexts=[
        "The grate's gap is wider than the marble.",
        "The marble is wider than the grate's gap.",
    ],
    targets=[
        "The marble can fall through the gap without touching the bars.",
        "The marble cannot fall through the gap without touching the bars.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag gap/marble swap with singular copula preserved; targets ask about contact-free passage rather than one observed landing.",
)

# --- F05: 1d_clearance / stroller_posts ---
add_case(
    pair_id="F05a",
    family="1d_clearance",
    scenario_group_id="stroller_posts",
    rule="clearance_gt",
    contexts=[
        "The gap between the sidewalk posts is wider than the stroller.",
        "The stroller is wider than the gap between the sidewalk posts.",
    ],
    targets=[
        "The stroller can pass between the posts.",
        "The stroller cannot pass between the posts.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Lateral passage between vertical posts using exact same-word-bag swap.",
)
add_case(
    pair_id="F05b",
    family="1d_clearance",
    scenario_group_id="stroller_posts",
    rule="clearance_gt",
    contexts=[
        "The stroller is narrower than the gap between the sidewalk posts.",
        "The stroller is wider than the gap between the sidewalk posts.",
    ],
    targets=[
        "The stroller can pass between the posts.",
        "The stroller cannot pass between the posts.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Lateral clearance with stroller first.",
)
add_case(
    pair_id="F05c",
    family="1d_clearance",
    scenario_group_id="stroller_posts",
    rule="clearance_gt",
    contexts=[
        "The space between the two posts is wider than the stroller.",
        "The space between the two posts is narrower than the stroller.",
    ],
    targets=[
        "The stroller rolls cleanly between the posts.",
        "The stroller gets blocked by the posts.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Posts/space first with alternate action targets.",
)
add_case(
    pair_id="F05d",
    family="1d_clearance",
    scenario_group_id="stroller_posts",
    rule="clearance_gt",
    contexts=[
        "The stroller is slimmer than the opening between the sidewalk posts.",
        "The stroller is broader than the opening between the sidewalk posts.",
    ],
    targets=[
        "The stroller fits between the posts.",
        "The stroller does not fit between the posts.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Slimmer and broader contrast whether the stroller fits through the opening.",
)

# --- F06: 1d_clearance / car_gate ---
add_case(
    pair_id="F06a",
    family="1d_clearance",
    scenario_group_id="car_gate",
    rule="clearance_gt",
    contexts=[
        "The car is narrower than the opening between the gate posts.",
        "The car is wider than the opening between the gate posts.",
    ],
    targets=[
        "The car can drive between the gate posts.",
        "The car cannot drive between the gate posts.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Lateral vehicle clearance between gate posts; car named first.",
)
add_case(
    pair_id="F06b",
    family="1d_clearance",
    scenario_group_id="car_gate",
    rule="clearance_gt",
    contexts=[
        "The opening between the gate posts is wider than the car.",
        "The opening between the gate posts is narrower than the car.",
    ],
    targets=[
        "The car can drive between the gate posts.",
        "The car cannot drive between the gate posts.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Gate opening named first, flipping wider/narrower polarity.",
)
add_case(
    pair_id="F06c",
    family="1d_clearance",
    scenario_group_id="car_gate",
    rule="clearance_gt",
    contexts=[
        "The space between the gate posts is wider than the car.",
        "The car is wider than the space between the gate posts.",
    ],
    targets=[
        "The car clears the gate posts.",
        "The car hits the gate posts.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="action_antonym",
    review_note="Same-word-bag entity swap for vehicle gate clearance.",
)
add_case(
    pair_id="F06d",
    family="1d_clearance",
    scenario_group_id="car_gate",
    rule="outcome_passes",
    contexts=[
        "Driving straight down the middle, the car clears both gate posts.",
        "Driving straight down the middle, the car hits both gate posts.",
    ],
    targets=[
        "The opening between the posts is wider than the car.",
        "The opening between the posts is no wider than the car.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Reverse/diagnostic gate clearance; centered path rules out off-center hits, and 'no wider' includes equality.",
)

# --- F07: orientation_clearance / pole_doorway ---
add_case(
    pair_id="F07a",
    family="orientation_clearance",
    scenario_group_id="pole_doorway",
    rule="orientation_aligned",
    contexts=[
        "The wooden pole is longer than the doorway is wide. Sam carries it lengthwise toward the doorway.",
        "The wooden pole is longer than the doorway is wide. Sam carries it sideways toward the doorway.",
    ],
    targets=[
        "The pole can pass through the doorway.",
        "The pole cannot pass through the doorway.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Horizontal orientation-dependent clearance with fixed dimensions.",
)
add_case(
    pair_id="F07b",
    family="orientation_clearance",
    scenario_group_id="pole_doorway",
    rule="orientation_aligned",
    contexts=[
        "The pole is longer than the doorway width. Alex holds it pointing straight toward the doorway.",
        "The pole is longer than the doorway width. Alex holds it turned sideways across the doorway.",
    ],
    targets=[
        "The pole passes through the doorway.",
        "The pole hits the doorframe.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Paraphrased orientation contrast with collision target.",
)
add_case(
    pair_id="F07c",
    family="orientation_clearance",
    scenario_group_id="pole_doorway",
    rule="outcome_passes",
    contexts=[
        "Longer than the doorway width, the thin pole is held either lengthwise or sideways. Sam carries it straight through.",
        "Longer than the doorway width, the thin pole is held either lengthwise or sideways. Both ends strike the doorway sides.",
    ],
    targets=[
        "Sam is holding the pole lengthwise.",
        "Sam is holding the pole sideways.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="orientation_label",
    review_note="Reverse/diagnostic inference from doorway passage to pole orientation; binary lengthwise/sideways restriction rules out intermediate tilt.",
)
add_case(
    pair_id="F07d",
    family="orientation_clearance",
    scenario_group_id="pole_doorway",
    rule="orientation_aligned",
    contexts=[
        "The pole's length exceeds the doorway width, while its thickness is smaller. Held sideways, Sam turns it lengthwise.",
        "The pole's length exceeds the doorway width, while its thickness is smaller. Held sideways, Sam does not turn it lengthwise.",
    ],
    targets=[
        "The pole can pass through the doorway.",
        "The pole cannot pass through the doorway.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Boundary-safe context negation of a corrective rotation with explicit length and thickness bounds.",
)
add_case(
    pair_id="F07e",
    family="orientation_clearance",
    scenario_group_id="pole_doorway",
    rule="orientation_aligned",
    contexts=[
        "The wooden pole is longer than the doorway is wide. Sam carries it end-first toward the doorway.",
        "The wooden pole is longer than the doorway is wide. Sam carries it crosswise toward the doorway.",
    ],
    targets=[
        "The pole fits straight through the doorway.",
        "The pole jams across the doorway.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Synonym-contrast orientation variant using end-first/crosswise and fits straight through/jams across.",
)

add_case(
    pair_id="F07f",
    family="orientation_clearance",
    scenario_group_id="pole_doorway",
    rule="assigned_orientation_aligned",
    contexts=[
        "Both wooden poles fit end-first through the doorway, not crosswise. A points forward; B lies crosswise.",
        "Both wooden poles fit end-first through the doorway, not crosswise. B points forward; A lies crosswise.",
    ],
    targets=[
        "Held this way, pole A can pass through the doorway.",
        "Held this way, pole A cannot pass through the doorway.",
    ],
    evidence=[
        dict(queried_entity="A", orientations=dict(A="aligned", B="crossed")),
        dict(queried_entity="A", orientations=dict(A="crossed", B="aligned")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Both orientation descriptions occur in both contexts; only their assignment to poles A/B changes. The target fixes pole A's current orientation, testing reference tracking alongside clearance.",
)

# --- F08: orientation_clearance / bookshelf_doorway ---
add_case(
    pair_id="F08a",
    family="orientation_clearance",
    scenario_group_id="bookshelf_doorway",
    rule="orientation_aligned",
    contexts=[
        "The narrow bookshelf is taller than the doorway. Sam carries it flat toward the doorway.",
        "The narrow bookshelf is taller than the doorway. Sam carries it upright toward the doorway.",
    ],
    targets=[
        "The bookshelf can pass through the doorway.",
        "The bookshelf cannot pass through the doorway.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Vertical orientation-dependent clearance (flat vs upright).",
)
add_case(
    pair_id="F08b",
    family="orientation_clearance",
    scenario_group_id="bookshelf_doorway",
    rule="orientation_aligned",
    contexts=[
        "The narrow shelf is taller than the doorway. Alex carries it horizontally toward the doorway.",
        "The narrow shelf is taller than the doorway. Alex carries it vertically toward the doorway.",
    ],
    targets=[
        "The shelf clears the top of the doorway.",
        "The shelf hits the top of the doorway.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Paraphrased horizontal/vertical orientation with top-frame target.",
)
add_case(
    pair_id="F08c",
    family="orientation_clearance",
    scenario_group_id="bookshelf_doorway",
    rule="outcome_passes",
    contexts=[
        "Taller than the doorway upright but shorter flat, the bookshelf is kept flat or upright. It clears the top frame.",
        "Taller than the doorway upright but shorter flat, the bookshelf is kept flat or upright. It hits the top frame.",
    ],
    targets=[
        "The bookshelf is lying flat.",
        "The bookshelf is standing upright.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="orientation_label",
    review_note="Reverse/diagnostic bookshelf clearance restricting orientation to flat or upright with a 1-word clears/hits contrast.",
)

# Explicit two-axis clearance controls: one dimension still fits when the other fails.
add_case(
    pair_id="F08d",
    family="orientation_clearance",
    scenario_group_id="bookshelf_doorway",
    rule="rectangular_clearance",
    contexts=[
        "Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 190 cm.",
        "Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 210 cm.",
    ],
    targets=[
        "Without turning, the bookshelf can pass straight through without contact.",
        "Without turning, the bookshelf cannot pass straight through without contact.",
    ],
    evidence=[
        dict(opening_cm=[90, 200], object_cm=[80, 190], horizontal_side=0),
        dict(opening_cm=[90, 200], object_cm=[80, 210], horizontal_side=0),
    ],
    context_diff="number",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    evidence_type="numeric",
    review_note="Width clears in both contexts; only height changes from clearing to exceeding the doorway. Width and height describe the current rectangular cross-section. Straight contact-free passage without turning requires both dimensions to clear.",
)
add_case(
    pair_id="F08e",
    family="orientation_clearance",
    scenario_group_id="bookshelf_doorway",
    rule="rectangular_clearance",
    contexts=[
        "Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 80 cm, height 190 cm.",
        "Rectangular doorway: width 90 cm, height 200 cm. Rigid rectangular bookshelf face-on: width 100 cm, height 190 cm.",
    ],
    targets=[
        "Without turning, the bookshelf can pass straight through without contact.",
        "Without turning, the bookshelf cannot pass straight through without contact.",
    ],
    evidence=[
        dict(opening_cm=[90, 200], object_cm=[80, 190], horizontal_side=0),
        dict(opening_cm=[90, 200], object_cm=[100, 190], horizontal_side=0),
    ],
    context_diff="number",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    evidence_type="numeric",
    review_note="Height clears in both contexts; only width changes from clearing to exceeding the doorway. Matched to F08d so attending to just one axis cannot solve both pairs.",
)
add_case(
    pair_id="F08f",
    family="orientation_clearance",
    scenario_group_id="bookshelf_doorway",
    rule="rectangular_clearance",
    contexts=[
        "Rectangular doorway: 90×200 cm (width×height). Rigid bookshelf face-on: 80×190 cm; its 80 cm side stays horizontal.",
        "Rectangular doorway: 90×200 cm (width×height). Rigid bookshelf face-on: 80×190 cm; its 190 cm side stays horizontal.",
    ],
    targets=[
        "Without turning, the bookshelf can pass straight through without contact.",
        "Without turning, the bookshelf cannot pass straight through without contact.",
    ],
    evidence=[
        dict(opening_cm=[90, 200], object_cm=[80, 190], horizontal_side=0),
        dict(opening_cm=[90, 200], object_cm=[80, 190], horizontal_side=1),
    ],
    context_diff="number",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    evidence_type="numeric",
    review_note="The same rigid rectangular bookshelf and doorway dimensions occur in both contexts. A quarter-turn changes which side is horizontal: 80-by-190 clears, but 190-by-80 fails on width. The stated side stays horizontal and targets prohibit turning or tilting to rescue passage.",
)

# --- F09: orientation_clearance / coin_slot ---
add_case(
    pair_id="F09a",
    family="orientation_clearance",
    scenario_group_id="coin_slot",
    rule="orientation_aligned",
    contexts=[
        "Slot height exceeds the coin's diameter; width falls between its thickness and diameter. Sam holds it vertically edge-first.",
        "Slot height exceeds the coin's diameter; width falls between its thickness and diameter. Sam holds it vertically face-first.",
    ],
    targets=[
        "Keeping this orientation, the coin can slide straight through.",
        "Keeping this orientation, the coin cannot slide straight through.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Slot height exceeds coin diameter; thickness < slot width < diameter. Vertical alignment and target wording fix orientation during passage.",
)
add_case(
    pair_id="F09b",
    family="orientation_clearance",
    scenario_group_id="coin_slot",
    rule="orientation_aligned",
    contexts=[
        "Slot height exceeds coin diameter; width lies between thickness and diameter. Sam turns the vertical, face-first coin edge-first.",
        "Slot height exceeds coin diameter; width lies between thickness and diameter. Sam does not turn the vertical, face-first coin edge-first.",
    ],
    targets=[
        "Keeping this orientation, the coin can slide straight through.",
        "Keeping this orientation, the coin cannot slide straight through.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Slot height and width bounds are stated; context negates turning the initially vertical, face-first coin edge-first, and targets preserve the resulting orientation.",
)
add_case(
    pair_id="F09c",
    family="orientation_clearance",
    scenario_group_id="coin_slot",
    rule="outcome_passes",
    contexts=[
        "Slot height exceeds coin diameter; width lies between thickness and diameter. Held edge-first or face-first, it can slide through.",
        "Slot height exceeds coin diameter; width lies between thickness and diameter. Held edge-first or face-first, it cannot slide through.",
    ],
    targets=[
        "The coin is held edge-first against the slot.",
        "The coin is held face-first against the slot.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="orientation_label",
    review_note="Slot dimension bounds match the forward variant and explicitly restrict orientation to edge-first or face-first.",
)

# --- F10: orientation_clearance / tabletop_hallway ---
add_case(
    pair_id="F10a",
    family="orientation_clearance",
    scenario_group_id="tabletop_hallway",
    rule="orientation_aligned",
    contexts=[
        "The flat tabletop is wider than the narrow hallway. Sam carries it on edge toward the hallway.",
        "The flat tabletop is wider than the narrow hallway. Sam carries it flat toward the hallway.",
    ],
    targets=[
        "The tabletop can pass through the hallway.",
        "The tabletop cannot pass through the hallway.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Wide flat panel turned onto its thin edge to clear a narrow hallway.",
)
add_case(
    pair_id="F10b",
    family="orientation_clearance",
    scenario_group_id="tabletop_hallway",
    rule="orientation_aligned",
    contexts=[
        "The tabletop's width exceeds hallway width, while its thickness is smaller. Held flat, Sam tilts it on edge.",
        "The tabletop's width exceeds hallway width, while its thickness is smaller. Held flat, Sam does not tilt it on edge.",
    ],
    targets=[
        "The tabletop can pass through the hallway.",
        "The tabletop cannot pass through the hallway.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Boundary-safe context negation of tilting a tabletop onto its edge with explicit width and thickness bounds.",
)
add_case(
    pair_id="F10c",
    family="orientation_clearance",
    scenario_group_id="tabletop_hallway",
    rule="outcome_passes",
    contexts=[
        "The tabletop is too wide for the hallway when flat but fits on edge. Sam carries it straight through.",
        "The tabletop is too wide for the hallway when flat but fits on edge. Both sides catch at the entrance.",
    ],
    targets=[
        "Sam is carrying the tabletop on edge.",
        "Sam is carrying the tabletop flat.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="orientation_label",
    review_note="Infer how Sam carries the tabletop from passage or blockage at the entrance. Its thickness clears the hallway on edge.",
)

add_case(
    pair_id="F10d",
    family="orientation_clearance",
    scenario_group_id="tabletop_hallway",
    rule="rectangular_clearance",
    contexts=[
        "Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 100 cm, height 220 cm.",
        "Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 140 cm, height 220 cm.",
    ],
    targets=[
        "Without turning, the tabletop can pass straight through without contact.",
        "Without turning, the tabletop cannot pass straight through without contact.",
    ],
    evidence=[
        dict(opening_cm=[120, 240], object_cm=[100, 220], horizontal_side=0),
        dict(opening_cm=[120, 240], object_cm=[140, 220], horizontal_side=0),
    ],
    context_diff="number",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    evidence_type="numeric",
    review_note="The rigid tabletop is held with the stated width and height across a rectangular hallway. Height clears in both contexts, while width alone changes the result. Straight contact-free passage without turning excludes rotating or tilting the tabletop.",
)
add_case(
    pair_id="F10e",
    family="orientation_clearance",
    scenario_group_id="tabletop_hallway",
    rule="rectangular_clearance",
    contexts=[
        "Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 100 cm, height 220 cm.",
        "Rectangular hallway: width 120 cm, height 240 cm. Rigid rectangular tabletop face-on: width 100 cm, height 260 cm.",
    ],
    targets=[
        "Without turning, the tabletop can pass straight through without contact.",
        "Without turning, the tabletop cannot pass straight through without contact.",
    ],
    evidence=[
        dict(opening_cm=[120, 240], object_cm=[100, 220], horizontal_side=0),
        dict(opening_cm=[120, 240], object_cm=[100, 260], horizontal_side=0),
    ],
    context_diff="number",
    target_diff="concept swap",
    context_manipulation="dimension_change",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    evidence_type="numeric",
    review_note="Width clears in both contexts, while height alone changes the result. Matched to F10d to test both necessary dimensions instead of a single size cue.",
)
add_case(
    pair_id="F10f",
    family="orientation_clearance",
    scenario_group_id="tabletop_hallway",
    rule="rectangular_clearance",
    contexts=[
        "Rectangular hallway: 120×240 cm (width×height). Rigid tabletop face-on: 100×220 cm; its 100 cm side stays horizontal.",
        "Rectangular hallway: 120×240 cm (width×height). Rigid tabletop face-on: 100×220 cm; its 220 cm side stays horizontal.",
    ],
    targets=[
        "Without turning, the tabletop can pass straight through without contact.",
        "Without turning, the tabletop cannot pass straight through without contact.",
    ],
    evidence=[
        dict(opening_cm=[120, 240], object_cm=[100, 220], horizontal_side=0),
        dict(opening_cm=[120, 240], object_cm=[100, 220], horizontal_side=1),
    ],
    context_diff="number",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    evidence_type="numeric",
    review_note="Tabletop and hallway dimensions stay fixed. A quarter-turn changes the horizontal side: 100-by-220 clears, while 220-by-100 exceeds hallway width. Current orientation must be maintained throughout straight passage.",
)

# --- F11: orientation_clearance / book_shelf ---
add_case(
    pair_id="F11a",
    family="orientation_clearance",
    scenario_group_id="book_shelf",
    rule="orientation_aligned",
    contexts=[
        "The hardcover book is taller than the shelf space. Sam holds the book flat at the shelf.",
        "The hardcover book is taller than the shelf space. Sam holds the book upright at the shelf.",
    ],
    targets=[
        "The book can slide onto the shelf.",
        "The book cannot slide onto the shelf.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Tall rigid book laid flat vs stood upright to clear a low shelf.",
)
add_case(
    pair_id="F11b",
    family="orientation_clearance",
    scenario_group_id="book_shelf",
    rule="orientation_aligned",
    contexts=[
        "The book's height exceeds shelf clearance, while its thickness is smaller. Held upright, Sam lays it flat.",
        "The book's height exceeds shelf clearance, while its thickness is smaller. Held upright, Sam does not lay it flat.",
    ],
    targets=[
        "The book can slide onto the shelf.",
        "The book cannot slide onto the shelf.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Boundary-safe context negation of laying a book flat with explicit height and thickness bounds.",
)
add_case(
    pair_id="F11c",
    family="orientation_clearance",
    scenario_group_id="book_shelf",
    rule="outcome_passes",
    contexts=[
        "Taller than the shelf gap, the thin book is held flat or upright. Sam slides it smoothly inside.",
        "Taller than the shelf gap, the thin book is held flat or upright. Its top hits the shelf above.",
    ],
    targets=[
        "Sam is holding the book flat.",
        "Sam is holding the book upright.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="orientation_label",
    review_note="Reverse/diagnostic inference from shelf clearance to book orientation; binary flat/upright restriction rules out intermediate tilt.",
)

add_case(
    pair_id="F11d",
    family="orientation_clearance",
    scenario_group_id="book_shelf",
    rule="assigned_orientation_aligned",
    contexts=[
        "Both books fit flat on this shelf, but are too tall upright. A lies flat; B stands upright.",
        "Both books fit flat on this shelf, but are too tall upright. B lies flat; A stands upright.",
    ],
    targets=[
        "Held this way, book A can slide onto the shelf.",
        "Held this way, book A cannot slide onto the shelf.",
    ],
    evidence=[
        dict(queried_entity="A", orientations=dict(A="aligned", B="crossed")),
        dict(queried_entity="A", orientations=dict(A="crossed", B="aligned")),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Both flat/upright descriptions are present in both contexts, with their A/B assignments swapped. Shared fit bounds and fixed-current-orientation targets isolate which book has which orientation.",
)

# --- F12: orientation_clearance / bottle_fridge_shelf ---
add_case(
    pair_id="F12a",
    family="orientation_clearance",
    scenario_group_id="bottle_fridge_shelf",
    rule="orientation_aligned",
    contexts=[
        "The sealed bottle is taller than the fridge shelf space. Sam holds it sideways at the shelf.",
        "The sealed bottle is taller than the fridge shelf space. Sam holds it upright at the shelf.",
    ],
    targets=[
        "The bottle can slide onto the fridge shelf.",
        "The bottle cannot slide onto the fridge shelf.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Tall sealed bottle laid sideways vs stood upright on a low fridge shelf.",
)
add_case(
    pair_id="F12b",
    family="orientation_clearance",
    scenario_group_id="bottle_fridge_shelf",
    rule="orientation_aligned",
    contexts=[
        "The bottle's height exceeds shelf clearance, while its diameter is smaller. Held upright, Sam lays it sideways.",
        "The bottle's height exceeds shelf clearance, while its diameter is smaller. Held upright, Sam does not lay it sideways.",
    ],
    targets=[
        "The bottle can slide onto the fridge shelf.",
        "The bottle cannot slide onto the fridge shelf.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Boundary-safe context negation of laying a bottle sideways with explicit height and diameter bounds.",
)
add_case(
    pair_id="F12c",
    family="orientation_clearance",
    scenario_group_id="bottle_fridge_shelf",
    rule="outcome_passes",
    contexts=[
        "Taller than the fridge shelf gap, the bottle is held sideways or upright. Sam slides it onto the shelf.",
        "Taller than the fridge shelf gap, the bottle is held sideways or upright. Its cap hits the upper shelf.",
    ],
    targets=[
        "Sam is holding the bottle sideways.",
        "Sam is holding the bottle upright.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="orientation_label",
    review_note="Reverse/diagnostic inference from fridge-shelf clearance to bottle orientation; binary sideways/upright restriction rules out intermediate tilt.",
)
add_case(
    pair_id="F12d",
    family="orientation_clearance",
    scenario_group_id="bottle_fridge_shelf",
    rule="orientation_aligned",
    contexts=[
        "The sealed bottle is taller than the fridge shelf space. Sam holds it horizontally at the shelf.",
        "The sealed bottle is taller than the fridge shelf space. Sam holds it vertically at the shelf.",
    ],
    targets=[
        "The bottle clears the upper fridge shelf.",
        "The bottle hits the upper fridge shelf.",
    ],
    evidence=[
        dict(orientation="aligned"),
        dict(orientation="crossed"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="orientation_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Synonym-contrast orientation variant using horizontally/vertically and clears/hits instead of sideways/upright and can/cannot slide.",
)

# --- F13: fitting_around / ring_finger ---
add_case(
    pair_id="F13a",
    family="fitting_around",
    scenario_group_id="ring_finger",
    rule="outer_gt_inner",
    contexts=[
        "The metal ring's opening is wider than Sam's finger.",
        "The metal ring's opening is narrower than Sam's finger.",
    ],
    targets=[
        "The ring can slide onto Sam's finger.",
        "The ring cannot slide onto Sam's finger.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Inverse clearance: compare the ring opening, not its external diameter, with the finger.",
)
add_case(
    pair_id="F13b",
    family="fitting_around",
    scenario_group_id="ring_finger",
    rule="outer_gt_inner",
    contexts=[
        "Sam's finger is narrower than the metal ring's opening.",
        "Sam's finger is wider than the metal ring's opening.",
    ],
    targets=[
        "The ring can slide onto Sam's finger.",
        "The ring cannot slide onto Sam's finger.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Finger named first; comparison explicitly refers to the ring opening.",
)
add_case(
    pair_id="F13c",
    family="fitting_around",
    scenario_group_id="ring_finger",
    rule="outer_gt_inner",
    contexts=[
        "The ring's opening is wider than Sam's finger.",
        "Sam's finger is wider than the ring's opening.",
    ],
    targets=[
        "The ring can slide onto Sam's finger.",
        "The ring cannot slide onto Sam's finger.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Same-word-bag entity swap for fitting around.",
)
add_case(
    pair_id="F13d",
    family="fitting_around",
    scenario_group_id="ring_finger",
    rule="outcome_passes",
    contexts=[
        "The metal ring is loose enough to slide over Sam's finger.",
        "The metal ring is too tight to slide over Sam's finger.",
    ],
    targets=[
        "The metal ring's opening is wider than Sam's finger.",
        "The metal ring's opening is no wider than Sam's finger.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Loose enough/too tight makes the fit diagnosis explicit rather than inferring size from a single failed attempt; no wider includes equality.",
)
add_case(
    pair_id="F13e",
    family="fitting_around",
    scenario_group_id="ring_finger",
    rule="outer_gt_inner",
    contexts=[
        "The metal ring's opening is larger across than Sam's finger.",
        "The metal ring's opening is smaller across than Sam's finger.",
    ],
    targets=[
        "The ring fits loosely onto Sam's finger.",
        "The ring is too tight for Sam's finger.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Synonym-contrast variant using larger/smaller across and fits loosely/too tight instead of wider/narrower and can/cannot slide.",
)
add_case(
    pair_id="F13f",
    family="fitting_around",
    scenario_group_id="ring_finger",
    rule="outer_gt_inner",
    contexts=[
        "Sam's finger is narrower than the metal ring's opening.",
        "The metal ring's opening is narrower than Sam's finger.",
    ],
    targets=[
        "The ring can slide onto Sam's finger.",
        "The ring cannot slide onto Sam's finger.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag entity swap using narrower instead of wider, removing positive-adjective polarity cues.",
)

# --- F14: fitting_around / sleeve_pipes ---
add_case(
    pair_id="F14a",
    family="fitting_around",
    scenario_group_id="sleeve_pipes",
    rule="outer_gt_inner",
    contexts=[
        "The metal sleeve's opening is wider than the copper pipe.",
        "The metal sleeve's opening is narrower than the copper pipe.",
    ],
    targets=[
        "The sleeve can slide over the pipe.",
        "The sleeve cannot slide over the pipe.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Rigid sleeve over pipe; compare the sleeve opening with the pipe exterior.",
)
add_case(
    pair_id="F14b",
    family="fitting_around",
    scenario_group_id="sleeve_pipes",
    rule="outer_gt_inner",
    contexts=[
        "The sleeve's opening is wider than the copper pipe.",
        "The copper pipe is wider than the sleeve's opening.",
    ],
    targets=[
        "The sleeve can slide over the pipe.",
        "The sleeve cannot slide over the pipe.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Same-word-bag entity swap for sleeve over pipe.",
)
add_case(
    pair_id="F14c",
    family="fitting_around",
    scenario_group_id="sleeve_pipes",
    rule="outer_monotonic_chain",
    contexts=[
        "The sleeve can slide over pipe A. Pipe B has a smaller outside diameter than pipe A.",
        "The sleeve is too tight for pipe A. Pipe B has a larger outside diameter than pipe A.",
    ],
    targets=[
        "The sleeve can slide over pipe B.",
        "The sleeve cannot slide over pipe B.",
    ],
    evidence=[
        dict(fits_ref=True, target_vs_ref="less"),
        dict(fits_ref=False, target_vs_ref="greater"),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="comparative_chain",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Monotonic fit inference compares outside diameters, not pipe wall thickness; negative reference explicitly identifies a too-tight fit.",
)
add_case(
    pair_id="F14d",
    family="fitting_around",
    scenario_group_id="sleeve_pipes",
    rule="outcome_passes",
    contexts=[
        "Pipe B has the same outside diameter as pipe A. The sleeve can slide over pipe A.",
        "Pipe B has the same outside diameter as pipe A. The sleeve cannot slide over pipe A.",
    ],
    targets=[
        "The sleeve can slide over pipe B.",
        "The sleeve cannot slide over pipe B.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Reference-pipe possibility negation with explicitly equal outside diameters.",
)
add_case(
    pair_id="F14e",
    family="fitting_around",
    scenario_group_id="sleeve_pipes",
    rule="outer_gt_inner",
    contexts=[
        "The copper pipe is narrower than the metal sleeve's opening.",
        "The copper pipe is wider than the metal sleeve's opening.",
    ],
    targets=[
        "The sleeve can slide over the pipe.",
        "The sleeve cannot slide over the pipe.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Matched to F14a's targets, with the pipe named first and narrower/wider polarity reversed; compare sensitivity to context phrasing.",
)
add_case(
    pair_id="F14f",
    family="fitting_around",
    scenario_group_id="sleeve_pipes",
    rule="outer_gt_inner",
    contexts=[
        "The metal sleeve's opening is wider than the copper pipe.",
        "The metal sleeve's opening is narrower than the copper pipe.",
    ],
    targets=[
        "The sleeve slides freely over the pipe.",
        "The sleeve is too tight for the pipe.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Exact F14a contexts with slides freely/too tight targets instead of can/cannot slide; compare sensitivity to target phrasing independently of context phrasing.",
)

# --- F16: fitting_around / lid_pot ---
add_case(
    pair_id="F16a",
    family="fitting_around",
    scenario_group_id="lid_pot",
    rule="outer_gt_inner",
    contexts=[
        "The round metal lid is wider than the pot's opening.",
        "The round metal lid is narrower than the pot's opening.",
    ],
    targets=[
        "The lid can completely cover the pot's opening.",
        "The lid cannot completely cover the pot's opening.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Covering inverse clearance: outer moving lid must be wider than the pot's opening.",
)
add_case(
    pair_id="F16b",
    family="fitting_around",
    scenario_group_id="lid_pot",
    rule="outer_gt_inner",
    contexts=[
        "The pot's opening is narrower than the round metal lid.",
        "The pot's opening is wider than the round metal lid.",
    ],
    targets=[
        "The lid can completely cover the pot's opening.",
        "The lid cannot completely cover the pot's opening.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Pot opening named first, flipping wider/narrower polarity.",
)
add_case(
    pair_id="F16c",
    family="fitting_around",
    scenario_group_id="lid_pot",
    rule="outer_gt_inner",
    contexts=[
        "The flat metal lid is wider than the pot's opening.",
        "The pot's opening is wider than the flat metal lid.",
    ],
    targets=[
        "The lid rests on the pot's rim.",
        "The lid slips inside the pot.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="action_antonym",
    review_note="Same-word-bag entity swap for lid covering a pot.",
)
add_case(
    pair_id="F16d",
    family="fitting_around",
    scenario_group_id="lid_pot",
    rule="outcome_passes",
    contexts=[
        "Centered horizontally on the round pot, the flat metal lid rests across the rim.",
        "Centered horizontally on the round pot, the flat metal lid drops into the pot.",
    ],
    targets=[
        "The pot's opening is no wider than the flat metal lid.",
        "The pot's opening is wider than the flat metal lid.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="B_A",
    target_template_id="relation_antonym",
    review_note="Reverse/diagnostic lid-pot coverage; centered horizontal placement and 'no wider' settle the equality boundary.",
)
add_case(
    pair_id="F16e",
    family="fitting_around",
    scenario_group_id="lid_pot",
    rule="outer_gt_inner",
    contexts=[
        "The round metal lid has a larger diameter than the pot's opening.",
        "The round metal lid has a smaller diameter than the pot's opening.",
    ],
    targets=[
        "The lid spans the top of the pot.",
        "The lid slips inside the pot.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Synonym-contrast variant using larger/smaller diameter and spans the top/slips inside instead of wider/narrower and can/cannot cover.",
)

# --- F17: fitting_around / cap_bottle ---
add_case(
    pair_id="F17a",
    family="fitting_around",
    scenario_group_id="cap_bottle",
    rule="outer_gt_inner",
    contexts=[
        "The plastic bottle cap's opening is wider than the bottle's neck.",
        "The plastic bottle cap's opening is narrower than the bottle's neck.",
    ],
    targets=[
        "The cap can slip over the bottle's neck.",
        "The cap cannot slip over the bottle's neck.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Inverse clearance: compare the cap opening with the bottle neck exterior.",
)
add_case(
    pair_id="F17b",
    family="fitting_around",
    scenario_group_id="cap_bottle",
    rule="outer_gt_inner",
    contexts=[
        "The bottle's neck is narrower than the plastic bottle cap's opening.",
        "The bottle's neck is wider than the plastic bottle cap's opening.",
    ],
    targets=[
        "The cap can slip over the bottle's neck.",
        "The cap cannot slip over the bottle's neck.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Bottle neck named first; comparison explicitly refers to the cap opening.",
)
add_case(
    pair_id="F17c",
    family="fitting_around",
    scenario_group_id="cap_bottle",
    rule="outer_gt_inner",
    contexts=[
        "The cap's opening is wider than the bottle's neck.",
        "The bottle's neck is wider than the cap's opening.",
    ],
    targets=[
        "The cap can slip over the bottle's neck.",
        "The cap cannot slip over the bottle's neck.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Same-word-bag entity swap for bottle cap over bottle neck.",
)
add_case(
    pair_id="F17d",
    family="fitting_around",
    scenario_group_id="cap_bottle",
    rule="outcome_passes",
    contexts=[
        "The rigid cap is loose enough to slide over the bottle's neck.",
        "The rigid cap is too tight to slide over the bottle's neck.",
    ],
    targets=[
        "The cap's opening is wider than the bottle's neck.",
        "The cap's opening is no wider than the bottle's neck.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="A_B",
    target_template_id="relation_antonym",
    review_note="Rigid cap with loose enough/too tight fit diagnosis; compare cap opening with neck exterior, including equality in no wider.",
)

# --- F21: containment_capacity / jar_marbles ---
add_case(
    pair_id="F21a",
    family="containment_capacity",
    scenario_group_id="jar_marbles",
    rule="has_capacity",
    contexts=[
        "The glass jar is half full of marbles.",
        "The glass jar is completely full of marbles.",
    ],
    targets=[
        "More marbles can fit inside the jar.",
        "More marbles cannot fit inside the jar.",
    ],
    evidence=[
        dict(has_capacity=True),
        dict(has_capacity=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Storage fullness with rigid marbles; adding the same item avoids size ambiguity.",
)
add_case(
    pair_id="F21b",
    family="containment_capacity",
    scenario_group_id="jar_marbles",
    rule="has_capacity",
    contexts=[
        "The jar still has space deeper than a marble above the marbles.",
        "The jar has no empty space left above the marbles.",
    ],
    targets=[
        "More marbles can fit inside the jar.",
        "More marbles cannot fit inside the jar.",
    ],
    evidence=[
        dict(has_capacity=True),
        dict(has_capacity=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Presence vs absence negation of remaining marble-sized storage space.",
)
add_case(
    pair_id="F21c",
    family="containment_capacity",
    scenario_group_id="jar_marbles",
    rule="outcome_passes",
    contexts=[
        "When Sam drops one more marble in, it settles inside the glass jar.",
        "When Sam drops one more marble in, it spills over the glass jar.",
    ],
    targets=[
        "The jar still had empty space left.",
        "The jar was already completely full.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Reverse/diagnostic inference from adding one more marble to prior jar capacity.",
)
add_case(
    pair_id="F21d",
    family="containment_capacity",
    scenario_group_id="jar_marbles",
    rule="has_capacity",
    contexts=[
        "The glass jar is only partly filled with marbles.",
        "The glass jar is filled to the brim with marbles.",
    ],
    targets=[
        "The jar still has room for more marbles.",
        "The jar has no room for more marbles.",
    ],
    evidence=[
        dict(has_capacity=True),
        dict(has_capacity=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Synonym-contrast capacity variant using partly filled/filled to the brim and still has room/has no room.",
)

for pid, first_jar, seeks_space, targets in (
    ("F21e", "red", True, [
        "More marbles can fit inside the red jar.",
        "More marbles can fit inside the blue jar.",
    ]),
    ("F21f", "blue", False, [
        "The blue jar has no room for more marbles.",
        "The red jar has no room for more marbles.",
    ]),
):
    add_case(
        pair_id=pid,
        family="containment_capacity",
        scenario_group_id="jar_marbles",
        rule="jar_fill_assignment",
        contexts=[
            "The red jar is half full of marbles. The blue jar is completely full of marbles.",
            "The blue jar is half full of marbles. The red jar is completely full of marbles.",
        ],
        targets=targets,
        evidence=[dict(half_full=jar, target1_jar=first_jar, seeks_space=seeks_space)
                  for jar in ("red", "blue")],
        context_diff="variable swap",
        target_diff="variable swap",
        context_manipulation="role_swap",
        inference_direction="forward",
        context_entity_order="swapped",
        target_entity_order="swapped",
        target_template_id="jar_has_room" if seeks_space else "jar_no_room",
        polarity_id="affirmative" if seeks_space else "negative",
        review_note="The jars exchange fill levels. Only the color changes between the two targets.",
    )

# --- F22: path_obstruction / door_open_box ---
add_case(
    pair_id="F22a",
    family="path_obstruction",
    scenario_group_id="door_open_box",
    rule="path_clear",
    contexts=[
        "The door works normally. A fixed box sits outside the door's swing path; everything else is clear.",
        "The door works normally. A fixed box sits inside the door's swing path; everything else is clear.",
    ],
    targets=[
        "The door can open all the way.",
        "The door cannot open all the way.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="One-word outside/inside position contrast; normal door operation, fixed box, and otherwise clear swing path are shared premises.",
)
add_case(
    pair_id="F22b",
    family="path_obstruction",
    scenario_group_id="door_open_box",
    rule="clearance_gt",
    contexts=[
        "In the door's swing line, the fixed box sits farther from the hinge than the door's width.",
        "In the door's swing line, the fixed box sits closer to the hinge than the door's width.",
    ],
    targets=[
        "The door clears the box.",
        "The door hits the box.",
    ],
    evidence=[
        dict(clearance_vs_object="greater"),
        dict(clearance_vs_object="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Explicit sweep-radius comparison from the hinge along the door's swing line.",
)
add_case(
    pair_id="F22c",
    family="path_obstruction",
    scenario_group_id="door_open_box",
    rule="path_clear",
    contexts=[
        "The door works normally. Its swing path contains no fixed box or other obstruction.",
        "The door works normally. Its swing path contains a fixed box and no other obstruction.",
    ],
    targets=[
        "The door can open all the way.",
        "The door cannot open all the way.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Normal door operation and an otherwise unobstructed swing path; negation concerns the named fixed box.",
)
add_case(
    pair_id="F22d",
    family="path_obstruction",
    scenario_group_id="door_open_box",
    rule="path_clear",
    contexts=[
        "The door works normally. A fixed box sits out of the way of its swing; nothing else interferes.",
        "The door works normally. A fixed box sits in the way of its swing; nothing else interferes.",
    ],
    targets=[
        "The door swings fully open.",
        "The door stops against the box.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Synonym-contrast obstruction variant using out of/in the way of its swing and swings fully open/stops against the box.",
)

# --- F23: path_obstruction / door_shut_block ---
add_case(
    pair_id="F23a",
    family="path_obstruction",
    scenario_group_id="door_shut_block",
    rule="path_clear",
    contexts=[
        "A thick wooden block sits beside the doorway.",
        "A thick wooden block sits inside the doorway.",
    ],
    targets=[
        "The door can shut all the way.",
        "The door cannot shut all the way.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Door closure blocked vs clear by moving the same block.",
)
add_case(
    pair_id="F23b",
    family="path_obstruction",
    scenario_group_id="door_shut_block",
    rule="path_clear",
    contexts=[
        "The wooden block sits clear of the doorway.",
        "The wooden block sits squarely in the doorway.",
    ],
    targets=[
        "The door swings completely shut.",
        "The door hits the block.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Paraphrased doorway obstruction with collision target.",
)
add_case(
    pair_id="F23c",
    family="path_obstruction",
    scenario_group_id="door_shut_block",
    rule="path_clear",
    contexts=[
        "The door works normally. Its closing path contains no fixed block or other obstruction.",
        "The door works normally. Its closing path contains a fixed block and no other obstruction.",
    ],
    targets=[
        "The door can shut all the way.",
        "The door cannot shut all the way.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Normal door operation and an otherwise unobstructed closing path; negation concerns the named fixed block.",
)

# --- F24: path_obstruction / driveway_van ---
add_case(
    pair_id="F24a",
    family="path_obstruction",
    scenario_group_id="driveway_van",
    rule="path_clear",
    contexts=[
        "The car sits in the narrow driveway. A delivery van is parked far past the exit. Everything else is clear.",
        "The car sits in the narrow driveway. A delivery van is parked right across the exit. Everything else is clear.",
    ],
    targets=[
        "The car can pull out of the driveway.",
        "The car cannot pull out of the driveway.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Car is explicitly inside the driveway; van placement changes against a shared otherwise-clear setting.",
)
add_case(
    pair_id="F24b",
    family="path_obstruction",
    scenario_group_id="driveway_van",
    rule="path_clear",
    contexts=[
        "The car sits in the narrow driveway. No van blocks its exit; everything else is clear.",
        "The car sits in the narrow driveway. A van blocks its exit; everything else is clear.",
    ],
    targets=[
        "The car can pull out of the driveway.",
        "The car cannot pull out of the driveway.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Car location and an otherwise clear exit are shared; No/A is the only context difference.",
)
add_case(
    pair_id="F24c",
    family="path_obstruction",
    scenario_group_id="driveway_van",
    rule="path_clear",
    contexts=[
        "The car sits in the narrow driveway. The delivery van sits clear of the exit. Everything else is clear.",
        "The car sits in the narrow driveway. The delivery van sits right across the exit. Everything else is clear.",
    ],
    targets=[
        "The car drives straight out of the driveway.",
        "The car is trapped inside the driveway.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Car is explicitly inside the driveway; van placement changes against a shared otherwise-clear setting.",
)
add_case(
    pair_id="F24d",
    family="path_obstruction",
    scenario_group_id="driveway_van",
    rule="path_clear",
    contexts=[
        "In the narrow dead-end driveway, the car sits between the parked van and the street.",
        "In the narrow dead-end driveway, the parked van sits between the car and the street.",
    ],
    targets=[
        "The car can pull out onto the street.",
        "The car cannot pull out onto the street.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag 1D ordering swap in a narrow dead-end driveway with no blocking/clearing cue words.",
)

# --- F25: path_obstruction / bike_path_log ---
add_case(
    pair_id="F25a",
    family="path_obstruction",
    scenario_group_id="bike_path_log",
    rule="path_clear",
    contexts=[
        "A thick fallen log lies beside the narrow bike path.",
        "A thick fallen log lies across the narrow bike path.",
    ],
    targets=[
        "Sam can ride straight down the bike path.",
        "Sam cannot ride straight down the bike path.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Narrow outdoor bike path blocked vs clear by fallen log placement.",
)
add_case(
    pair_id="F25b",
    family="path_obstruction",
    scenario_group_id="bike_path_log",
    rule="path_clear",
    contexts=[
        "No fixed log blocks the narrow bike path; the rest of the path is clear.",
        "A fixed log blocks the narrow bike path; the rest of the path is clear.",
    ],
    targets=[
        "Sam can ride straight down the bike path.",
        "Sam cannot ride straight down the bike path.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="No/A minimal contrast; a fixed log is the only possible path obstruction.",
)
add_case(
    pair_id="F25c",
    family="path_obstruction",
    scenario_group_id="bike_path_log",
    rule="outcome_passes",
    contexts=[
        "The log is too high to ride over. Sam can ride past it without leaving the narrow path.",
        "The log is too high to ride over. Sam cannot ride past it without leaving the narrow path.",
    ],
    targets=[
        "The log leaves part of the path open.",
        "The log blocks the full width of the path.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Accepted can/cannot contrast replaces voluntary stopping; targets contrast partial opening against full-width blocking so partial-intrusion logs are handled cleanly.",
)
add_case(
    pair_id="F25d",
    family="path_obstruction",
    scenario_group_id="bike_path_log",
    rule="path_clear",
    contexts=[
        "The narrow bike path is otherwise clear. A thick fixed log sits off the trail.",
        "The narrow bike path is otherwise clear. A thick fixed log spans the trail.",
    ],
    targets=[
        "Sam rides smoothly past the log.",
        "Sam has to stop at the log.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Synonym-contrast obstruction variant using sits off/spans the trail and rides smoothly past/has to stop at.",
)
add_case(
    pair_id="F25e",
    family="path_obstruction",
    scenario_group_id="bike_path_log",
    rule="path_clear",
    contexts=[
        "Sam bikes in the right lane of the fenced path. A fixed log lies across the left lane.",
        "Sam bikes in the right lane of the fenced path. A fixed log lies across the right lane.",
    ],
    targets=[
        "Staying in lane, Sam can ride straight past.",
        "Staying in lane, Sam cannot ride straight past.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Neutral left/right lane-matching obstruction contrast; staying in lane rules out swerving around the fixed log.",
)

# --- F26: path_obstruction / train_track_block ---
add_case(
    pair_id="F26a",
    family="path_obstruction",
    scenario_group_id="train_track_block",
    rule="path_clear",
    contexts=[
        "A heavy wooden block sits beside the toy train track.",
        "A heavy wooden block sits on the toy train track.",
    ],
    targets=[
        "The toy train rolls past the block.",
        "The toy train hits the block.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Fixed-rail obstruction with block beside vs on the toy train track.",
)
add_case(
    pair_id="F26b",
    family="path_obstruction",
    scenario_group_id="train_track_block",
    rule="path_clear",
    contexts=[
        "The toy train works normally. No fixed block spans the middle of its track. Everything else is clear.",
        "The toy train works normally. A fixed block spans the middle of its track. Everything else is clear.",
    ],
    targets=[
        "The toy train can roll the full length of the track.",
        "The toy train cannot roll the full length of the track.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="The train must travel the full length of the track. Only the presence of the block changes.",
)
add_case(
    pair_id="F26c",
    family="path_obstruction",
    scenario_group_id="train_track_block",
    rule="outcome_passes",
    contexts=[
        "The working toy train can roll past the fixed block without touching it.",
        "The working toy train cannot roll past the fixed block without touching it.",
    ],
    targets=[
        "The block is clear of the train's path.",
        "The block is in the train's path.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Accepted can/cannot contact-free passage contrast with a working train and fixed block. Targets refer to the train body path rather than the rails alone.",
)
add_case(
    pair_id="F26d",
    family="path_obstruction",
    scenario_group_id="train_track_block",
    rule="path_clear",
    contexts=[
        "On a straight single track, the toy train sits between the fixed block and the tunnel.",
        "On a straight single track, the fixed block sits between the toy train and the tunnel.",
    ],
    targets=[
        "The toy train can reach the tunnel.",
        "The toy train cannot reach the tunnel.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag 1D spatial ordering swap along a single track with no blocking/clearing cue words.",
)
add_case(
    pair_id="F26e",
    family="path_obstruction",
    scenario_group_id="train_track_block",
    rule="path_clear",
    contexts=[
        "The toy train runs on track A. A fixed wooden block spans the middle of track B.",
        "The toy train runs on track A. A fixed wooden block spans the middle of track A.",
    ],
    targets=[
        "The toy train can roll the full length of its track.",
        "The toy train cannot roll the full length of its track.",
    ],
    evidence=[
        dict(path_clear=True),
        dict(path_clear=False),
    ],
    context_diff="other",
    target_diff="concept swap",
    context_manipulation="position_flip",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="The train must travel the full length of track A. Only the track with the block changes.",
)


# --- F27: containment_capacity / box_block_stack ---
add_case(
    pair_id="F27a",
    family="containment_capacity",
    scenario_group_id="box_block_stack",
    rule="contents_within_rim",
    contexts=[
        "The top of the block stack sits below the box's rim.",
        "The top of the block stack sits above the box's rim.",
    ],
    targets=[
        "The flat lid can close without moving the blocks.",
        "The flat lid cannot close without moving the blocks.",
    ],
    evidence=[
        dict(top_vs_rim="less"),
        dict(top_vs_rim="greater"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Rigid block stack relative to the box rim; the flat lid must close without moving or compressing the blocks. Below/above changes one word.",
)

add_case(
    pair_id="F27b",
    family="containment_capacity",
    scenario_group_id="box_block_stack",
    rule="contents_within_rim",
    contexts=[
        "The box's rim is higher than the top of the block stack.",
        "The top of the block stack is higher than the box's rim.",
    ],
    targets=[
        "The flat lid can close without moving the blocks.",
        "The flat lid cannot close without moving the blocks.",
    ],
    evidence=[
        dict(top_vs_rim="less"),
        dict(top_vs_rim="greater"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag entity swap comparing the box rim with the rigid stack top; target preserves the block arrangement.",
)

add_case(
    pair_id="F27c",
    family="containment_capacity",
    scenario_group_id="box_block_stack",
    rule="contents_within_rim",
    contexts=[
        "No wooden block sticks above the box's rim.",
        "A wooden block sticks above the box's rim.",
    ],
    targets=[
        "The flat lid can close without moving the blocks.",
        "The flat lid cannot close without moving the blocks.",
    ],
    evidence=[
        dict(top_vs_rim="equal"),
        dict(top_vs_rim="greater"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="No/A minimal contrast for rigid blocks protruding above the rim. The flat lid may rest on flush blocks; targets forbid moving the contents.",
)

add_case(
    pair_id="F27d",
    family="containment_capacity",
    scenario_group_id="box_block_stack",
    rule="outcome_passes",
    contexts=[
        "Sam lowers the box's flat lid straight down; it rests on the rim without touching the blocks.",
        "Sam lowers the box's flat lid straight down; it hits the blocks before reaching the rim.",
    ],
    targets=[
        "The blocks stay below the rim.",
        "The blocks stick out above the rim.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_template_id="relation_antonym",
    review_note="Reverse/diagnostic inference from lowering the box's flat lid straight down: resting on the rim without touching vs hitting the blocks before reaching the rim.",
)
add_case(
    pair_id="F27e",
    family="containment_capacity",
    scenario_group_id="box_block_stack",
    rule="contents_within_rim",
    contexts=[
        "The top of the block stack stays under the box's rim.",
        "The top of the block stack extends past the box's rim.",
    ],
    targets=[
        "The flat lid shuts cleanly over the blocks.",
        "The flat lid hits the top block.",
    ],
    evidence=[
        dict(top_vs_rim="less"),
        dict(top_vs_rim="greater"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Synonym-contrast variant using stays under/extends past and shuts cleanly over/hits the top block instead of below/above and can/cannot close.",
)

def add_containment_variant(source_id, variant_id, note, **changes):
    source = next(c for c in CASES if c["pair_id"] == source_id)
    CASES.append(dict(source, pair_id=variant_id, review_note=note, **changes))


add_containment_variant(
    "F27b", "F27f", "Reverse both subjects and use lower to preserve the rim and stack ordering.",
    contexts=[
        "The top of the block stack is lower than the box's rim.",
        "The box's rim is lower than the top of the block stack.",
    ],
)
add_containment_variant(
    "F27b", "F27g", "Keep the higher comparisons and predict where the lid stops as it is lowered.",
    targets=[
        "The flat lid rests directly on the rim.",
        "The flat lid hits the blocks before reaching the rim.",
    ],
    target_template_id="lid_contact",
)

# --- F28: containment_capacity / box_cube_space ---
add_case(
    pair_id="F28a",
    family="containment_capacity",
    scenario_group_id="box_cube_space",
    rule="cubic_space_fit",
    contexts=[
        "The box has a cube-shaped space left, larger than the wooden cube.",
        "The box has a cube-shaped space left, smaller than the wooden cube.",
    ],
    targets=[
        "The wooden cube can fit entirely inside that space.",
        "The wooden cube cannot fit entirely inside that space.",
    ],
    evidence=[
        dict(space_vs_cube="greater"),
        dict(space_vs_cube="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Remaining capacity is a cube-shaped space; comparing two cubes establishes fit in all three dimensions. Entire containment, rather than passage through an entrance, is queried.",
)

add_case(
    pair_id="F28b",
    family="containment_capacity",
    scenario_group_id="box_cube_space",
    rule="cubic_space_fit",
    contexts=[
        "The box's remaining cube-shaped space is larger than the wooden cube.",
        "The wooden cube is larger than the box's remaining cube-shaped space.",
    ],
    targets=[
        "The wooden cube can fit entirely inside that space.",
        "The wooden cube cannot fit entirely inside that space.",
    ],
    evidence=[
        dict(space_vs_cube="greater"),
        dict(space_vs_cube="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag entity swap between remaining cubic space and the rigid cube; larger moving object reverses the fit judgment.",
)

add_case(
    pair_id="F28c",
    family="containment_capacity",
    scenario_group_id="box_cube_space",
    rule="cubic_space_fit",
    contexts=[
        "The box's remaining cube-shaped space is big enough for the wooden cube.",
        "The box's remaining cube-shaped space is not big enough for the wooden cube.",
    ],
    targets=[
        "The wooden cube can fit entirely inside that space.",
        "The wooden cube cannot fit entirely inside that space.",
    ],
    evidence=[
        dict(space_vs_cube="equal"),
        dict(space_vs_cube="less"),
    ],
    context_diff="negation",
    target_diff="concept swap",
    context_manipulation="negation",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Is/is not big enough negation. Entire containment permits boundary contact: the positive structured example includes equal cube dimensions; the negative space is smaller.",
)

add_case(
    pair_id="F28d",
    family="containment_capacity",
    scenario_group_id="box_cube_space",
    rule="cubic_space_fit",
    contexts=[
        "The wooden cube is smaller than the remaining open space in the box in every direction.",
        "The wooden cube is bigger than the remaining open space in the box in every direction.",
    ],
    targets=[
        "The wooden cube can fit entirely inside that space.",
        "The wooden cube cannot fit entirely inside that space.",
    ],
    evidence=[
        dict(space_vs_cube="greater"),
        dict(space_vs_cube="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Cube-first reversed-polarity comparison across every direction, flipping smaller/bigger polarity relative to F28a.",
)


add_containment_variant(
    "F28b", "F28e", "Reverse both subjects and use smaller to preserve the space and cube ordering.",
    contexts=[
        "The wooden cube is smaller than the box's remaining cube-shaped space.",
        "The box's remaining cube-shaped space is smaller than the wooden cube.",
    ],
)

# Each diagnostic includes only matched rows. A base item may participate in multiple controls.
CONTAINMENT_CONTROLS = {
    "jar_target_polarity": {"F21e": "has_room", "F21f": "no_room"},
    "rim_comparative": {"F27b": "higher", "F27f": "lower"},
    "lid_target_form": {"F27b": "can_cannot", "F27g": "contact"},
    "cube_comparative": {"F28b": "larger", "F28e": "smaller"},
}
MENTION_ORDER_PAIRS = (
    ("F01f", "F01h"), ("F07g", "F07i"), ("F11e", "F11f"),
    ("F29d", "F29e"), ("F26f", "F26i"),
)
DIMENSION_PAIRS = (
    ("F08d", "F08g"), ("F08e", "F08h"),
    ("F10d", "F10g"), ("F10e", "F10h"),
)
MATCHED_CONTROLS = {
    **CONTAINMENT_CONTROLS,
    "varying_dimension_owner": {
        pid: owner for pair in DIMENSION_PAIRS
        for pid, owner in zip(pair, ("object", "opening"))
    },
    "successful_entity_position": {
        pid: position for pair in MENTION_ORDER_PAIRS
        for pid, position in zip(pair, ("first", "second"))
    },
    "context_voice": {
        "F22e": "active", "F22f": "passive",
        "F24e": "active", "F24f": "passive",
        "F27d": "active", "F27h": "passive",
    },
    "target_voice": {
        "F16a": "active", "F16f": "passive",
        "F16b": "active", "F16g": "passive",
        "F26g": "active", "F26h": "passive",
    },
    "fit_target_form": {
        "F01a": "can_cannot", "F01g": "outcome",
        "F05a": "can_cannot", "F05e": "outcome",
        "F07f": "can_cannot", "F07h": "outcome",
        "F17a": "can_cannot", "F17e": "outcome",
    },
}
MATCHED_CONTROL_PAIRS = (
    *MENTION_ORDER_PAIRS,
    *DIMENSION_PAIRS,
    ("F21e", "F21f"), ("F27b", "F27f"), ("F27b", "F27g"), ("F28b", "F28e"),
    ("F22e", "F22f"), ("F24e", "F24f"), ("F27d", "F27h"),
    ("F16a", "F16f"), ("F16b", "F16g"), ("F26g", "F26h"),
    ("F01a", "F01g"), ("F05a", "F05e"), ("F07f", "F07h"), ("F17a", "F17e"),
)


def containment_metadata(pid):
    labels = {}
    for field, mapping in MATCHED_CONTROLS.items():
        if pid in mapping:
            labels[field] = mapping[pid]
    matched = [b if a == pid else a for a, b in MATCHED_CONTROL_PAIRS if pid in (a, b)]
    if matched:
        labels["matched_pair_ids"] = matched
    return labels


# --- F29: fitting_around / washer_bolt ---
add_case(
    pair_id="F29a",
    family="fitting_around",
    scenario_group_id="washer_bolt",
    rule="outer_gt_inner",
    contexts=[
        "Washer A has a wider hole than washer B. Only one slips over the steel bolt.",
        "Washer B has a wider hole than washer A. Only one slips over the steel bolt.",
    ],
    targets=[
        "Washer A can slip over the bolt.",
        "Washer A cannot slip over the bolt.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag outer-varies elimination: when only one rigid washer slips over a bolt, the washer with the wider hole must be the one that fits.",
)
add_case(
    pair_id="F29b",
    family="fitting_around",
    scenario_group_id="washer_bolt",
    rule="outer_gt_inner",
    contexts=[
        "Bolt A is thicker than bolt B. The metal washer slips over only one bolt.",
        "Bolt B is thicker than bolt A. The metal washer slips over only one bolt.",
    ],
    targets=[
        "The washer can slip over bolt B.",
        "The washer cannot slip over bolt B.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="can_cannot",
    review_note="Exact same-word-bag inner-varies elimination: when a fixed washer slips over only one bolt, it must slip over the thinner bolt, reversing the polarity of F29a.",
)
add_case(
    pair_id="F29c",
    family="fitting_around",
    scenario_group_id="washer_bolt",
    rule="outer_gt_inner",
    contexts=[
        "The steel bolt is smaller across than the metal washer's hole.",
        "The steel bolt is larger across than the metal washer's hole.",
    ],
    targets=[
        "The washer can slip over the bolt.",
        "The washer cannot slip over the bolt.",
    ],
    evidence=[
        dict(outer_vs_inner="greater"),
        dict(outer_vs_inner="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Bolt-first anti-correlated comparison where smaller across maps to fitting and larger across maps to not fitting.",
)


# =============================================================================
# v0.17 linguistic diversity additions: target entity swaps, context/target voice,
# and non-can/cannot physical outcome target forms.
# =============================================================================

# --- Target entity swaps (exact word-bag swaps in both contexts and targets) ---
add_case(
    pair_id="F01f", family="1d_clearance", scenario_group_id="bridge_truck", rule="clearance_gt",
    contexts=[
        "Truck A sits lower than the bridge, while truck B sits higher than the bridge.",
        "Truck B sits lower than the bridge, while truck A sits higher than the bridge.",
    ],
    targets=[
        "Truck A passes under the bridge, while truck B hits it.",
        "Truck B passes under the bridge, while truck A hits it.",
    ],
    evidence=[dict(clearance_vs_object="greater"), dict(clearance_vs_object="less")],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Exact word-bag swap in both contexts and targets for two trucks approaching a bridge.",
)
add_containment_variant(
    "F07f", "F07g",
    "Target entity-swap counterpart to F07f comparing both wooden poles without can/cannot wording.",
    targets=[
        "Held this way, pole A clears the doorway while pole B jams.",
        "Held this way, pole B clears the doorway while pole A jams.",
    ],
    TargetDiff="variable swap", target_entity_order="swapped", target_template_id="relation_swap",
)
add_containment_variant(
    "F11d", "F11e",
    "Target entity-swap counterpart to F11d comparing both books without can/cannot wording.",
    targets=[
        "Held this way, book A slides onto the shelf; book B hits.",
        "Held this way, book B slides onto the shelf; book A hits.",
    ],
    TargetDiff="variable swap", target_entity_order="swapped", target_template_id="relation_swap",
)
add_containment_variant(
    "F29a", "F29d",
    "Target entity-swap counterpart to F29a comparing both washers without can/cannot wording.",
    targets=[
        "Washer A slips over the bolt, while washer B is too tight.",
        "Washer B slips over the bolt, while washer A is too tight.",
    ],
    TargetDiff="variable swap", target_entity_order="swapped", target_template_id="relation_swap",
)
add_case(
    pair_id="F26f", family="path_obstruction", scenario_group_id="train_track_block", rule="path_clear",
    contexts=[
        "On separate straight tracks, the red train's track is clear while a fixed block sits on the blue train's track.",
        "On separate straight tracks, the blue train's track is clear while a fixed block sits on the red train's track.",
    ],
    targets=[
        "The red train rolls freely while the blue train stops short.",
        "The blue train rolls freely while the red train stops short.",
    ],
    evidence=[dict(path_clear=True), dict(path_clear=False)],
    context_diff="variable swap", target_diff="variable swap", context_manipulation="role_swap",
    inference_direction="forward", context_entity_order="swapped", target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Exact word-bag swap in both contexts and targets for two working trains on separate tracks.",
)

# --- Matched context_voice pairs (active vs. passive, fixed targets & gold) ---
add_case(
    pair_id="F22e", family="path_obstruction", scenario_group_id="door_open_box", rule="path_clear",
    contexts=[
        "The door works normally. Sam sets a fixed box outside the door's swing path; nothing else interferes.",
        "The door works normally. Sam sets a fixed box inside the door's swing path; nothing else interferes.",
    ],
    targets=[
        "The door swings fully open.",
        "The door stops against the box.",
    ],
    evidence=[dict(path_clear=True), dict(path_clear=False)],
    context_diff="antonym", target_diff="concept swap", context_manipulation="position_flip",
    inference_direction="forward", context_entity_order="not_applicable",
    target_template_id="action_antonym",
    review_note="Active-voice baseline for door/box path obstruction with concrete swing/stop targets.",
)
add_containment_variant(
    "F22e", "F22f",
    "Passive-voice counterpart to F22e holding the door-swing targets and gold evidence fixed.",
    contexts=[
        "The door works normally. A fixed box is set by Sam outside the door's swing path; nothing else interferes.",
        "The door works normally. A fixed box is set by Sam inside the door's swing path; nothing else interferes.",
    ],
)
add_case(
    pair_id="F24e", family="path_obstruction", scenario_group_id="driveway_van", rule="path_clear",
    contexts=[
        "The car sits in the driveway. Leo parks a van far past the exit; everything else is clear.",
        "The car sits in the driveway. Leo parks a van right across the exit; everything else is clear.",
    ],
    targets=[
        "The car can pull out of the driveway.",
        "The car cannot pull out of the driveway.",
    ],
    evidence=[dict(path_clear=True), dict(path_clear=False)],
    context_diff="antonym", target_diff="concept swap", context_manipulation="position_flip",
    inference_direction="forward", context_entity_order="not_applicable",
    target_template_id="can_cannot",
    review_note="Active-voice baseline for driveway/van obstruction matched to passive F24f.",
)
add_containment_variant(
    "F24e", "F24f",
    "Passive-voice counterpart to F24e holding the driveway targets and gold evidence fixed.",
    contexts=[
        "The car sits in the driveway. A van is parked by Leo far past the exit; everything else is clear.",
        "The car sits in the driveway. A van is parked by Leo right across the exit; everything else is clear.",
    ],
)
add_containment_variant(
    "F27d", "F27h",
    "Passive-voice counterpart to F27d holding the reverse-diagnostic rim targets and gold evidence fixed.",
    contexts=[
        "The box's flat lid is lowered straight down by Sam; it rests on the rim without touching the blocks.",
        "The box's flat lid is lowered straight down by Sam; it hits the blocks before reaching the rim.",
    ],
)

# --- Matched target_voice pairs (active vs. passive targets, fixed contexts & gold) ---
add_containment_variant(
    "F16a", "F16f",
    "Passive-target counterpart to F16a holding lid-first contexts and gold evidence fixed.",
    targets=[
        "The pot's opening can be completely covered by the lid.",
        "The pot's opening cannot be completely covered by the lid.",
    ],
    target_entity_order="B_A",
)
add_containment_variant(
    "F16b", "F16g",
    "Passive-target counterpart to F16b holding pot-first contexts and gold evidence fixed.",
    targets=[
        "The pot's opening can be completely covered by the lid.",
        "The pot's opening cannot be completely covered by the lid.",
    ],
    target_entity_order="B_A",
)
add_containment_variant(
    "F26d", "F26g",
    "Active-target baseline on F26d's exact word-bag track contexts without can/cannot wording.",
    targets=[
        "The fixed block does not stop the toy train.",
        "The fixed block stops the toy train.",
    ],
    target_template_id="action_antonym",
)
add_containment_variant(
    "F26g", "F26h",
    "Passive-target counterpart to F26g holding F26d's exact word-bag track contexts fixed.",
    targets=[
        "The toy train is not stopped by the fixed block.",
        "The toy train is stopped by the fixed block.",
    ],
    target_template_id="action_antonym",
)

# --- Matched non-can/cannot physical outcome target forms (fit_target_form) ---
add_containment_variant(
    "F01a", "F01g",
    "Physical-outcome target form matched to F01a's exact bridge/truck contexts.",
    targets=[
        "The truck clears the bridge cleanly.",
        "The truck hits the bridge.",
    ],
    target_template_id="action_antonym",
)
add_containment_variant(
    "F05a", "F05e",
    "Physical-outcome target form matched to F05a's exact word-bag stroller/posts contexts.",
    targets=[
        "The stroller rolls freely between the posts.",
        "The stroller is blocked by the posts.",
    ],
    target_template_id="action_antonym",
)
add_containment_variant(
    "F07f", "F07h",
    "Physical-outcome target form matched to F07f's exact entailed pole/doorway contexts.",
    targets=[
        "Held this way, pole A passes straight through the doorway.",
        "Held this way, pole A jams across the doorway.",
    ],
    target_template_id="action_antonym",
)
add_containment_variant(
    "F17a", "F17e",
    "Physical-outcome target form matched to F17a's exact cap/bottle contexts.",
    targets=[
        "The cap slips loosely over the bottle's neck.",
        "The cap is too tight for the bottle's neck.",
    ],
    target_template_id="action_antonym",
)


# Keep the physical assignments, targets and evidence fixed. Only the washer
# comparison needs a converse adjective to name the unsuccessful entity first.
add_containment_variant(
    "F01f", "F01h", "Reverse the truck clauses so the lower truck is mentioned second.",
    contexts=[
        "Truck B sits higher than the bridge, while truck A sits lower than the bridge.",
        "Truck A sits higher than the bridge, while truck B sits lower than the bridge.",
    ],
)
add_containment_variant(
    "F07g", "F07i", "Describe the crosswise pole before the forward-pointing pole.",
    contexts=[
        "Both wooden poles fit end-first through the doorway, not crosswise. B lies crosswise; A points forward.",
        "Both wooden poles fit end-first through the doorway, not crosswise. A lies crosswise; B points forward.",
    ],
)
add_containment_variant(
    "F11e", "F11f", "Describe the upright book before the flat book.",
    contexts=[
        "Both books fit flat on this shelf, but are too tall upright. B stands upright; A lies flat.",
        "Both books fit flat on this shelf, but are too tall upright. A stands upright; B lies flat.",
    ],
)
add_containment_variant(
    "F29d", "F29e", "Reverse the comparison using narrower so the wider hole is mentioned second.",
    contexts=[
        "Washer B has a narrower hole than washer A. Only one slips over the steel bolt.",
        "Washer A has a narrower hole than washer B. Only one slips over the steel bolt.",
    ],
)
add_containment_variant(
    "F26f", "F26i", "Describe the blocked track before the clear track.",
    contexts=[
        "On separate straight tracks, a fixed block sits on the blue train's track while the red train's track is clear.",
        "On separate straight tracks, a fixed block sits on the red train's track while the blue train's track is clear.",
    ],
)


# Exchange the opening and object measurements on the tested axis only.
# The original failing context now clears and vice versa. build() uses the
# resulting evidence to put the successful context first.
def add_opening_control(source_id, variant_id):
    source = next(c for c in CASES if c["pair_id"] == source_id)
    a, b = source["evidence"]
    axis, = [i for i in (0, 1) if a["object_cm"][i] != b["object_cm"][i]]
    dimension = ("width", "height")[axis]
    contexts, evidence = [], []
    for text, original in zip(source["contexts"], source["evidence"]):
        opening = original["opening_cm"].copy()
        obj = original["object_cm"].copy()
        opening[axis], obj[axis] = obj[axis], opening[axis]
        measurements = iter((*opening, *obj))
        contexts.append(re.sub(r"\d+(?= cm)", lambda _: str(next(measurements)), text))
        evidence.append(dict(original, opening_cm=opening, object_cm=obj))
    add_containment_variant(
        source_id, variant_id,
        f"Only opening {dimension} varies. The larger opening clears. "
        f"Matched to {source_id} with the same numerals and clearance margins.",
        contexts=contexts, evidence=evidence,
    )


for object_id, opening_id in DIMENSION_PAIRS:
    add_opening_control(object_id, opening_id)


# Diagnostic labels describe the wording of both contexts. See ANNOTATIONS.md.
# These groups never set the answer or the weight of a pair.
ANNOTATIONS = {}


def annotate(ids, reasoning, status, cue, note):
    for pid in ids.split():
        if pid in ANNOTATIONS:
            raise ValueError(f"Duplicate annotation for {pid}")
        ANNOTATIONS[pid] = dict(reasoning_type=reasoning, inference_status=status,
                                cue_design=cue, annotation_note=note)


annotate("F01a F01b F01c F01e F01f F01g F01h", "physical_relation", "plausible", "none",
         "Read bridge height as underside clearance along the truck's path.")
annotate("F01d", "relational_inference", "plausible", "none",
         "Equal height transfers the result if the route and other clearances match.")
annotate("F02a F02b F02c", "physical_relation", "plausible", "none",
         "Assume the chassis stays at the stated height as the wheels climb.")
annotate("F02d", "physical_relation", "entailed", "none",
         "Straddling keeps chassis height fixed; clearing vs. scraping separates strict clearance from no-higher contact.")
annotate("F03a F03b F03d", "physical_relation", "plausible", "none",
         "Treat the mat as incompressible and the gap as uniform throughout the swing.")
annotate("F03c", "physical_relation", "plausible", "none",
         "Treat the mat as incompressible and the gap as uniform throughout the swing; no thinner includes equality.")
annotate("F04a F04b", "physical_relation", "plausible", "none",
         "A narrow marble still needs to start over a gap to fall through.")
annotate("F04c F04d F06d", "physical_relation", "entailed", "none",
         "The stated passage or centered path distinguishes positive clearance from contact.")
annotate("F05a F05b F05c F05d F05e F06a F06b F06c", "physical_relation", "plausible", "none",
         "Assume a straight, centered approach in the stated orientation.")

annotate("F07a F07b F07e F08a F08b F10a F11a F12a F12d",
         "geometric_reasoning", "plausible", "orientation_override",
         "The original long axis would block passage. Assume the other dimensions clear after turning.")
annotate("F07d F10b F11b F12b", "geometric_reasoning", "plausible", "orientation_override",
         "Both the blocking and clearing dimensions are stated; assume straight passage in the resulting orientation and clear remaining axes.")
annotate("F10c", "geometric_reasoning", "plausible", "none",
         "Assume Sam carries the tabletop straight, either flat or on edge. Only the flat orientation is too wide.")
annotate("F07c F11c F12c", "geometric_reasoning", "plausible", "none",
         "The context restricts orientation to the two named options; assume the remaining dimensions and straight approach clear.")
annotate("F08c F09c", "geometric_reasoning", "entailed", "none",
         "Explicit dimensional bounds and the binary orientation restriction make the outcome identify the orientation.")
annotate("F07f F07g F07h F07i F11d F11e F11f", "relational_inference", "entailed", "none",
         "The context supplies the fit rule. Bind the queried objects to their current orientations.")
annotate("F08d F08e F08g F08h F10d F10e F10g F10h", "geometric_reasoning", "entailed", "one_axis_blocked",
         "Both axes clear in C1. In C2 the unchanged axis still clears but the changed axis fails.")
annotate("F08f F10f", "geometric_reasoning", "entailed", "orientation_override",
         "The side lengths stay fixed. Assign each to the correct axis before checking both clearances.")
annotate("F09a F09b", "geometric_reasoning", "entailed", "orientation_override",
         "The slot clears the diameter vertically. Only the edge-first orientation presents the thickness horizontally.")

annotate("F13a F13b F13c F13d F13e F13f", "physical_relation", "plausible", "none",
         "Treat the finger as a rigid cylinder of uniform width, including the knuckle.")
annotate("F14a F14b F14e F14f F17a F17b F17c F17d F17e F29c",
         "physical_relation", "plausible", "none",
         "Assume round, uniform sections with no flange, thread or other obstruction.")
annotate("F14c F14d F29a F29b F29d F29e", "relational_inference", "plausible", "none",
         "Transfer or eliminate a fit outcome assuming diameter alone determines passage.")
annotate("F16a F16b F16c F16e F16f F16g", "physical_relation", "plausible", "none",
         "Assume a round opening and a centered horizontal lid.")
annotate("F16d", "physical_relation", "entailed", "none",
         "Centered horizontal placement on a round pot with no-wider target settles the equality boundary.")

annotate("F21a F21d F21e F21f", "physical_relation", "plausible", "none",
         "Assume comparable marbles and enough contiguous space for another when partly filled.")
annotate("F21b F21c", "physical_relation", "plausible", "none",
         "Assume comparable marbles and enough contiguous cross-section for one more marble when space remains.")
annotate("F27a F27b F27c F27d F27e F27f F27g F27h", "physical_relation", "entailed", "none",
         "A flat lid can reach the rim if no rigid block extends above it.")
annotate("F28a F28b F28d F28e", "geometric_reasoning", "entailed", "none",
         "Compare the cube with the available space on all axes, independent of the entry path.")
annotate("F28c", "semantic_equivalence", "entailed", "none",
         "Big enough for the cube restates the requested fit judgment.")

annotate("F22a F22c F22e F22f F23c F26f F26i", "physical_relation", "entailed", "none",
         "A working door or train has an otherwise clear path and the only candidate obstruction is fixed.")
annotate("F22b", "geometric_reasoning", "entailed", "none",
         "Distance from the hinge along the door's swing line directly determines whether the door clears or hits the fixed box.")
annotate("F22d F24b F25b", "semantic_equivalence", "entailed", "none",
         "The context directly states whether the route is blocked and excludes other interference.")
annotate("F23a F23b F24a F24c F24e F24f F25a F25d F26a F26b",
         "physical_relation", "plausible", "none",
         "Assume a normal approach and that the obstacle in the way cannot be displaced or bypassed.")
annotate("F24d F25e F26d F26e F26g F26h", "relational_inference", "plausible", "none",
         "Use order or lane identity to locate the obstacle and assume the rest of the route is clear.")
annotate("F25c", "physical_relation", "plausible", "none",
         "Assume the specified log is the only obstruction; targets contrast partial opening with full-width blocking.")
annotate("F26c", "physical_relation", "plausible", "none",
         "Assume the specified block is the only possible reason for failure to pass.")


def word_count(text):
    return len(text.split())


def normalized_word_bag(text):
    tokens = [tok.strip(".,!?;:\"'").lower() for tok in text.split()]
    return Counter(tok for tok in tokens if tok)


def supports_first(rule, e):
    if rule == "rectangular_clearance":
        opening, sides = e["opening_cm"], e["object_cm"]
        assert len(opening) == len(sides) == 2
        assert all(type(v) in (int, float) and 0 < v < float("inf") for v in (*opening, *sides))
        horizontal = e["horizontal_side"]
        assert type(horizontal) is int and horizontal in (0, 1)
        # The side assigned horizontally meets opening width; the other meets height.
        # Targets require no contact, so equality does not provide clearance.
        return opening[0] > sides[horizontal] and opening[1] > sides[1 - horizontal]
    if rule == "clearance_gt":
        assert e["clearance_vs_object"] in ("greater", "less")
        return e["clearance_vs_object"] == "greater"
    if rule == "outer_gt_inner":
        assert e["outer_vs_inner"] in ("greater", "less")
        return e["outer_vs_inner"] == "greater"
    if rule == "outer_monotonic_chain":
        if e["fits_ref"] and e["target_vs_ref"] == "less":
            return True
        if (not e["fits_ref"]) and e["target_vs_ref"] == "greater":
            return False
        raise AssertionError(f"Undetermined monotonic chain: {e}")
    if rule == "contents_within_rim":
        assert e["top_vs_rim"] in ("less", "equal", "greater")
        return e["top_vs_rim"] != "greater"
    if rule == "cubic_space_fit":
        assert e["space_vs_cube"] in ("greater", "equal", "less")
        return e["space_vs_cube"] != "less"
    if rule == "assigned_orientation_aligned":
        assert set(e["orientations"]) == {"A", "B"}
        assert set(e["orientations"].values()) == {"aligned", "crossed"}
        assert e["queried_entity"] in e["orientations"]
        return e["orientations"][e["queried_entity"]] == "aligned"
    if rule == "orientation_aligned":
        assert e["orientation"] in ("aligned", "crossed")
        return e["orientation"] == "aligned"
    if rule == "rim_above_level":
        assert e["rim_vs_level"] in ("greater", "less")
        return e["rim_vs_level"] == "greater"
    if rule == "path_clear":
        assert isinstance(e["path_clear"], bool)
        return e["path_clear"]
    if rule == "jar_fill_assignment":
        assert e["half_full"] in ("red", "blue") and e["target1_jar"] in ("red", "blue")
        assert isinstance(e["seeks_space"], bool)
        return (e["target1_jar"] == e["half_full"]) == e["seeks_space"]
    if rule == "has_capacity":
        assert isinstance(e["has_capacity"], bool)
        return e["has_capacity"]
    if rule == "outcome_passes":
        assert e["outcome"] in ("passes", "blocked")
        return e["outcome"] == "passes"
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
            fields = (*MATCHED_CONTROLS, "matched_pair_ids")
            if {k: row[k] for k in fields if k in row} != containment_metadata(pid):
                raise ValueError(f"Invalid matched control for {pid}")
            if pid not in ANNOTATIONS or any(row.get(k) != v for k, v in ANNOTATIONS[pid].items()):
                raise ValueError(f"Missing or inconsistent diagnostic annotation for {pid}")
        if row["category"] != CATEGORY:
            raise ValueError(f"Unexpected category in {pid}: {row['category']}")
        if row["family"] not in VALID_FAMILIES:
            raise ValueError(f"Unknown family in {pid}: {row['family']}")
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
        if row["rule"] == "jar_fill_assignment":
            # Each target names one jar. The fill assignments swap, and the
            # answer must name the half-full jar or the full jar as requested.
            seeks_space = pid == "F21e"
            if row["TargetDiff"] != "variable swap":
                raise ValueError(f"Expected a jar color swap in {pid}")
            for i, (half, full) in enumerate((("red", "blue"), ("blue", "red")), 1):
                jar = half if seeks_space else full
                context = f"The {half} jar is half full of marbles. The {full} jar is completely full of marbles."
                target = (f"More marbles can fit inside the {jar} jar." if seeks_space
                          else f"The {jar} jar has no room for more marbles.")
                evidence = dict(half_full=half, target1_jar="red" if seeks_space else "blue", seeks_space=seeks_space)
                if (row[f"Context{i}"], row[f"Target{i}"], row[f"gold{i}"]["evidence"]) != (context, target, evidence):
                    raise ValueError(f"Jar assignment mismatch in {pid}")
        elif row["TargetDiff"] == "variable swap":
            b1 = normalized_word_bag(t1)
            b2 = normalized_word_bag(t2)
            # Allow only singular/plural copula agreement ("is" vs "are") on entity swaps.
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

    # Every scenario_group_id must belong to a single family.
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
        row = dict(
            pair_id=c["pair_id"],
            Domain=DOMAIN,
            version=VERSION,
            review_status="pending_human_review",
            category=c["category"],
            family=c["family"],
            scenario_group_id=c["scenario_group_id"],
            scene_cluster_id=c["scenario_group_id"],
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
            **containment_metadata(c["pair_id"]),
        )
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
        f"# Physical relations — fit & clearance ({len(rows)} minimal pairs)",
        "",
        "Tests whether a model tracks **rigid-body spatial constraints**—how relative size, orientation, "
        "inner/outer role, fill level, and obstacles determine whether solid objects pass, clear, enclose, "
        "or block one another—across phrasing flips, entity swaps, negation, and reverse inference.",
        "",
        f"Covers **{len(families)} principles (`family`)** and **{scenarios} scenarios (`scenario_group_id`)**, "
        f"with {min(variant_counts.values())}–{max(variant_counts.values())} wording/contrast variants per scenario.",
        f"Constraints: contexts <= {MAX_CONTEXT_WORDS} words (|C1-C2| <= {MAX_CONTEXT_WORD_DIFF}), "
        f"targets <= {MAX_TARGET_WORDS} words (|T1-T2| <= {MAX_TARGET_WORD_DIFF}), rigid/fixed-shape objects only.",
        "",
        "Context1 supports Target1; Context2 supports Target2. Human wording review is pending.",
        "See the [annotation guide](../../ANNOTATIONS.md) for the provisional reasoning, support and cue labels.",
        "",
        f"## What the {len(families)} principles test",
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
    for family, family_rows in families.items():
        fam_scenarios = sorted({r["scenario_group_id"] for r in family_rows})
        lines += [f"## Family: `{family}` ({len(fam_scenarios)} scenarios, {len(family_rows)} pairs)", ""]
        for row in family_rows:
            meta = (
                f"`{row['scenario_group_id']}` | "
                f"ContextDiff=`{row['ContextDiff']}` | "
                f"TargetDiff=`{row['TargetDiff']}` | "
                f"manip=`{row['context_manipulation']}` | "
                f"dir=`{row['inference_direction']}` | "
                f"words=C:{row['context1_words']}/{row['context2_words']}, T:{row['target1_words']}/{row['target2_words']}"
            )
            if "matched_pair_ids" in row:
                for field in MATCHED_CONTROLS:
                    if field in row:
                        meta += f" | {field}=`{row[field]}`"
                meta += " | matched=" + ", ".join(row["matched_pair_ids"])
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
        context_diffs=dict(Counter(r["ContextDiff"] for r in rows)),
        target_diffs=dict(Counter(r["TargetDiff"] for r in rows)),
        inference_directions=dict(Counter(r["inference_direction"] for r in rows)),
        diagnostic_counts={field: dict(Counter(r[field] for r in rows if field in r))
                           for field in ("reasoning_type", "inference_status", "cue_design", *MATCHED_CONTROLS)},
        distinct_context_texts=len({r[f"Context{c}"] for r in rows for c in (1, 2)}),
        max_context_words=max(max(r["context1_words"], r["context2_words"]) for r in rows),
        max_target_words=max(max(r["target1_words"], r["target2_words"]) for r in rows),
        status="structured_gold_checked_human_review_pending",
        source="New custom cases; official EWoK physical-relations items were not consulted.",
        pairs_sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(rows)} fit pairs across {manifest['scenarios']} scenarios and {len(manifest['families'])} families.")


if __name__ == "__main__":
    main()
