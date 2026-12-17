"""Archived v0.2 authored definitions; not imported by the active suite."""

CASES = []


def add_case(**case):
    CASES.append(case)


# --- F15: fitting_around / strap_bundle ---
add_case(
    pair_id="F15a",
    family="fitting_around",
    scenario_group_id="strap_bundle",
    rule="outer_gt_inner",
    contexts=[
        "The strap is longer than the distance around the bundle.",
        "The strap is shorter than the distance around the bundle.",
    ],
    targets=[
        "The strap can wrap around the bundle.",
        "The strap cannot wrap around the bundle.",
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
    review_note="Wrapping around: outer strap length must exceed bundle perimeter.",
)
add_case(
    pair_id="F15b",
    family="fitting_around",
    scenario_group_id="strap_bundle",
    rule="outer_gt_inner",
    contexts=[
        "The distance around the bundle is shorter than the strap.",
        "The distance around the bundle is longer than the strap.",
    ],
    targets=[
        "The strap can wrap around the bundle.",
        "The strap cannot wrap around the bundle.",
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
    review_note="Bundle perimeter named first, flipping longer/shorter polarity.",
)
add_case(
    pair_id="F15c",
    family="fitting_around",
    scenario_group_id="strap_bundle",
    rule="outer_gt_inner",
    contexts=[
        "The leather strap is longer than the distance around the bundle.",
        "The distance around the bundle is longer than the leather strap.",
    ],
    targets=[
        "The leather strap can wrap around the bundle.",
        "The leather strap cannot wrap around the bundle.",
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
    review_note="Same-word-bag entity swap for wrapping around.",
)
add_case(
    pair_id="F15d",
    family="fitting_around",
    scenario_group_id="strap_bundle",
    rule="outcome_passes",
    contexts=[
        "The strap wraps all the way around the bundle.",
        "The strap falls short of wrapping around the bundle.",
    ],
    targets=[
        "The strap is longer than the distance around the bundle.",
        "The distance around the bundle is longer than the strap.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="variable swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Reverse/diagnostic wrapping-around with entity variable swap in targets.",
)

# --- F18: containment_capacity / mud_boots ---
add_case(
    pair_id="F18a",
    family="containment_capacity",
    scenario_group_id="mud_boots",
    rule="rim_above_level",
    contexts=[
        "Sam steps into mud that reaches below the top of the boots.",
        "Sam steps into mud that reaches above the top of the boots.",
    ],
    targets=[
        "Mud stays outside the boots.",
        "Mud spills inside the boots.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Outside level explicitly referenced to boot rim while standing in mud.",
)
add_case(
    pair_id="F18b",
    family="containment_capacity",
    scenario_group_id="mud_boots",
    rule="rim_above_level",
    contexts=[
        "Standing in the mud, the top of the boots sits above the surface.",
        "Standing in the mud, the top of the boots sits below the surface.",
    ],
    targets=[
        "Mud stays outside the boots.",
        "Mud spills inside the boots.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Boot rim named first, flipping above/below polarity.",
)
add_case(
    pair_id="F18c",
    family="containment_capacity",
    scenario_group_id="mud_boots",
    rule="rim_above_level",
    contexts=[
        "Where Sam stands, the top of the boots is higher than the mud.",
        "Where Sam stands, the mud is higher than the top of the boots.",
    ],
    targets=[
        "Mud stays outside the boots.",
        "Mud gets inside the boots.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="action_antonym",
    review_note="Same-word-bag entity swap for rim clearance.",
)
add_case(
    pair_id="F18d",
    family="containment_capacity",
    scenario_group_id="mud_boots",
    rule="outcome_passes",
    contexts=[
        "As Sam stands on the muddy path, mud stays outside the boots.",
        "As Sam stands on the muddy path, mud pours inside the boots.",
    ],
    targets=[
        "The top of the boots is higher than the mud.",
        "The mud is higher than the top of the boots.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="variable swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Reverse/diagnostic mud-boot rim level with entity variable swap in targets.",
)

# --- F19: containment_capacity / hamper_lid ---
add_case(
    pair_id="F19a",
    family="containment_capacity",
    scenario_group_id="hamper_lid",
    rule="rim_above_level",
    contexts=[
        "The clothes sit below the rim of the hamper.",
        "The clothes rise above the rim of the hamper.",
    ],
    targets=[
        "The lid can close flat on the hamper.",
        "The lid cannot close flat on the hamper.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="can_cannot",
    review_note="Interior fill level relative to hamper rim; clothes named first.",
)
add_case(
    pair_id="F19b",
    family="containment_capacity",
    scenario_group_id="hamper_lid",
    rule="rim_above_level",
    contexts=[
        "The rim of the hamper sits above the pile of clothes.",
        "The rim of the hamper sits below the pile of clothes.",
    ],
    targets=[
        "The lid can close flat on the hamper.",
        "The lid cannot close flat on the hamper.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="can_cannot",
    review_note="Hamper rim named first, flipping above/below polarity.",
)
add_case(
    pair_id="F19c",
    family="containment_capacity",
    scenario_group_id="hamper_lid",
    rule="rim_above_level",
    contexts=[
        "The rim of the hamper is higher than the pile of clothes.",
        "The pile of clothes is higher than the rim of the hamper.",
    ],
    targets=[
        "The hamper lid closes flat.",
        "The hamper lid stays propped open.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="action_antonym",
    review_note="Same-word-bag entity swap for hamper lid closure.",
)
add_case(
    pair_id="F19d",
    family="containment_capacity",
    scenario_group_id="hamper_lid",
    rule="outcome_passes",
    contexts=[
        "Placed on the hamper, the lid closes flat.",
        "Placed on the hamper, the lid rests tilted open.",
    ],
    targets=[
        "The rim of the hamper is higher than the pile of clothes.",
        "The pile of clothes is higher than the rim of the hamper.",
    ],
    evidence=[
        dict(outcome="passes"),
        dict(outcome="blocked"),
    ],
    context_diff="antonym",
    target_diff="variable swap",
    context_manipulation="outcome_flip",
    inference_direction="reverse_diagnostic",
    context_entity_order="not_applicable",
    target_entity_order="swapped",
    target_template_id="relation_swap",
    review_note="Reverse/diagnostic hamper lid closure with entity variable swap in targets.",
)

# --- F20: containment_capacity / stream_stone ---
add_case(
    pair_id="F20a",
    family="containment_capacity",
    scenario_group_id="stream_stone",
    rule="rim_above_level",
    contexts=[
        "The stream reaches below the top of the flat stone.",
        "The stream reaches above the top of the flat stone.",
    ],
    targets=[
        "The top of the stone stays dry.",
        "The top of the stone is underwater.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="A_B",
    target_template_id="action_antonym",
    review_note="Water level relative to stepping stone top; stream named first.",
)
add_case(
    pair_id="F20b",
    family="containment_capacity",
    scenario_group_id="stream_stone",
    rule="rim_above_level",
    contexts=[
        "In the stream, the top of the stone sits above the water.",
        "In the stream, the top of the stone sits below the water.",
    ],
    targets=[
        "The top of the stone stays dry.",
        "The top of the stone is underwater.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="antonym",
    target_diff="concept swap",
    context_manipulation="polarity_flip",
    inference_direction="forward",
    context_entity_order="B_A",
    target_template_id="action_antonym",
    review_note="Stone top named first, flipping above/below polarity.",
)
add_case(
    pair_id="F20c",
    family="containment_capacity",
    scenario_group_id="stream_stone",
    rule="rim_above_level",
    contexts=[
        "In the stream, the top of the stone is higher than the water.",
        "In the stream, the water is higher than the top of the stone.",
    ],
    targets=[
        "The stone's top stays dry.",
        "The stone's top goes underwater.",
    ],
    evidence=[
        dict(rim_vs_level="greater"),
        dict(rim_vs_level="less"),
    ],
    context_diff="variable swap",
    target_diff="concept swap",
    context_manipulation="role_swap",
    inference_direction="forward",
    context_entity_order="swapped",
    target_template_id="action_antonym",
    review_note="Same-word-bag entity swap for stepping-stone water level.",
)

