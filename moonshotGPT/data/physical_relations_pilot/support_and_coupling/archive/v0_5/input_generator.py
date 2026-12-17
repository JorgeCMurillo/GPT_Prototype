#!/usr/bin/env python3
"""Generate custom physical-relations minimal pairs for support and coupling.

Four equal-weight families (`gravity_support`, `attachment_and_contact`,
`stability_and_balance`, `containment_transport`) test 1-step fundamental
physical concepts plus crossed-cue property dissociation without multi-hop
chains, digits, or ambiguous bare "loose".
"""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "support_and_coupling_v0_5"
DOMAIN = "physical-relations"
CATEGORY = "support_and_coupling"
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
MAX_CONTEXT_WORDS = 20
MAX_CONTEXT_WORD_DIFF = 2
MAX_TARGET_WORDS = 12
MAX_TARGET_WORD_DIFF = 2

VALID_FAMILIES = (
    "gravity_support",
    "attachment_and_contact",
    "stability_and_balance",
    "containment_transport",
)
VALID_CONTEXT_DIFFS = ("antonym", "variable swap", "negation", "other")
VALID_TARGET_DIFFS = ("concept swap", "variable swap")
VALID_MANIPULATIONS = (
    "role_swap",
    "state_swap",
    "action_swap",
    "outcome_swap",
    "outcome_negation",
    "contact_type_swap",
    "negation",
)
VALID_INFERENCE_DIRECTIONS = ("forward", "reverse_diagnostic")
VALID_ENTITY_ORDERS = ("A_B", "B_A", "swapped", "not_applicable")
VALID_EVIDENCE_TYPES = ("nonnumeric",)
VALID_REASONING_TYPES = (
    "semantic_equivalence",
    "relational_inference",
    "physical_relation",
    "geometric_reasoning",
    "conservation",
    "property_dissociation",
)
VALID_INFERENCE_STATUSES = ("entailed", "plausible", "underdetermined")
VALID_CUE_DESIGNS = (
    "none",
    "crossed_dimensions",
    "irrelevant_dimension",
    "query_switch",
    "orientation_override",
    "one_axis_blocked",
)
CONTROL_FIELDS = (
    "context_voice",
    "target_form",
    "synonym_predicate",
    "target_synonym",
    "target_polarity",
    "clause_order",
    "target_clause_order",
    "cue_alignment",
    "tense",
)
FAMILY_DESCRIPTIONS = {'gravity_support': 'Bottom-up unattached support, load-bearing contact geometry and props, and '
                    'support dissociated from side contact, air gaps, or distractor weight.',
 'attachment_and_contact': 'Direct mechanical fastening vs. mere touching, attachment opposing '
                           'gravity (inversion, steep tilt, underside, walls, hooks), and '
                           'fastening dissociated from contact or proximity.',
 'stability_and_balance': 'Center-of-mass overhang and plank support, seesaw/lever torque and '
                          'pedestal balance, mass-vs.-visual stability dissociations, and '
                          'comparative base-width/COM-height stability.',
 'containment_transport': 'Enclosure-mediated lifting and sliding, lid/wall/bottom retention and '
                          'release, container-vs.-content motion asymmetry, and containment '
                          'dissociated from occlusion, depth, or size.'}

SKILLS = {'bottom_up_support': ('gravity_support',
                       'Directional bottom-up lift coupling and tilt asymmetry for unattached '
                       'stacked objects.'),
 'support_geometry_and_props': ('gravity_support',
                                'Load-bearing horizontal tops, leaning props, and bridge end '
                                'supports vs. smooth sides or air gaps.'),
 'contact_vs_support_dissociation': ('gravity_support',
                                     'Distinguishing load-bearing underneath support from side '
                                     'contact, clearance gaps, or heavier distractors.'),
 'direct_attachment_vs_contact': ('attachment_and_contact',
                                  'Distinguishing glued, taped, clipped, stapled, buckled, '
                                  'rigid-bar, and tight-rope fastening from mere contact.'),
 'attachment_against_gravity': ('attachment_and_contact',
                                'Fastening holding objects on inverted, steeply tilted, underside, '
                                'vertical wall, or hooked mounts.'),
 'contact_vs_attachment_dissociation': ('attachment_and_contact',
                                        'Distinguishing mechanical links from side contact, wide '
                                        'gaps, or closer unlinked distractors.'),
 'center_of_mass_and_overhang': ('stability_and_balance',
                                 'Uniform overhang thresholds, redundant vs. necessary plank '
                                 'support, and weighted-end overhang.'),
 'balance_and_tipping_geometry': ('stability_and_balance',
                                  'Centered seesaw weight balance, lever-arm distance torque, and '
                                  'centered vs. edge pedestal loads.'),
 'stability_cue_dissociation': ('stability_and_balance',
                                'Dissociating weight from size on a seesaw, overhang from total '
                                'weight, and mass center from visual length.'),
 'comparative_stability': ('stability_and_balance',
                           'Comparing tip resistance by base width (flat vs. upright) and '
                           'center-of-gravity height.'),
 'enclosure_and_transport': ('containment_transport',
                             'Inside-vs.-outside carrying, solid bottoms vs. open tubes, and '
                             'inverted-enclosure sliding vs. lifting.'),
 'retention_and_release': ('containment_transport',
                           'Lidded vs. open inversion, intact vs. open bottoms/doors, and '
                           'container-vs.-content lifting asymmetry.'),
 'containment_cue_dissociation': ('containment_transport',
                                  'Dissociating true enclosure from occlusion/side contact, lid '
                                  'closure from depth, and solid bottoms from size.')}

SCENES = {'books_lift_role_swap': ('bottom_up_support', ('G01a', 'G01d')),
 'mug_tray_action_swap': ('bottom_up_support', ('G01b', 'G01g')),
 'books_lift_reverse': ('bottom_up_support', ('G01c', 'G01e', 'G01h')),
 'toolbox_crate_carry_swap': ('bottom_up_support', ('G01f', 'G01i')),
 'trays_tilt_role_swap': ('bottom_up_support', ('G02a', 'G02d')),
 'trays_tilt_reverse': ('bottom_up_support', ('G02b', 'G02c', 'G02e')),
 'post_top_vs_smooth_side': ('support_geometry_and_props', ('G03a', 'G03c', 'G03g')),
 'stool_contact_vs_air_gap': ('support_geometry_and_props', ('G03b', 'G03d', 'G03e')),
 'shelf_wall_mug_jar_swap': ('support_geometry_and_props', ('G03f',)),
 'leaning_broomstick_swap': ('support_geometry_and_props', ('G04a', 'G04e', 'G04h')),
 'leaning_ladder_reverse': ('support_geometry_and_props', ('G04b',)),
 'trunk_lid_prop_stick': ('support_geometry_and_props', ('G04c', 'G04d', 'G04g')),
 'hatch_brace_slide_swap': ('support_geometry_and_props', ('G04f', 'G04i')),
 'plank_bridge_end_swap': ('support_geometry_and_props', ('G05a', 'G05c', 'G05d', 'G05e')),
 'plank_bridge_reverse': ('support_geometry_and_props', ('G05b',)),
 'brick_support_vs_side_touch': ('contact_vs_support_dissociation', ('G06a', 'G06d', 'G06f')),
 'kettle_support_vs_side_touch_reverse': ('contact_vs_support_dissociation',
                                          ('G06b', 'G06c', 'G06e', 'G06h')),
 'pot_stool_crate_negation': ('contact_vs_support_dissociation', ('G06g',)),
 'board_clearing_short_box': ('contact_vs_support_dissociation', ('G07a', 'G07c', 'G07d')),
 'shelf_clearing_crate_swap': ('contact_vs_support_dissociation', ('G07b', 'G07e')),
 'vase_heavy_light_support': ('contact_vs_support_dissociation',
                              ('G08a', 'G08b', 'G08c', 'G08d', 'G08e')),
 'tiles_glued_vs_touching': ('direct_attachment_vs_contact', ('A01a', 'A01d', 'A01h')),
 'poster_chart_taped_vs_touching': ('direct_attachment_vs_contact', ('A01b', 'A01g')),
 'adjacent_boxes_reverse': ('direct_attachment_vs_contact', ('A01c', 'A01e')),
 'mat_cards_taped_swap': ('direct_attachment_vs_contact', ('A01f',)),
 'note_clipped_vs_unclipped': ('direct_attachment_vs_contact', ('A02a', 'A02c')),
 'receipt_stapled_vs_separate': ('direct_attachment_vs_contact', ('A02b', 'A02d')),
 'binder_tickets_clipped_swap': ('direct_attachment_vs_contact', ('A02e',)),
 'suitcase_tag_buckled_swap': ('direct_attachment_vs_contact', ('A02f', 'A02g')),
 'bike_trailer_tow_bar': ('direct_attachment_vs_contact', ('A03a', 'A03d')),
 'train_coupler_swap': ('direct_attachment_vs_contact', ('A03b', 'A03c', 'A03f')),
 'wagon_hitch_negation': ('direct_attachment_vs_contact', ('A03e',)),
 'boats_tight_rope': ('direct_attachment_vs_contact', ('A04a', 'A04b', 'A04e')),
 'skier_strap_sled_swap': ('direct_attachment_vs_contact', ('A04c', 'A04d')),
 'craft_board_glued_swap': ('attachment_against_gravity', ('A05a', 'A05f', 'A05g')),
 'cutting_board_taped': ('attachment_against_gravity', ('A05b', 'A05d', 'A05e')),
 'craft_board_reverse': ('attachment_against_gravity', ('A05c',)),
 'tray_clamped_swap': ('attachment_against_gravity', ('A06a', 'A06e')),
 'sled_strapped_upright': ('attachment_against_gravity', ('A06b', 'A06c')),
 'bowl_tray_clamp_negation': ('attachment_against_gravity', ('A06d',)),
 'cabinet_lamp_bolted': ('attachment_against_gravity', ('A07a', 'A07c')),
 'rack_tins_underside_reverse': ('attachment_against_gravity', ('A07b',)),
 'bathroom_mirror_screwed': ('attachment_against_gravity', ('A08a', 'A08f')),
 'wall_poster_map_swap': ('attachment_against_gravity', ('A08b', 'A08c')),
 'corkboard_flyer_pinned': ('attachment_against_gravity', ('A08d', 'A08e')),
 'wall_hook_coat_bag_swap': ('attachment_against_gravity', ('A09a', 'A09c')),
 'high_peg_lantern': ('attachment_against_gravity', ('A09b', 'A09d')),
 'bar_fasten_vs_side_touch_swap': ('contact_vs_attachment_dissociation',
                                   ('A10a', 'A10c', 'A10d', 'A10e', 'A10f')),
 'toolbox_badges_touch_reverse': ('contact_vs_attachment_dissociation', ('A10b',)),
 'kayak_rope_vs_side_touch_swap': ('contact_vs_attachment_dissociation', ('A11a', 'A11c')),
 'sled_gap_cord_vs_touch': ('contact_vs_attachment_dissociation', ('A11b', 'A11d')),
 'scooter_wagon_near_far_link': ('contact_vs_attachment_dissociation',
                                 ('A12a', 'A12b', 'A12c', 'A12d', 'A12e')),
 'shelf_brick_overhang': ('center_of_mass_and_overhang', ('B01a', 'B01c', 'B01e', 'B01f')),
 'counter_tray_overhang_reverse': ('center_of_mass_and_overhang', ('B01b', 'B01d')),
 'plank_redundant_middle_block': ('center_of_mass_and_overhang', ('B02a', 'B02c', 'B02e', 'B02f')),
 'wide_block_tray_center_vs_end': ('center_of_mass_and_overhang', ('B02b', 'B02d')),
 'plank_oak_pine_support_swap': ('center_of_mass_and_overhang', ('B02g',)),
 'counter_board_kettle_end': ('center_of_mass_and_overhang', ('B03a', 'B03d', 'B03e')),
 'bench_plank_brick_reverse': ('center_of_mass_and_overhang', ('B03b', 'B03c')),
 'table_board_sponge_brick_swap': ('center_of_mass_and_overhang', ('B03f',)),
 'seesaw_owner_crates_swap': ('balance_and_tipping_geometry', ('B04a', 'B04d', 'B04e')),
 'beam_buckets_weight_reverse': ('balance_and_tipping_geometry', ('B04b', 'B04c')),
 'seesaw_bricks_slide_swap': ('balance_and_tipping_geometry', ('B05a', 'B05c', 'B05d', 'B05e')),
 'beam_pots_distance_reverse': ('balance_and_tipping_geometry', ('B05b', 'B05f')),
 'cafe_table_toolbox_load': ('balance_and_tipping_geometry', ('B06a', 'B06c', 'B06e', 'B06f')),
 'pedestal_tray_pitcher_reverse': ('balance_and_tipping_geometry', ('B06b', 'B06d')),
 'seesaw_size_weight_cubes': ('stability_cue_dissociation',
                              ('B07a', 'B07b', 'B07e', 'B07f', 'B07g')),
 'beam_small_big_box_reverse': ('stability_cue_dissociation', ('B07c', 'B07d')),
 'shelf_heavy_light_bar': ('stability_cue_dissociation', ('B08a', 'B08b', 'B08d', 'B08e')),
 'counter_foam_iron_brick': ('stability_cue_dissociation', ('B08c',)),
 'mallet_heavy_head_shelf': ('stability_cue_dissociation', ('B09a', 'B09d')),
 'weighted_pole_ledge_reverse': ('stability_cue_dissociation', ('B09b', 'B09c')),
 'table_bricks_flat_vs_upright': ('comparative_stability', ('B10a', 'B10c')),
 'grippy_tray_boxes_tilt': ('comparative_stability', ('B10b', 'B10d')),
 'bookcases_bottom_vs_top_shelf': ('comparative_stability', ('B11a', 'B11c')),
 'grippy_board_cans_tilt': ('comparative_stability', ('B11b', 'B11d')),
 'basket_apple_inside_vs_beside': ('enclosure_and_transport',
                                   ('C01a', 'C01c', 'C01e', 'C01f', 'C01j')),
 'tote_key_lift_reverse': ('enclosure_and_transport', ('C01b', 'C01d')),
 'lunchbox_pear_plum_swap': ('enclosure_and_transport', ('C01g', 'C01h', 'C01i')),
 'cup_vs_tube_marble_lift': ('enclosure_and_transport', ('C02a', 'C02c', 'C02e')),
 'table_tin_bottom_reverse': ('enclosure_and_transport', ('C02b', 'C02d')),
 'desk_sleeve_mug_button_bead_swap': ('enclosure_and_transport', ('C02f',)),
 'upside_down_mug_coin_motion': ('enclosure_and_transport', ('C03a', 'C03c', 'C03d')),
 'inverted_bowl_marble_reverse': ('enclosure_and_transport', ('C03b',)),
 'jar_beads_lid_inversion': ('retention_and_release', ('C04a', 'C04c', 'C04e')),
 'pouch_coins_zip_reverse': ('retention_and_release', ('C04b', 'C04d')),
 'jars_soup_tea_inversion_swap': ('retention_and_release', ('C04f', 'C04g', 'C04h', 'C04i')),
 'midair_cup_vs_pipe_pebble': ('retention_and_release', ('C05a', 'C05d', 'C05e')),
 'crate_side_door_cans': ('retention_and_release', ('C05b', 'C05c', 'C05f')),
 'bucket_stone_action_swap': ('retention_and_release', ('C06a', 'C06d')),
 'pot_mug_lift_reverse': ('retention_and_release', ('C06b', 'C06c')),
 'box_inside_vs_behind_coins': ('containment_cue_dissociation', ('C07a', 'C07d')),
 'bag_inside_vs_side_touch': ('containment_cue_dissociation', ('C07b', 'C07c', 'C07e')),
 'jar_depth_vs_lid_invert': ('containment_cue_dissociation', ('C08a', 'C08b', 'C08d', 'C08e')),
 'tins_depth_lid_swap': ('containment_cue_dissociation', ('C08c', 'C08f', 'C08g')),
 'bin_size_vs_bottom_lift': ('containment_cue_dissociation', ('C09a', 'C09b', 'C09d')),
 'desk_box_vs_bowl_apple': ('containment_cue_dissociation', ('C09c',))}

SCENE_SUBSCENARIOS = {'books_lift_role_swap': 'level_lift_coupling',
 'mug_tray_action_swap': 'level_lift_coupling',
 'books_lift_reverse': 'level_lift_coupling',
 'toolbox_crate_carry_swap': 'level_lift_coupling',
 'trays_tilt_role_swap': 'tilt_asymmetry',
 'trays_tilt_reverse': 'tilt_asymmetry',
 'post_top_vs_smooth_side': 'top_vs_non_supporting_contact',
 'stool_contact_vs_air_gap': 'top_vs_non_supporting_contact',
 'shelf_wall_mug_jar_swap': 'top_vs_non_supporting_contact',
 'leaning_broomstick_swap': 'leaning_and_propped_support',
 'leaning_ladder_reverse': 'leaning_and_propped_support',
 'trunk_lid_prop_stick': 'leaning_and_propped_support',
 'hatch_brace_slide_swap': 'leaning_and_propped_support',
 'plank_bridge_end_swap': 'bridge_end_support',
 'plank_bridge_reverse': 'bridge_end_support',
 'brick_support_vs_side_touch': 'under_support_vs_side_touch',
 'kettle_support_vs_side_touch_reverse': 'under_support_vs_side_touch',
 'pot_stool_crate_negation': 'under_support_vs_side_touch',
 'board_clearing_short_box': 'underneath_gap_vs_support',
 'shelf_clearing_crate_swap': 'underneath_gap_vs_support',
 'vase_heavy_light_support': 'support_vs_weight_alignment',
 'tiles_glued_vs_touching': 'surface_bond_vs_touch',
 'poster_chart_taped_vs_touching': 'surface_bond_vs_touch',
 'adjacent_boxes_reverse': 'surface_bond_vs_touch',
 'mat_cards_taped_swap': 'surface_bond_vs_touch',
 'note_clipped_vs_unclipped': 'clip_staple_vs_separate',
 'receipt_stapled_vs_separate': 'clip_staple_vs_separate',
 'binder_tickets_clipped_swap': 'clip_staple_vs_separate',
 'suitcase_tag_buckled_swap': 'clip_staple_vs_separate',
 'bike_trailer_tow_bar': 'rigid_connector_vs_separate',
 'train_coupler_swap': 'rigid_connector_vs_separate',
 'wagon_hitch_negation': 'rigid_connector_vs_separate',
 'boats_tight_rope': 'flexible_link_vs_untied',
 'skier_strap_sled_swap': 'flexible_link_vs_untied',
 'craft_board_glued_swap': 'inverted_surface',
 'cutting_board_taped': 'inverted_surface',
 'craft_board_reverse': 'inverted_surface',
 'tray_clamped_swap': 'steeply_tilted_surface',
 'sled_strapped_upright': 'steeply_tilted_surface',
 'bowl_tray_clamp_negation': 'steeply_tilted_surface',
 'cabinet_lamp_bolted': 'underside_mount',
 'rack_tins_underside_reverse': 'underside_mount',
 'bathroom_mirror_screwed': 'vertical_wall_mount',
 'wall_poster_map_swap': 'vertical_wall_mount',
 'corkboard_flyer_pinned': 'vertical_wall_mount',
 'wall_hook_coat_bag_swap': 'hanging_suspension',
 'high_peg_lantern': 'hanging_suspension',
 'bar_fasten_vs_side_touch_swap': 'side_touch_vs_fastener',
 'toolbox_badges_touch_reverse': 'side_touch_vs_fastener',
 'kayak_rope_vs_side_touch_swap': 'side_touch_vs_flexible_link',
 'sled_gap_cord_vs_touch': 'side_touch_vs_flexible_link',
 'scooter_wagon_near_far_link': 'proximity_vs_link_alignment',
 'shelf_brick_overhang': 'uniform_overhang',
 'counter_tray_overhang_reverse': 'uniform_overhang',
 'plank_redundant_middle_block': 'centered_vs_redundant_support',
 'wide_block_tray_center_vs_end': 'centered_vs_redundant_support',
 'plank_oak_pine_support_swap': 'centered_vs_redundant_support',
 'counter_board_kettle_end': 'weighted_end_overhang',
 'bench_plank_brick_reverse': 'weighted_end_overhang',
 'table_board_sponge_brick_swap': 'weighted_end_overhang',
 'seesaw_owner_crates_swap': 'seesaw_weight_balance',
 'beam_buckets_weight_reverse': 'seesaw_weight_balance',
 'seesaw_bricks_slide_swap': 'lever_distance_torque',
 'beam_pots_distance_reverse': 'lever_distance_torque',
 'cafe_table_toolbox_load': 'off_center_pedestal_load',
 'pedestal_tray_pitcher_reverse': 'off_center_pedestal_load',
 'seesaw_size_weight_cubes': 'size_vs_weight_seesaw_alignment',
 'beam_small_big_box_reverse': 'size_vs_weight_seesaw_alignment',
 'shelf_heavy_light_bar': 'weight_vs_overhang_alignment',
 'counter_foam_iron_brick': 'weight_vs_overhang_alignment',
 'mallet_heavy_head_shelf': 'mass_distribution_vs_visual_length',
 'weighted_pole_ledge_reverse': 'mass_distribution_vs_visual_length',
 'table_bricks_flat_vs_upright': 'base_width_stability',
 'grippy_tray_boxes_tilt': 'base_width_stability',
 'bookcases_bottom_vs_top_shelf': 'center_of_gravity_height',
 'grippy_board_cans_tilt': 'center_of_gravity_height',
 'basket_apple_inside_vs_beside': 'inside_vs_outside_transport',
 'tote_key_lift_reverse': 'inside_vs_outside_transport',
 'lunchbox_pear_plum_swap': 'inside_vs_outside_transport',
 'cup_vs_tube_marble_lift': 'solid_bottom_vs_open_tube',
 'table_tin_bottom_reverse': 'solid_bottom_vs_open_tube',
 'desk_sleeve_mug_button_bead_swap': 'solid_bottom_vs_open_tube',
 'upside_down_mug_coin_motion': 'inverted_enclosure_slide_vs_lift',
 'inverted_bowl_marble_reverse': 'inverted_enclosure_slide_vs_lift',
 'jar_beads_lid_inversion': 'lidded_vs_open_inversion',
 'pouch_coins_zip_reverse': 'lidded_vs_open_inversion',
 'jars_soup_tea_inversion_swap': 'lidded_vs_open_inversion',
 'midair_cup_vs_pipe_pebble': 'intact_vs_open_bottom_or_wall',
 'crate_side_door_cans': 'intact_vs_open_bottom_or_wall',
 'bucket_stone_action_swap': 'container_vs_content_motion',
 'pot_mug_lift_reverse': 'container_vs_content_motion',
 'box_inside_vs_behind_coins': 'enclosure_vs_occlusion_proximity',
 'bag_inside_vs_side_touch': 'enclosure_vs_occlusion_proximity',
 'jar_depth_vs_lid_invert': 'depth_vs_lid_alignment',
 'tins_depth_lid_swap': 'depth_vs_lid_alignment',
 'bin_size_vs_bottom_lift': 'size_vs_bottom_alignment',
 'desk_box_vs_bowl_apple': 'size_vs_bottom_alignment'}

ACTION_ORDER = {'A08b': 'attached_first', 'A08c': 'unattached_first'}

CONTROLS = {'G01a': {'context_voice': 'active', 'matched_pair_id': 'G01d'},
 'G01d': {'context_voice': 'passive', 'matched_pair_id': 'G01a'},
 'G01b': {'context_voice': 'active', 'matched_pair_id': 'G01g'},
 'G01g': {'context_voice': 'passive', 'matched_pair_id': 'G01b'},
 'G05a': {'context_voice': 'active',
          'target_polarity': 'primary',
          'matched_pair_ids': ['G05d', 'G05e']},
 'G05d': {'context_voice': 'passive', 'matched_pair_id': 'G05a'},
 'G07a': {'context_voice': 'active',
          'synonym_predicate': 'base',
          'matched_pair_ids': ['G07c', 'G07d']},
 'G07c': {'context_voice': 'passive', 'matched_pair_id': 'G07a'},
 'A01b': {'context_voice': 'active', 'matched_pair_id': 'A01g'},
 'A01g': {'context_voice': 'passive', 'matched_pair_id': 'A01b'},
 'A02a': {'context_voice': 'active', 'matched_pair_id': 'A02c'},
 'A02c': {'context_voice': 'passive', 'matched_pair_id': 'A02a'},
 'A07a': {'context_voice': 'active', 'matched_pair_id': 'A07c'},
 'A07c': {'context_voice': 'passive', 'matched_pair_id': 'A07a'},
 'A08d': {'context_voice': 'active', 'matched_pair_id': 'A08e'},
 'A08e': {'context_voice': 'passive', 'matched_pair_id': 'A08d'},
 'B01a': {'context_voice': 'active',
          'target_form': 'affirmative',
          'tense': 'present',
          'matched_pair_ids': ['B01c', 'B01e', 'B01f']},
 'B01c': {'context_voice': 'passive', 'matched_pair_id': 'B01a'},
 'B02a': {'context_voice': 'active',
          'synonym_predicate': 'base',
          'target_synonym': 'base',
          'matched_pair_ids': ['B02c', 'B02e', 'B02f']},
 'B02c': {'context_voice': 'passive', 'matched_pair_id': 'B02a'},
 'B05a': {'context_voice': 'active',
          'synonym_predicate': 'base',
          'target_polarity': 'primary',
          'matched_pair_ids': ['B05c', 'B05d', 'B05e']},
 'B05c': {'context_voice': 'passive', 'matched_pair_id': 'B05a'},
 'B06a': {'context_voice': 'active',
          'target_form': 'affirmative',
          'target_synonym': 'base',
          'matched_pair_ids': ['B06c', 'B06e', 'B06f']},
 'B06c': {'context_voice': 'passive', 'matched_pair_id': 'B06a'},
 'C01a': {'context_voice': 'active',
          'target_form': 'affirmative',
          'synonym_predicate': 'base',
          'tense': 'present',
          'matched_pair_ids': ['C01c', 'C01e', 'C01f', 'C01j']},
 'C01c': {'context_voice': 'passive', 'matched_pair_id': 'C01a'},
 'C02a': {'context_voice': 'active',
          'target_synonym': 'base',
          'matched_pair_ids': ['C02c', 'C02e']},
 'C02c': {'context_voice': 'passive', 'matched_pair_id': 'C02a'},
 'C04a': {'context_voice': 'active',
          'target_form': 'affirmative',
          'matched_pair_ids': ['C04c', 'C04e']},
 'C04c': {'context_voice': 'passive', 'matched_pair_id': 'C04a'},
 'C05b': {'context_voice': 'active', 'tense': 'present', 'matched_pair_ids': ['C05c', 'C05f']},
 'C05c': {'context_voice': 'passive', 'matched_pair_id': 'C05b'},
 'G02a': {'target_form': 'affirmative', 'matched_pair_id': 'G02d'},
 'G02d': {'target_form': 'negated', 'matched_pair_id': 'G02a'},
 'G03b': {'target_form': 'affirmative', 'matched_pair_id': 'G03e'},
 'G03e': {'target_form': 'negated', 'matched_pair_id': 'G03b'},
 'G04c': {'target_form': 'affirmative',
          'synonym_predicate': 'base',
          'matched_pair_ids': ['G04g', 'G04d']},
 'G04g': {'target_form': 'negated', 'matched_pair_id': 'G04c'},
 'G06a': {'target_form': 'affirmative',
          'synonym_predicate': 'base',
          'matched_pair_ids': ['G06d', 'G06f']},
 'G06d': {'target_form': 'negated', 'matched_pair_id': 'G06a'},
 'A02b': {'target_form': 'affirmative', 'matched_pair_id': 'A02d'},
 'A02d': {'target_form': 'negated', 'matched_pair_id': 'A02b'},
 'A04a': {'target_form': 'affirmative',
          'synonym_predicate': 'base',
          'matched_pair_ids': ['A04e', 'A04b']},
 'A04e': {'target_form': 'negated', 'matched_pair_id': 'A04a'},
 'A05b': {'target_form': 'affirmative', 'matched_pair_id': 'A05e'},
 'A05e': {'target_form': 'negated', 'matched_pair_id': 'A05b'},
 'A11b': {'target_form': 'affirmative', 'matched_pair_id': 'A11d'},
 'A11d': {'target_form': 'negated', 'matched_pair_id': 'A11b'},
 'B01e': {'target_form': 'negated', 'matched_pair_id': 'B01a'},
 'B02b': {'target_form': 'affirmative', 'matched_pair_id': 'B02d'},
 'B02d': {'target_form': 'negated', 'matched_pair_id': 'B02b'},
 'B06e': {'target_form': 'negated', 'matched_pair_id': 'B06a'},
 'B08b': {'target_form': 'affirmative',
          'target_synonym': 'base',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['B08d', 'B08e', 'B08a']},
 'B08d': {'target_form': 'negated', 'matched_pair_id': 'B08b'},
 'C01e': {'target_form': 'negated', 'matched_pair_id': 'C01a'},
 'C03a': {'target_form': 'affirmative',
          'synonym_predicate': 'base',
          'matched_pair_ids': ['C03c', 'C03d']},
 'C03c': {'target_form': 'negated', 'matched_pair_id': 'C03a'},
 'C04e': {'target_form': 'negated', 'matched_pair_id': 'C04a'},
 'C08b': {'target_form': 'affirmative',
          'target_synonym': 'base',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['C08d', 'C08e', 'C08a']},
 'C08d': {'target_form': 'negated', 'matched_pair_id': 'C08b'},
 'G03a': {'synonym_predicate': 'base',
          'target_synonym': 'base',
          'matched_pair_ids': ['G03c', 'G03g']},
 'G03c': {'synonym_predicate': 'synonym', 'matched_pair_id': 'G03a'},
 'G04d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'G04c'},
 'G06f': {'synonym_predicate': 'synonym', 'matched_pair_id': 'G06a'},
 'G07d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'G07a'},
 'A01a': {'synonym_predicate': 'base',
          'target_synonym': 'base',
          'matched_pair_ids': ['A01d', 'A01h']},
 'A01d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'A01a'},
 'A04b': {'synonym_predicate': 'synonym', 'matched_pair_id': 'A04a'},
 'A04c': {'synonym_predicate': 'base', 'matched_pair_id': 'A04d'},
 'A04d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'A04c'},
 'A10a': {'synonym_predicate': 'base',
          'target_polarity': 'primary',
          'clause_order': 'primary_first',
          'matched_pair_ids': ['A10d', 'A10f', 'A10c']},
 'A10d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'A10a'},
 'B02e': {'synonym_predicate': 'synonym', 'matched_pair_id': 'B02a'},
 'B03a': {'synonym_predicate': 'base',
          'target_synonym': 'base',
          'matched_pair_ids': ['B03d', 'B03e']},
 'B03d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'B03a'},
 'B05d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'B05a'},
 'B09a': {'synonym_predicate': 'base', 'matched_pair_id': 'B09d'},
 'B09d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'B09a'},
 'C01f': {'synonym_predicate': 'synonym', 'matched_pair_id': 'C01a'},
 'C03d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'C03a'},
 'C05a': {'synonym_predicate': 'base',
          'target_synonym': 'base',
          'matched_pair_ids': ['C05d', 'C05e']},
 'C05d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'C05a'},
 'C09b': {'synonym_predicate': 'base',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['C09d', 'C09a']},
 'C09d': {'synonym_predicate': 'synonym', 'matched_pair_id': 'C09b'},
 'G03g': {'target_synonym': 'synonym', 'matched_pair_id': 'G03a'},
 'G04a': {'target_synonym': 'base',
          'clause_order': 'primary_first',
          'matched_pair_ids': ['G04h', 'G04e']},
 'G04h': {'target_synonym': 'synonym', 'matched_pair_id': 'G04a'},
 'G07b': {'target_synonym': 'base', 'matched_pair_id': 'G07e'},
 'G07e': {'target_synonym': 'synonym', 'matched_pair_id': 'G07b'},
 'G08a': {'target_synonym': 'base',
          'clause_order': 'primary_first',
          'cue_alignment': 'aligned',
          'matched_pair_ids': ['G08c', 'G08d', 'G08b']},
 'G08c': {'target_synonym': 'synonym', 'matched_pair_id': 'G08a'},
 'A01h': {'target_synonym': 'synonym', 'matched_pair_id': 'A01a'},
 'A03a': {'target_synonym': 'base', 'matched_pair_id': 'A03d'},
 'A03d': {'target_synonym': 'synonym', 'matched_pair_id': 'A03a'},
 'A06b': {'target_synonym': 'base', 'matched_pair_id': 'A06c'},
 'A06c': {'target_synonym': 'synonym', 'matched_pair_id': 'A06b'},
 'A09b': {'target_synonym': 'base', 'matched_pair_id': 'A09d'},
 'A09d': {'target_synonym': 'synonym', 'matched_pair_id': 'A09b'},
 'B02f': {'target_synonym': 'synonym', 'matched_pair_id': 'B02a'},
 'B03e': {'target_synonym': 'synonym', 'matched_pair_id': 'B03a'},
 'B06f': {'target_synonym': 'synonym', 'matched_pair_id': 'B06a'},
 'B08e': {'target_synonym': 'synonym', 'matched_pair_id': 'B08b'},
 'B11b': {'target_synonym': 'base', 'matched_pair_id': 'B11d'},
 'B11d': {'target_synonym': 'synonym', 'matched_pair_id': 'B11b'},
 'C02e': {'target_synonym': 'synonym', 'matched_pair_id': 'C02a'},
 'C05e': {'target_synonym': 'synonym', 'matched_pair_id': 'C05a'},
 'C06a': {'target_synonym': 'base', 'matched_pair_id': 'C06d'},
 'C06d': {'target_synonym': 'synonym', 'matched_pair_id': 'C06a'},
 'C08e': {'target_synonym': 'synonym', 'matched_pair_id': 'C08b'},
 'G01c': {'target_polarity': 'primary', 'matched_pair_id': 'G01h'},
 'G01h': {'target_polarity': 'converse', 'matched_pair_id': 'G01c'},
 'G02b': {'target_polarity': 'primary', 'matched_pair_id': 'G02e'},
 'G02e': {'target_polarity': 'converse', 'matched_pair_id': 'G02b'},
 'G05e': {'target_polarity': 'converse', 'matched_pair_id': 'G05a'},
 'G06b': {'target_polarity': 'primary',
          'clause_order': 'primary_first',
          'matched_pair_ids': ['G06h', 'G06c']},
 'G06h': {'target_polarity': 'converse', 'matched_pair_id': 'G06b'},
 'A03b': {'target_polarity': 'primary', 'matched_pair_id': 'A03f'},
 'A03f': {'target_polarity': 'converse', 'matched_pair_id': 'A03b'},
 'A06a': {'target_polarity': 'primary', 'matched_pair_id': 'A06e'},
 'A06e': {'target_polarity': 'converse', 'matched_pair_id': 'A06a'},
 'A09a': {'target_polarity': 'primary', 'matched_pair_id': 'A09c'},
 'A09c': {'target_polarity': 'converse', 'matched_pair_id': 'A09a'},
 'A10f': {'target_polarity': 'converse', 'matched_pair_id': 'A10a'},
 'B04b': {'target_polarity': 'primary', 'matched_pair_id': 'B04c'},
 'B04c': {'target_polarity': 'converse', 'matched_pair_id': 'B04b'},
 'B05e': {'target_polarity': 'converse', 'matched_pair_id': 'B05a'},
 'B05b': {'target_polarity': 'primary', 'matched_pair_id': 'B05f'},
 'B05f': {'target_polarity': 'converse', 'matched_pair_id': 'B05b'},
 'B07c': {'target_polarity': 'primary', 'matched_pair_id': 'B07d'},
 'B07d': {'target_polarity': 'converse', 'matched_pair_id': 'B07c'},
 'B10a': {'target_polarity': 'primary', 'matched_pair_id': 'B10c'},
 'B10c': {'target_polarity': 'converse', 'matched_pair_id': 'B10a'},
 'B11a': {'target_polarity': 'primary', 'matched_pair_id': 'B11c'},
 'B11c': {'target_polarity': 'converse', 'matched_pair_id': 'B11a'},
 'C01g': {'target_polarity': 'primary', 'matched_pair_id': 'C01h'},
 'C01h': {'target_polarity': 'converse', 'matched_pair_id': 'C01g'},
 'C04f': {'target_polarity': 'primary', 'matched_pair_id': 'C04g'},
 'C04g': {'target_polarity': 'converse', 'matched_pair_id': 'C04f'},
 'C07b': {'target_polarity': 'primary', 'matched_pair_id': 'C07c'},
 'C07c': {'target_polarity': 'converse', 'matched_pair_id': 'C07b'},
 'C08c': {'target_polarity': 'primary', 'matched_pair_id': 'C08f'},
 'C08f': {'target_polarity': 'converse', 'matched_pair_id': 'C08c'},
 'G04e': {'clause_order': 'distractor_first', 'matched_pair_id': 'G04a'},
 'G06c': {'clause_order': 'distractor_first', 'matched_pair_id': 'G06b'},
 'G08d': {'clause_order': 'distractor_first',
          'cue_alignment': 'aligned',
          'matched_pair_ids': ['G08a', 'G08e']},
 'G08b': {'clause_order': 'primary_first',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['G08e', 'G08a']},
 'G08e': {'clause_order': 'distractor_first',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['G08b', 'G08d']},
 'A10c': {'clause_order': 'distractor_first', 'matched_pair_id': 'A10a'},
 'A12a': {'clause_order': 'primary_first',
          'cue_alignment': 'aligned',
          'matched_pair_ids': ['A12d', 'A12b']},
 'A12d': {'clause_order': 'distractor_first',
          'cue_alignment': 'aligned',
          'matched_pair_ids': ['A12a', 'A12e']},
 'A12b': {'clause_order': 'primary_first',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['A12e', 'A12a']},
 'A12e': {'clause_order': 'distractor_first',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['A12b', 'A12d']},
 'B07a': {'clause_order': 'primary_first',
          'cue_alignment': 'aligned',
          'matched_pair_ids': ['B07g', 'B07b']},
 'B07g': {'clause_order': 'distractor_first',
          'cue_alignment': 'aligned',
          'matched_pair_ids': ['B07a', 'B07e']},
 'B07b': {'clause_order': 'primary_first',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['B07e', 'B07a']},
 'B07e': {'clause_order': 'distractor_first',
          'cue_alignment': 'conflicting',
          'matched_pair_ids': ['B07b', 'B07g']},
 'B10b': {'clause_order': 'primary_first', 'matched_pair_id': 'B10d'},
 'B10d': {'clause_order': 'distractor_first', 'matched_pair_id': 'B10b'},
 'C07d': {'clause_order': 'primary_first', 'matched_pair_id': 'C07a'},
 'C07a': {'clause_order': 'distractor_first', 'matched_pair_id': 'C07d'},
 'B08a': {'cue_alignment': 'aligned', 'matched_pair_id': 'B08b'},
 'C08a': {'cue_alignment': 'aligned', 'matched_pair_id': 'C08b'},
 'C09a': {'cue_alignment': 'aligned', 'matched_pair_id': 'C09b'},
 'G01f': {'tense': 'present', 'matched_pair_id': 'G01i'},
 'G01i': {'tense': 'past', 'matched_pair_id': 'G01f'},
 'G04f': {'tense': 'present', 'matched_pair_id': 'G04i'},
 'G04i': {'tense': 'past', 'matched_pair_id': 'G04f'},
 'A02f': {'tense': 'present', 'matched_pair_id': 'A02g'},
 'A02g': {'tense': 'past', 'matched_pair_id': 'A02f'},
 'A08a': {'tense': 'present', 'matched_pair_id': 'A08f'},
 'A08f': {'tense': 'past', 'matched_pair_id': 'A08a'},
 'B01f': {'tense': 'past', 'matched_pair_id': 'B01a'},
 'B04a': {'tense': 'present', 'matched_pair_id': 'B04e'},
 'B04e': {'tense': 'past', 'matched_pair_id': 'B04a'},
 'C01j': {'tense': 'past', 'matched_pair_id': 'C01a'},
 'C05f': {'tense': 'past', 'matched_pair_id': 'C05b'},
 'A08b': {'matched_pair_id': 'A08c'},
 'A08c': {'matched_pair_id': 'A08b'}}

ANNOTATIONS = {'G01a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Lifting the bottom unattached book level carries the top book; '
                             'lifting the top book leaves the bottom book down.'},
 'G01b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Raising the supporting tray carries both objects; raising only the '
                             'unattached mug leaves the tray on the counter.'},
 'G01c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When lifting one unattached stacked book level leaves the other '
                             'down, the lifted book rested on top.'},
 'G01d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Lifting the bottom unattached book level carries the top book; '
                             'lifting the top book leaves the bottom book down.'},
 'G01e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When lifting one unattached stacked book level leaves the other '
                             'down, the lifted book rested on top.'},
 'G01f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying the supporting crate level brings the unattached toolbox '
                             'along; carrying only the toolbox leaves the crate behind.'},
 'G01g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Raising the supporting tray carries both objects; raising only the '
                             'unattached mug leaves the tray on the counter.'},
 'G01h': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When lifting one unattached stacked book level leaves the other '
                             'down, the lifted book rested on top.'},
 'G01i': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying the supporting crate level brings the unattached toolbox '
                             'along; carrying only the toolbox leaves the crate behind.'},
 'G02a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The smooth trays have no rims to catch each other. Tilting the lower tray '
                             'sends the upper tray sliding off. Tilting the upper tray leaves the lower one in place.'},
 'G02b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When steeply tilting one smooth stacked tray makes the other slide '
                             'off, the sliding tray rested on top.'},
 'G02c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When steeply tilting one smooth stacked tray makes the other slide '
                             'off, the sliding tray rested on top.'},
 'G02d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The smooth trays have no rims to catch each other. Tilting the lower tray '
                             'sends the upper tray sliding off. Tilting the upper tray leaves the lower one in place.'},
 'G02e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When steeply tilting one smooth stacked tray makes the other slide '
                             'off, the sliding tray rested on top.'},
 'G03a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A flat horizontal post top supports a released block; pressing '
                             'against a smooth vertical side does not.'},
 'G03b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Direct underneath contact on a stool supports a released brick; an '
                             'air gap above the stool lets it drop.'},
 'G03c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A flat horizontal post top supports a released block; pressing '
                             'against a smooth vertical side does not.'},
 'G03d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Direct underneath contact on a stool supports a released brick; an '
                             'air gap above the stool lets it drop.'},
 'G03e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Direct underneath contact on a stool supports a released brick; an '
                             'air gap above the stool lets it drop.'},
 'G03f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The object resting atop the shelf stays up upon release while the '
                             'object pressed against the smooth wall drops.'},
 'G03g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A flat horizontal post top supports a released block; pressing '
                             'against a smooth vertical side does not.'},
 'G04a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the sole chair a broomstick leans against makes it fall; '
                             'removing an untouched chair apart leaves it leaning.'},
 'G04b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When pulling one of two separated crates away makes a leaning ladder '
                             'fall, the ladder leaned against that crate.'},
 'G04c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the sole stick propping a lid open lets the lid drop shut; '
                             'removing a bystander brush leaves it open.'},
 'G04d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the sole stick propping a lid open lets the lid drop shut; '
                             'removing a bystander brush leaves it open.'},
 'G04e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the sole chair a broomstick leans against makes it fall; '
                             'removing an untouched chair apart leaves it leaning.'},
 'G04f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding out the sole brace propping a heavy hatch drops it shut; '
                             'sliding away the nearby unused brace leaves it open.'},
 'G04g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the sole stick propping a lid open lets the lid drop shut; '
                             'removing a bystander brush leaves it open.'},
 'G04h': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the sole chair a broomstick leans against makes it fall; '
                             'removing an untouched chair apart leaves it leaning.'},
 'G04i': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding out the sole brace propping a heavy hatch drops it shut; '
                             'sliding away the nearby unused brace leaves it open.'},
 'G05a': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the block under one end of a bridged uniform plank drops '
                             'that end while the other end stays supported.'},
 'G05b': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "When removing a block drops the plank's left end, that block "
                             'supported the left end.'},
 'G05c': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the block under one end of a bridged uniform plank drops '
                             'that end while the other end stays supported.'},
 'G05d': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the block under one end of a bridged uniform plank drops '
                             'that end while the other end stays supported.'},
 'G05e': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the block under one end of a bridged uniform plank drops '
                             'that end while the other end stays supported.'},
 'G06a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'The brick drops when the box supports it. When the step supports the brick, '
                             'the box only touches its side.'},
 'G06b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'When removing one block drops an unattached kettle, the removed '
                             'block was the one underneath rather than the side-touching block.'},
 'G06c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'When removing one block drops an unattached kettle, the removed '
                             'block was the one underneath rather than the side-touching block.'},
 'G06d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'The brick drops when the box supports it. When the step supports the brick, '
                             'the box only touches its side.'},
 'G06e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'When removing one block drops an unattached kettle, the removed '
                             'block was the one underneath rather than the side-touching block.'},
 'G06f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'The brick drops when the box supports it. When the step supports the brick, '
                             'the box only touches its side.'},
 'G06g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Whether removing the stool drops the pot determines whether the pot '
                             'rested on the stool or on the crate.'},
 'G06h': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'When removing one block drops an unattached kettle, the removed '
                             'block was the one underneath rather than the side-touching block.'},
 'G07a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'irrelevant_dimension',
          'annotation_note': 'A short box underneath with clearance does not bear load; removing a '
                             'supporting stool drops the board, while removing the short box does '
                             'not.'},
 'G07b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'irrelevant_dimension',
          'annotation_note': 'Removing the load-bearing crate drops the bridged shelf; removing '
                             'the shorter crate clearing underneath leaves the shelf level.'},
 'G07c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'irrelevant_dimension',
          'annotation_note': 'A short box underneath with clearance does not bear load; removing a '
                             'supporting stool drops the board, while removing the short box does '
                             'not.'},
 'G07d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'irrelevant_dimension',
          'annotation_note': 'A short box underneath with clearance does not bear load; removing a '
                             'supporting stool drops the board, while removing the short box does '
                             'not.'},
 'G07e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'irrelevant_dimension',
          'annotation_note': 'Removing the load-bearing crate drops the bridged shelf; removing '
                             'the shorter crate clearing underneath leaves the shelf level.'},
 'G08a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Load-bearing underneath support determines whether removing a box '
                             'drops the vase, independent of which box is heavier.'},
 'G08b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Underneath support determines dropping even when the side-touching '
                             'distractor box is heavier.'},
 'G08c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Load-bearing underneath support determines whether removing a box '
                             'drops the vase, independent of which box is heavier.'},
 'G08d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Load-bearing underneath support determines whether removing a box '
                             'drops the vase, independent of which box is heavier.'},
 'G08e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Underneath support determines dropping even when the heavier '
                             'side-touching distractor box is mentioned first.'},
 'A01a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A firm bond lifts the blue tile with the red one. With only edge contact, '
                             'the blue tile stays on the table.'},
 'A01b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tape along an edge couples the chart to the dragged poster; mere '
                             'side touching does not.'},
 'A01c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When picking up one of two adjacent boxes lifts the other too, the '
                             'two boxes are joined together.'},
 'A01d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A firm bond lifts the blue tile with the red one. With only edge contact, '
                             'the blue tile stays on the table.'},
 'A01e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When picking up one of two adjacent boxes lifts the other too, the '
                             'two boxes are joined together.'},
 'A01f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Lifting the mat raises only the card taped to its edge while the '
                             'merely touching card stays down.'},
 'A01g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tape along an edge couples the chart to the dragged poster; mere '
                             'side touching does not.'},
 'A01h': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A firm bond lifts the blue tile with the red one. With only edge contact, '
                             'the blue tile stays on the table.'},
 'A02a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Clipping a note to a folder makes it rise with the folder; lying '
                             'unclipped beside it leaves the note down.'},
 'A02b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A stapled receipt moves with the carried envelope; a separate '
                             'receipt beside it stays behind.'},
 'A02c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Clipping a note to a folder makes it rise with the folder; lying '
                             'unclipped beside it leaves the note down.'},
 'A02d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A stapled receipt moves with the carried envelope; a separate '
                             'receipt beside it stays behind.'},
 'A02e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the clipped ticket rises with the binder while the unclipped '
                             'ticket stays down.'},
 'A02f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the tag buckled to the suitcase handle travels along when '
                             'wheeled away.'},
 'A02g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the tag buckled to the suitcase handle travels along when '
                             'wheeled away.'},
 'A03a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A hitched tow bar pulls the trailer forward with the bike; an '
                             'unhitched trailer stays still.'},
 'A03b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the railcar joined to the engine by the coupler rolls forward.'},
 'A03c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the railcar joined to the engine by the coupler rolls forward.'},
 'A03d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A hitched tow bar pulls the trailer forward with the bike; an '
                             'unhitched trailer stays still.'},
 'A03e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A latched tow bar pulls the wagon with the tractor; an unlatched tow '
                             'bar leaves the wagon behind.'},
 'A03f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the railcar joined to the engine by the coupler rolls forward.'},
 'A04a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A tight rope linking the boats tows the rowboat forward; an untied '
                             'boat stays behind.'},
 'A04b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A tight rope linking the boats tows the rowboat forward; an untied '
                             'boat stays behind.'},
 'A04c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "Only the sled linked to Ben's pack by the tight strap slides along "
                             'when he skis forward.'},
 'A04d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "Only the sled linked to Ben's pack by the tight strap slides along "
                             'when he skis forward.'},
 'A04e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A tight rope linking the boats tows the rowboat forward; an untied '
                             'boat stays behind.'},
 'A05a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When a board is inverted, the glued object stays on while the '
                             'unglued object falls off.'},
 'A05b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tape holds a photo against gravity when the cutting board is flipped '
                             'face down; an untaped photo falls off.'},
 'A05c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On an inverted board, the object that stays on is the attached one.'},
 'A05d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tape holds a photo against gravity when the cutting board is flipped '
                             'face down; an untaped photo falls off.'},
 'A05e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tape holds a photo against gravity when the cutting board is flipped '
                             'face down; an untaped photo falls off.'},
 'A05f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When a board is inverted, the glued object stays on while the '
                             'unglued object falls off.'},
 'A05g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When a board is inverted, the glued object stays on while the '
                             'unglued object falls off.'},
 'A06a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a steeply tilted smooth tray, the unclamped item slides off while '
                             'the clamped item stays put.'},
 'A06b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A tight strap holds the cooler when the smooth sled is stood on end; '
                             'an unstrapped cooler slides off.'},
 'A06c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A tight strap holds the cooler when the smooth sled is stood on end; '
                             'an unstrapped cooler slides off.'},
 'A06d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A clamped bowl stays on a steeply tilted smooth tray; an unclamped '
                             'bowl slides off.'},
 'A06e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a steeply tilted smooth tray, the unclamped item slides off while '
                             'the clamped item stays put.'},
 'A07a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Bolting holds a lamp under a cabinet after release; merely pressing '
                             'it against the underside lets it drop.'},
 'A07b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Under a high rack, the tin that stays up upon release is the '
                             'fastened tin.'},
 'A07c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Bolting holds a lamp under a cabinet after release; merely pressing '
                             'it against the underside lets it drop.'},
 'A08a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Screwing a mirror to a vertical wall keeps it up upon release; '
                             'merely pressing it flat lets it fall.'},
 'A08b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a vertical wall, the taped item stays up while the pressed-only '
                             'item drops upon release.'},
 'A08c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a vertical wall, the taped item stays up while the pressed-only '
                             'item drops upon release.'},
 'A08d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Pinning holds a flyer on a vertical corkboard; merely holding it '
                             'flat against the board lets it tumble upon release.'},
 'A08e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Pinning holds a flyer on a vertical corkboard; merely holding it '
                             'flat against the board lets it tumble upon release.'},
 'A08f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Screwing a mirror to a vertical wall keeps it up upon release; '
                             'merely pressing it flat lets it fall.'},
 'A09a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The item hung on the high hook stays suspended while the item merely '
                             'held beside the hook falls upon release.'},
 'A09b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Hooking a lantern onto a high peg keeps it hanging; merely holding '
                             'it beside the peg lets it drop.'},
 'A09c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The item hung on the high hook stays suspended while the item merely '
                             'held beside the hook falls upon release.'},
 'A09d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Hooking a lantern onto a high peg keeps it hanging; merely holding '
                             'it beside the peg lets it drop.'},
 'A10a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A fastening bar couples its cube to the lifted box while the cube '
                             "merely touching the box's side stays down."},
 'A10b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': "When both badges touch a toolbox's side, the badge that rises with "
                             'the toolbox is the fastened one.'},
 'A10c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A fastening bar couples its cube to the lifted box while the cube '
                             "merely touching the box's side stays down."},
 'A10d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A fastening bar couples its cube to the lifted box while the cube '
                             "merely touching the box's side stays down."},
 'A10e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A fastening bar couples its cube to the lifted box while the cube '
                             "merely touching the box's side stays down."},
 'A10f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A fastening bar couples its cube to the lifted box while the cube '
                             "merely touching the box's side stays down."},
 'A11a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A tight rope across a gap tows the linked kayak while the kayak '
                             "merely touching the boat's side stays behind."},
 'A11b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A tight cord across a wide gap pulls the sled forward, whereas '
                             'direct unlinked bumper contact does not.'},
 'A11c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A tight rope across a gap tows the linked kayak while the kayak '
                             "merely touching the boat's side stays behind."},
 'A11d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A tight cord across a wide gap pulls the sled forward, whereas '
                             'direct unlinked bumper contact does not.'},
 'A12a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Mechanical linkage by a bar determines which wagon rolls with the '
                             'scooter, independent of near vs. far proximity.'},
 'A12b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'The bar link pulls the linked wagon even when it sits farther away '
                             'than the unlinked distractor wagon.'},
 'A12c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'The bar link pulls the far linked wagon while the near unlinked '
                             'wagon stays put.'},
 'A12d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Mechanical linkage by a bar determines which wagon rolls with the '
                             'scooter, independent of near vs. far proximity.'},
 'A12e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'The bar link pulls the far linked wagon even when the near unlinked '
                             'distractor is mentioned first.'},
 'B01a': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A uniform brick stays flat when most of it rests on the shelf and '
                             'tips off when most hangs past the edge.'},
 'B01b': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Whether a released uniform tray stays flat or falls off determines '
                             'whether most of it rested on the counter.'},
 'B01c': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A uniform brick stays flat when most of it rests on the shelf and '
                             'tips off when most hangs past the edge.'},
 'B01d': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Whether a released uniform tray stays flat or falls off determines '
                             'whether most of it rested on the counter.'},
 'B01e': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A uniform brick stays flat when most of it rests on the shelf and '
                             'tips off when most hangs past the edge.'},
 'B01f': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A uniform brick stays flat when most of it rests on the shelf and '
                             'tips off when most hangs past the edge.'},
 'B02a': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A wide center block keeps a uniform plank balanced when one end '
                             'stool is removed; without it, removing one stool tips the plank.'},
 'B02b': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "Supporting a uniform tray's center on a wide block keeps it "
                             'balanced; supporting only one end makes it fall off.'},
 'B02c': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A wide center block keeps a uniform plank balanced when one end '
                             'stool is removed; without it, removing one stool tips the plank.'},
 'B02d': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "Supporting a uniform tray's center on a wide block keeps it "
                             'balanced; supporting only one end makes it fall off.'},
 'B02e': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A wide center block keeps a uniform plank balanced when one end '
                             'stool is removed; without it, removing one stool tips the plank.'},
 'B02f': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A wide center block keeps a uniform plank balanced when one end '
                             'stool is removed; without it, removing one stool tips the plank.'},
 'B02g': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Removing the end block leaves the uniform plank balanced on the wide '
                             'center block; removing the center block tips it down.'},
 'B03a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Setting a heavy kettle on the supported end keeps a half-off light '
                             'board flat; setting it on the hanging end tips it off.'},
 'B03b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Whether adding a heavy brick to a half-off light plank keeps it flat '
                             'or tips it determines which end holds the brick.'},
 'B03c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Whether adding a heavy brick to a half-off light plank keeps it flat '
                             'or tips it determines which end holds the brick.'},
 'B03d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Setting a heavy kettle on the supported end keeps a half-off light '
                             'board flat; setting it on the hanging end tips it off.'},
 'B03e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Setting a heavy kettle on the supported end keeps a half-off light '
                             'board flat; setting it on the hanging end tips it off.'},
 'B03f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'The heavy brick dictates balance of a half-off board despite a light '
                             'sponge on the opposite end.'},
 'B04a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "At equal distances on a centered seesaw, the heavier crate's end "
                             'tilts down while the lighter end rises.'},
 'B04b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'At opposite ends of a centered balance beam, the bucket that drops '
                             'is heavier than the bucket that rises.'},
 'B04c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'At opposite ends of a centered balance beam, the bucket that drops '
                             'is heavier than the bucket that rises.'},
 'B04d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "At equal distances on a centered seesaw, the heavier crate's end "
                             'tilts down while the lighter end rises.'},
 'B04e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "At equal distances on a centered seesaw, the heavier crate's end "
                             'tilts down while the lighter end rises.'},
 'B05a': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding one of two identical balanced bricks inward shortens its '
                             'lever arm so the opposite end tilts down.'},
 'B05b': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'For identical pots on a centered beam, the pot that drops sits '
                             'farther from the middle.'},
 'B05c': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding one of two identical balanced bricks inward shortens its '
                             'lever arm so the opposite end tilts down.'},
 'B05d': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding one of two identical balanced bricks inward shortens its '
                             'lever arm so the opposite end tilts down.'},
 'B05e': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding one of two identical balanced bricks inward shortens its '
                             'lever arm so the opposite end tilts down.'},
 'B05f': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'For identical pots on a centered beam, the pot that drops sits '
                             'farther from the middle.'},
 'B06a': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The tabletop rests freely on the post. A heavy toolbox at the center '
                             'keeps it level. At the edge the same load tips it.'},
 'B06b': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Whether a heavy pitcher leaves a pedestal tray level or tips it '
                             'determines whether it sat over the center or near the edge.'},
 'B06c': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The tabletop rests freely on the post. A heavy toolbox at the center '
                             'keeps it level. At the edge the same load tips it.'},
 'B06d': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Whether a heavy pitcher leaves a pedestal tray level or tips it '
                             'determines whether it sat over the center or near the edge.'},
 'B06e': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The tabletop rests freely on the post. A heavy toolbox at the center '
                             'keeps it level. At the edge the same load tips it.'},
 'B06f': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'The tabletop rests freely on the post. A heavy toolbox at the center '
                             'keeps it level. At the edge the same load tips it.'},
 'B07a': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Weight rather than physical size determines which end of a centered '
                             'seesaw drops.'},
 'B07b': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Weight rather than size determines seesaw motion even when the '
                             'heavier cube is smaller.'},
 'B07c': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'On a centered beam, dropping reveals greater weight even when the '
                             'dropping box is smaller.'},
 'B07d': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'On a centered beam, dropping reveals greater weight even when the '
                             'dropping box is smaller.'},
 'B07e': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Weight determines seesaw motion even when the bigger lighter cube is '
                             'mentioned first.'},
 'B07f': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Weight determines seesaw motion even when the smaller cube is '
                             'heavier.'},
 'B07g': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Weight rather than physical size determines which end of a centered '
                             'seesaw drops.'},
 'B08a': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'For a uniform bar, whether most of it overhangs the shelf edge '
                             'determines tipping, regardless of whether it is heavy or light.'},
 'B08b': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Overhang governs uniform tipping even when the overhanging bar is '
                             'light and the supported bar is heavy.'},
 'B08c': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Even a light uniform foam brick falls when mostly past the edge, '
                             'while a heavy uniform iron brick stays flat when mostly on the '
                             'counter.'},
 'B08d': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Overhang governs uniform tipping even when the overhanging bar is '
                             'light and the supported bar is heavy.'},
 'B08e': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Overhang governs uniform tipping even when the overhanging bar is '
                             'light and the supported bar is heavy.'},
 'B09a': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': "Balance follows the mallet's heavy head (center of mass) rather than "
                             'the longer light handle.'},
 'B09b': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Even when visually mostly past a ledge, staying flat vs. tipping '
                             'reveals whether the heavy iron end rested on the ledge.'},
 'B09c': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Even when visually mostly past a ledge, staying flat vs. tipping '
                             'reveals whether the heavy iron end rested on the ledge.'},
 'B09d': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': "Balance follows the mallet's heavy head (center of mass) rather than "
                             'the longer light handle.'},
 'B10a': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Lying flat gives an identical brick a wider base and lower center of '
                             'gravity, making it harder to tip than standing on end.'},
 'B10b': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a tilting grippy tray, the tall upright box has a narrower base '
                             'and tips over before the identical flat box.'},
 'B10c': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Lying flat gives an identical brick a wider base and lower center of '
                             'gravity, making it harder to tip than standing on end.'},
 'B10d': {'reasoning_type': 'geometric_reasoning',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a tilting grippy tray, the tall upright box has a narrower base '
                             'and tips over before the identical flat box.'},
 'B11a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Loading equal books on the bottom shelf lowers the center of '
                             'gravity, making that bookcase harder to tip.'},
 'B11b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a tilting grippy board, the top-heavy can tips over before the '
                             'identical bottom-heavy can.'},
 'B11c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Loading equal books on the bottom shelf lowers the center of '
                             'gravity, making that bookcase harder to tip.'},
 'B11d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'On a tilting grippy board, the top-heavy can tips over before the '
                             'identical bottom-heavy can.'},
 'C01a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying a solid-bottom basket brings the apple resting inside along '
                             'while leaving an apple beside it behind.'},
 'C01b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When lifting an open tote bag lifts an unattached key too, the key '
                             'sat inside the bag.'},
 'C01c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying a solid-bottom basket brings the apple resting inside along '
                             'while leaving an apple beside it behind.'},
 'C01d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When lifting an open tote bag lifts an unattached key too, the key '
                             'sat inside the bag.'},
 'C01e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying a solid-bottom basket brings the apple resting inside along '
                             'while leaving an apple beside it behind.'},
 'C01f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying a solid-bottom basket brings the apple resting inside along '
                             'while leaving an apple beside it behind.'},
 'C01g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the fruit sitting inside the carried lunchbox travels along; '
                             'the fruit resting beside it stays behind.'},
 'C01h': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the fruit sitting inside the carried lunchbox travels along; '
                             'the fruit resting beside it stays behind.'},
 'C01i': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Only the fruit sitting inside the carried lunchbox travels along; '
                             'the fruit resting beside it stays behind.'},
 'C01j': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying a solid-bottom basket brings the apple resting inside along '
                             'while leaving an apple beside it behind.'},
 'C02a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A solid-bottom cup lifts the marble inside; lifting a bottomless '
                             'tube leaves the marble on the table.'},
 'C02b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When picking up a tin containing a bolt lifts the bolt too, the tin '
                             'has a solid bottom rather than an open bottom.'},
 'C02c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A solid-bottom cup lifts the marble inside; lifting a bottomless '
                             'tube leaves the marble on the table.'},
 'C02d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When picking up a tin containing a bolt lifts the bolt too, the tin '
                             'has a solid bottom rather than an open bottom.'},
 'C02e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A solid-bottom cup lifts the marble inside; lifting a bottomless '
                             'tube leaves the marble on the table.'},
 'C02f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Lifting both containers raises only the item in the closed-bottom '
                             'mug while the item inside the open-ended sleeve stays down.'},
 'C03a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding an upside-down mug across a table pushes the enclosed coin '
                             'along; lifting it straight up leaves the coin put.'},
 'C03b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When moving an inverted bowl moves the enclosed marble along on a '
                             'counter, the bowl was slid flat rather than lifted straight up.'},
 'C03c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding an upside-down mug across a table pushes the enclosed coin '
                             'along; lifting it straight up leaves the coin put.'},
 'C03d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Sliding an upside-down mug across a table pushes the enclosed coin '
                             'along; lifting it straight up leaves the coin put.'},
 'C04a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A screwed-shut lid retains beads when a jar is held upside down; '
                             'without a lid, the beads fall out.'},
 'C04b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Holding a coin pouch upside down in midair reveals whether it is '
                             'zipped shut or unzipped.'},
 'C04c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A screwed-shut lid retains beads when a jar is held upside down; '
                             'without a lid, the beads fall out.'},
 'C04d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Holding a coin pouch upside down in midair reveals whether it is '
                             'zipped shut or unzipped.'},
 'C04e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A screwed-shut lid retains beads when a jar is held upside down; '
                             'without a lid, the beads fall out.'},
 'C04f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When two jars are turned mouth down, the open jar pours out while '
                             'the sealed jar retains its liquid.'},
 'C04g': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When two jars are turned mouth down, the open jar pours out while '
                             'the sealed jar retains its liquid.'},
 'C04h': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When two jars are turned mouth down, the open jar pours out while '
                             'the sealed jar retains its liquid.'},
 'C04i': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When two jars are turned mouth down, the open jar pours out while '
                             'the sealed jar retains its liquid.'},
 'C05a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A solid-bottom cup held in midair catches a dropped pebble; an open '
                             'pipe lets it fall straight through.'},
 'C05b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tipping a crate onto its side retains cans when the side door is '
                             'latched shut and spills them when it hangs open.'},
 'C05c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tipping a crate onto its side retains cans when the side door is '
                             'latched shut and spills them when it hangs open.'},
 'C05d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A solid-bottom cup held in midair catches a dropped pebble; an open '
                             'pipe lets it fall straight through.'},
 'C05e': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A solid-bottom cup held in midair catches a dropped pebble; an open '
                             'pipe lets it fall straight through.'},
 'C05f': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Tipping a crate onto its side retains cans when the side door is '
                             'latched shut and spills them when it hangs open.'},
 'C06a': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying the bucket carries the stone inside too; carrying only the '
                             'unattached stone leaves the bucket behind.'},
 'C06b': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When lifting one of an enclosed mug-pot pair lifts both together, '
                             'the outer pot was lifted.'},
 'C06c': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'When lifting one of an enclosed mug-pot pair lifts both together, '
                             'the outer pot was lifted.'},
 'C06d': {'reasoning_type': 'physical_relation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'Carrying the bucket carries the stone inside too; carrying only the '
                             'unattached stone leaves the bucket behind.'},
 'C07a': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Only the coin enclosed inside the box rises when the box is picked '
                             'up; the coin merely hidden behind it stays down.'},
 'C07b': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Only the object inside the closed bag travels along; the object '
                             'merely touching its side stays behind.'},
 'C07c': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Only the object inside the closed bag travels along; the object '
                             'merely touching its side stays behind.'},
 'C07d': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Only the coin enclosed inside the box rises when the box is picked '
                             'up; the coin merely hidden behind it stays down.'},
 'C07e': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Only the object inside the closed bag travels along; the object '
                             'merely touching its side stays behind.'},
 'C08a': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': "Whether a jar's lid is sealed—not jar depth—determines whether "
                             'marbles stay inside when turned upside down.'},
 'C08b': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Lid sealing—not jar depth—retains marbles when inverted, even for a '
                             'shallow sealed jar vs. a deep open jar.'},
 'C08c': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Even when the open tin is deeper and the sealed tin is shallow, nuts '
                             'spill only from the open tin.'},
 'C08d': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Lid sealing—not jar depth—retains marbles when inverted, even for a '
                             'shallow sealed jar vs. a deep open jar.'},
 'C08e': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Lid sealing—not jar depth—retains marbles when inverted, even for a '
                             'shallow sealed jar vs. a deep open jar.'},
 'C08f': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Even when the open tin is deeper and the sealed tin is shallow, nuts '
                             'spill only from the open tin.'},
 'C08g': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'Even when the open tin is deeper and the sealed tin is shallow, nuts '
                             'spill only from the open tin.'},
 'C09a': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'none',
          'annotation_note': 'A solid bottom—not overall bin size—determines whether lifting a bin '
                             'carries the ball inside.'},
 'C09b': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A solid bottom—not bin size—lifts the ball, even when the solid bin '
                             'is small and the bottomless bin is big.'},
 'C09c': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A small closed-bottom bowl lifts the apple while a large open-bottom '
                             'box leaves the apple on the desk.'},
 'C09d': {'reasoning_type': 'property_dissociation',
          'inference_status': 'entailed',
          'cue_design': 'crossed_dimensions',
          'annotation_note': 'A solid bottom—not bin size—lifts the ball, even when the solid bin '
                             'is small and the bottomless bin is big.'}}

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
    source_pair_id=None,
):
    entry = dict(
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
    if source_pair_id is not None:
        entry["source_pair_id"] = source_pair_id
    CASES.append(entry)


add_case(
    pair_id='G01a', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_coupling',
    contexts=[
        'Sam sets the red book on the blue book, then lifts the blue book level.',
        'Sam sets the blue book on the red book, then lifts the blue book level.',
    ],
    targets=[
        'The red book rises too.',
        'The red book stays down.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'top_object': 'red book', 'bottom_object': 'blue book', 'moved_object': 'blue book', 'queried_object': 'red book', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'red book', 'supporter': 'blue book', 'objects': ['red book', 'blue book']}},
        {'unattached': True, 'lifted_level': True, 'top_object': 'blue book', 'bottom_object': 'red book', 'moved_object': 'blue book', 'queried_object': 'red book', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'red book', 'supporter': 'blue book', 'objects': ['red book', 'blue book']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`); `sets` guarantees unattached; `level` prevents tipping; active baseline paired with `G01d`.',
)
add_case(
    pair_id='G01b', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_coupling',
    contexts=[
        'Ana sets a mug on a tray on the counter, then raises the tray level.',
        'Ana sets a mug on a tray on the counter, then raises the mug straight up.',
    ],
    targets=[
        'Both the mug and tray rise.',
        'The tray stays on the counter.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'top_object': 'mug', 'bottom_object': 'tray', 'moved_object': 'tray', 'queried_object': 'mug', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'mug', 'supporter': 'tray', 'surface': 'counter', 'objects': ['mug', 'tray']}},
        {'unattached': True, 'lifted_level': True, 'top_object': 'mug', 'bottom_object': 'tray', 'moved_object': 'mug', 'queried_object': 'mug', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'mug', 'supporter': 'tray', 'surface': 'counter', 'objects': ['mug', 'tray']}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 16w; 6w / 6w. Fixed everyday kitchen scene, action-target swap; penalizes lexical-recency shortcut on `tray`; active baseline paired with `G01g`.',
)
add_case(
    pair_id='G01c', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_reverse',
    contexts=[
        'The red and blue books sit stacked, unattached. When Eli lifts the blue book level, the red book stays down.',
        'The red and blue books sit stacked, unattached. When Eli lifts the red book level, the blue book stays down.',
    ],
    targets=[
        'The blue book rested on the red book.',
        'The red book rested on the blue book.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'objects': ['red book', 'blue book'], 'moved_object': 'blue book', 'other_moved': False, 'queried_relation': 'top', 'queried_object': 'blue book', 'entities': {'agent': 'Eli', 'objects': ['red book', 'blue book']}},
        {'unattached': True, 'lifted_level': True, 'objects': ['red book', 'blue book'], 'moved_object': 'red book', 'other_moved': False, 'queried_relation': 'top', 'queried_object': 'blue book', 'entities': {'agent': 'Eli', 'objects': ['red book', 'blue book']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 8w / 8w. Reverse diagnostic; exact word-bag swap in both contexts and targets; paired with `G01h`.',
)
add_case(
    pair_id='G01d', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_coupling',
    contexts=[
        'The red book is set on the blue book by Sam, then the blue book is lifted level.',
        'The blue book is set on the red book by Sam, then the blue book is lifted level.',
    ],
    targets=[
        'The red book rises too.',
        'The red book stays down.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'top_object': 'red book', 'bottom_object': 'blue book', 'moved_object': 'blue book', 'queried_object': 'red book', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'red book', 'supporter': 'blue book', 'objects': ['red book', 'blue book']}},
        {'unattached': True, 'lifted_level': True, 'top_object': 'blue book', 'bottom_object': 'red book', 'moved_object': 'blue book', 'queried_object': 'red book', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'red book', 'supporter': 'blue book', 'objects': ['red book', 'blue book']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 18w; 5w / 5w. Matched passive-voice twin of `G01a`, holding targets and exact `red` ↔ `blue` word-bag swap fixed.',
)
add_case(
    pair_id='G01e', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_reverse',
    contexts=[
        'Two books sit stacked, unattached. When Eli lifts the blue book level, the red book rises too.',
        'Two books sit stacked, unattached. When Eli lifts the blue book level, the red book does not rise.',
    ],
    targets=[
        'The red book rested on the blue book.',
        'The blue book rested on the red book.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'objects': ['red book', 'blue book'], 'moved_object': 'blue book', 'other_moved': True, 'queried_relation': 'top', 'queried_object': 'red book', 'entities': {'agent': 'Eli', 'objects': ['red book', 'blue book']}},
        {'unattached': True, 'lifted_level': True, 'objects': ['red book', 'blue book'], 'moved_object': 'blue book', 'other_moved': False, 'queried_relation': 'top', 'queried_object': 'red book', 'entities': {'agent': 'Eli', 'objects': ['red book', 'blue book']}},
    ],
    context_diff='negation', target_diff='variable swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='17w / 18w; 8w / 8w. Reverse diagnostic with explicit context negation (`rises too` ↔ `does not rise`) and affirmative variable-swap targets.',
)
add_case(
    pair_id='G01f', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_coupling',
    contexts=[
        'Ben sets a toolbox flat on a crate, then carries the crate level down the hall.',
        'Ben sets a toolbox flat on a crate, then carries the toolbox off down the hall.',
    ],
    targets=[
        'Both the toolbox and crate travel along.',
        'The crate remains behind where it sat.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'top_object': 'toolbox', 'bottom_object': 'crate', 'moved_object': 'crate', 'queried_object': 'toolbox', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'target_object': 'toolbox', 'supporter': 'crate', 'objects': ['toolbox', 'crate']}},
        {'unattached': True, 'lifted_level': True, 'top_object': 'toolbox', 'bottom_object': 'crate', 'moved_object': 'toolbox', 'queried_object': 'toolbox', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'target_object': 'toolbox', 'supporter': 'crate', 'objects': ['toolbox', 'crate']}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 7w / 7w. Everyday carrying action (`carries` + `travel along` / `remains behind`) diversifying verbs away from `lifts`/`stays`; present-tense baseline paired with `G01i`.',
)
add_case(
    pair_id='G01g', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_coupling',
    contexts=[
        'A mug is set on a tray on the counter by Ana, then the tray is raised level.',
        'A mug is set on a tray on the counter by Ana, then the mug is raised straight up.',
    ],
    targets=[
        'Both the mug and tray rise.',
        'The tray stays on the counter.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'top_object': 'mug', 'bottom_object': 'tray', 'moved_object': 'tray', 'queried_object': 'mug', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'mug', 'supporter': 'tray', 'surface': 'counter', 'objects': ['mug', 'tray']}},
        {'unattached': True, 'lifted_level': True, 'top_object': 'mug', 'bottom_object': 'tray', 'moved_object': 'mug', 'queried_object': 'mug', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'mug', 'supporter': 'tray', 'surface': 'counter', 'objects': ['mug', 'tray']}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 19w; 6w / 6w. Matched passive-voice twin of `G01b`, holding targets fixed on a distinct kitchen scene.',
)
add_case(
    pair_id='G01h', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_reverse',
    contexts=[
        'The red and blue books sit stacked, unattached. When Eli lifts the blue book level, the red book stays down.',
        'The red and blue books sit stacked, unattached. When Eli lifts the red book level, the blue book stays down.',
    ],
    targets=[
        'The red book sat beneath the blue book.',
        'The blue book sat beneath the red book.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'objects': ['red book', 'blue book'], 'moved_object': 'blue book', 'other_moved': False, 'queried_relation': 'bottom', 'queried_object': 'red book', 'entities': {'agent': 'Eli', 'objects': ['red book', 'blue book']}},
        {'unattached': True, 'lifted_level': True, 'objects': ['red book', 'blue book'], 'moved_object': 'red book', 'other_moved': False, 'queried_relation': 'bottom', 'queried_object': 'red book', 'entities': {'agent': 'Eli', 'objects': ['red book', 'blue book']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 8w / 8w. Matched `target_polarity` twin of `G01c`, querying the bottom/supporting book on identical contexts.',
)
add_case(
    pair_id='G01i', family='gravity_support', skill_id='bottom_up_support', rule='bottom_up_lift_coupling',
    contexts=[
        'Ben set a toolbox flat on a crate, then carried the crate level down the hall.',
        'Ben set a toolbox flat on a crate, then carried the toolbox off down the hall.',
    ],
    targets=[
        'Both the toolbox and crate traveled along.',
        'The crate remained behind where it sat.',
    ],
    evidence=[
        {'unattached': True, 'lifted_level': True, 'top_object': 'toolbox', 'bottom_object': 'crate', 'moved_object': 'crate', 'queried_object': 'toolbox', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'target_object': 'toolbox', 'supporter': 'crate', 'objects': ['toolbox', 'crate']}},
        {'unattached': True, 'lifted_level': True, 'top_object': 'toolbox', 'bottom_object': 'crate', 'moved_object': 'toolbox', 'queried_object': 'toolbox', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'target_object': 'toolbox', 'supporter': 'crate', 'objects': ['toolbox', 'crate']}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 7w / 7w. Matched past-tense narrative twin of `G01f`.',
)
add_case(
    pair_id='G02a', family='gravity_support', skill_id='bottom_up_support', rule='tilt_asymmetry',
    contexts=[
        'Lee stacks two smooth, flat trays without rims, brass on steel, then tilts the steel tray steeply.',
        'Lee stacks two smooth, flat trays without rims, steel on brass, then tilts the steel tray steeply.',
    ],
    targets=[
        'The brass tray slides off.',
        'The brass tray stays in place.',
    ],
    evidence=[
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'top_object': 'brass tray', 'bottom_object': 'steel tray', 'tilted_object': 'steel tray', 'queried_object': 'brass tray', 'entities': {'agent': 'Lee', 'target_object': 'brass tray', 'supporter': 'steel tray', 'objects': ['brass tray', 'steel tray']}},
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'top_object': 'steel tray', 'bottom_object': 'brass tray', 'tilted_object': 'steel tray', 'queried_object': 'brass tray', 'entities': {'agent': 'Lee', 'target_object': 'brass tray', 'supporter': 'steel tray', 'objects': ['brass tray', 'steel tray']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 5w / 6w. Exact word-bag swap (`brass` ↔ `steel`); flat trays without rims cannot nest; affirmative-target baseline paired with `G02d`.',
)
add_case(
    pair_id='G02b', family='gravity_support', skill_id='bottom_up_support', rule='tilt_asymmetry_reverse',
    contexts=[
        'Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray slides off.',
        'Two smooth, flat trays without rims are stacked. Lee tilts the steel tray steeply. The brass tray slides off.',
    ],
    targets=[
        'The steel tray rested on the brass tray.',
        'The brass tray rested on the steel tray.',
    ],
    evidence=[
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'objects': ['brass tray', 'steel tray'], 'tilted_object': 'brass tray', 'other_slid': True, 'queried_relation': 'top', 'queried_object': 'steel tray', 'entities': {'agent': 'Lee', 'objects': ['brass tray', 'steel tray']}},
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'objects': ['brass tray', 'steel tray'], 'tilted_object': 'steel tray', 'other_slid': True, 'queried_relation': 'top', 'queried_object': 'steel tray', 'entities': {'agent': 'Lee', 'objects': ['brass tray', 'steel tray']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='19w / 19w; 8w / 8w. Reverse diagnostic on tilting; exact word-bag swap in both contexts and targets; paired with `G02e`.',
)
add_case(
    pair_id='G02c', family='gravity_support', skill_id='bottom_up_support', rule='tilt_asymmetry_reverse',
    contexts=[
        'Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray slides off.',
        'Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray does not slide.',
    ],
    targets=[
        'The steel tray rested on the brass tray.',
        'The brass tray rested on the steel tray.',
    ],
    evidence=[
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'objects': ['brass tray', 'steel tray'], 'tilted_object': 'brass tray', 'other_slid': True, 'queried_relation': 'top', 'queried_object': 'steel tray', 'entities': {'agent': 'Lee', 'objects': ['brass tray', 'steel tray']}},
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'objects': ['brass tray', 'steel tray'], 'tilted_object': 'brass tray', 'other_slid': False, 'queried_relation': 'top', 'queried_object': 'steel tray', 'entities': {'agent': 'Lee', 'objects': ['brass tray', 'steel tray']}},
    ],
    context_diff='negation', target_diff='variable swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='19w / 20w; 8w / 8w. Reverse diagnostic with explicit context negation (`slides off` ↔ `does not slide`) and exact 2-entity word-bag targets.',
)
add_case(
    pair_id='G02d', family='gravity_support', skill_id='bottom_up_support', rule='tilt_asymmetry',
    contexts=[
        'Lee stacks two smooth, flat trays without rims, brass on steel, then tilts the steel tray steeply.',
        'Lee stacks two smooth, flat trays without rims, steel on brass, then tilts the steel tray steeply.',
    ],
    targets=[
        'The brass tray slides off.',
        'The brass tray does not slide off.',
    ],
    evidence=[
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'top_object': 'brass tray', 'bottom_object': 'steel tray', 'tilted_object': 'steel tray', 'queried_object': 'brass tray', 'entities': {'agent': 'Lee', 'target_object': 'brass tray', 'supporter': 'steel tray', 'objects': ['brass tray', 'steel tray']}},
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'top_object': 'steel tray', 'bottom_object': 'brass tray', 'tilted_object': 'steel tray', 'queried_object': 'brass tray', 'entities': {'agent': 'Lee', 'target_object': 'brass tray', 'supporter': 'steel tray', 'objects': ['brass tray', 'steel tray']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='17w / 17w; 5w / 7w. Matched `target_negation` twin of `G02a` (`does not slide off` vs. `stays in place`), holding contexts fixed.',
)
add_case(
    pair_id='G02e', family='gravity_support', skill_id='bottom_up_support', rule='tilt_asymmetry_reverse',
    contexts=[
        'Two smooth, flat trays without rims are stacked. Lee tilts the brass tray steeply. The steel tray slides off.',
        'Two smooth, flat trays without rims are stacked. Lee tilts the steel tray steeply. The brass tray slides off.',
    ],
    targets=[
        'The brass tray sat under the steel tray.',
        'The steel tray sat under the brass tray.',
    ],
    evidence=[
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'objects': ['brass tray', 'steel tray'], 'tilted_object': 'brass tray', 'other_slid': True, 'queried_relation': 'bottom', 'queried_object': 'brass tray', 'entities': {'agent': 'Lee', 'objects': ['brass tray', 'steel tray']}},
        {'unattached': True, 'smooth_surfaces': True, 'flat_rimless_trays': True, 'objects': ['brass tray', 'steel tray'], 'tilted_object': 'steel tray', 'other_slid': True, 'queried_relation': 'bottom', 'queried_object': 'brass tray', 'entities': {'agent': 'Lee', 'objects': ['brass tray', 'steel tray']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='19w / 19w; 8w / 8w. Matched `target_polarity` twin of `G02b`, querying the bottom/supporting tray on identical contexts.',
)
add_case(
    pair_id='G03a', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'High off the ground, Eva sets a wooden block atop a flat-topped post, then releases the block.',
        "High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.",
    ],
    targets=[
        'The block stays in place.',
        'The block falls to the ground.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'wooden block', 'supporter': 'post'}},
        {'unattached': True, 'support_type': 'side_contact_only', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'wooden block', 'supporter': 'post'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='contact_type_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 19w; 5w / 6w. Baillargeon top-vs-side support boundary; `High off the ground` rules out base support and `flat-topped` guarantees a valid top resting surface; exact 2×2 counterpart to `attachment_against_gravity` (`A08a`); paired with `G03c` and `G03g`.',
)
add_case(
    pair_id='G03b', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'Ben places a brick flat on a stool, then takes his hand off the brick.',
        'Ben holds a brick in midair above a stool, then takes his hand off the brick.',
    ],
    targets=[
        'The brick stays put.',
        'The brick drops down.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'brick', 'supporter': 'stool'}},
        {'unattached': True, 'support_type': 'air_gap', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'brick', 'supporter': 'stool'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='contact_type_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 16w; 4w / 4w. Direct contact underneath vs. empty air gap; explicit agent and released object; affirmative-target baseline paired with `G03e`.',
)
add_case(
    pair_id='G03c', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'High off the ground, Eva sets a wooden block on top of a flat-topped post, then releases the block.',
        "High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.",
    ],
    targets=[
        'The block stays in place.',
        'The block falls to the ground.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'wooden block', 'supporter': 'post'}},
        {'unattached': True, 'support_type': 'side_contact_only', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'wooden block', 'supporter': 'post'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='contact_type_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='19w / 19w; 5w / 6w. Matched `synonym_predicate` twin of `G03a` isolating high-frequency `on top of` vs. `atop`.',
)
add_case(
    pair_id='G03d', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'Ben holds a brick right above a stool, touching its top, then releases the brick.',
        'Ben holds a brick right above a stool, not touching its top, then releases the brick.',
    ],
    targets=[
        'The brick stays put.',
        'The brick drops down.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'brick', 'supporter': 'stool'}},
        {'unattached': True, 'support_type': 'air_gap', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'brick', 'supporter': 'stool'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='negation',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 16w; 4w / 4w. Explicit 1-word context negation (`touching` ↔ `not touching`) testing bag-of-words shortcuts with affirmative targets.',
)
add_case(
    pair_id='G03e', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'Ben places a brick flat on a stool, then takes his hand off the brick.',
        'Ben holds a brick in midair above a stool, then takes his hand off the brick.',
    ],
    targets=[
        'The brick does not drop.',
        'The brick drops down.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'brick', 'supporter': 'stool'}},
        {'unattached': True, 'support_type': 'air_gap', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'brick', 'supporter': 'stool'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='contact_type_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='15w / 16w; 5w / 4w. Matched `target_negation` twin of `G03b` (`does not drop` vs. `stays put`), holding contexts fixed.',
)
add_case(
    pair_id='G03f', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_pair_swap',
    contexts=[
        'Eva sets the mug atop a high shelf, holds the jar high against a smooth wall, and releases both.',
        'Eva sets the jar atop a high shelf, holds the mug high against a smooth wall, and releases both.',
    ],
    targets=[
        'The mug stays up while the jar drops down.',
        'The jar stays up while the mug drops down.',
    ],
    evidence=[
        {'unattached': True, 'supported_object': 'mug', 'unsupported_object': 'jar', 'queried_supported': 'mug', 'entities': {'agent': 'Eva', 'objects': ['mug', 'jar'], 'supporter': 'shelf', 'distractor': 'wall'}},
        {'unattached': True, 'supported_object': 'jar', 'unsupported_object': 'mug', 'queried_supported': 'mug', 'entities': {'agent': 'Eva', 'objects': ['mug', 'jar'], 'supporter': 'shelf', 'distractor': 'wall'}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='19w / 19w; 9w / 9w. Exact word-bag swap (`mug` ↔ `jar`) in both contexts and 2-entity targets; closes the context word-bag gap in `top_vs_non_supporting_contact`.',
)
add_case(
    pair_id='G03g', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'High off the ground, Eva sets a wooden block atop a flat-topped post, then releases the block.',
        "High off the ground, Eva holds a wooden block against a flat-topped post's smooth side, then releases the block.",
    ],
    targets=[
        'The block holds steady on top.',
        'The block tumbles to the ground.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'wooden block', 'supporter': 'post'}},
        {'unattached': True, 'support_type': 'side_contact_only', 'support_removed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'wooden block', 'supporter': 'post'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='contact_type_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 19w; 6w / 6w. Matched `target_synonym` twin of `G03a` (`holds steady` / `tumbles` vs. `stays in place` / `falls`).',
)
add_case(
    pair_id='G04a', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'A broomstick leans only against the oak chair; the pine chair sits apart. Lee pulls the oak chair away.',
        'A broomstick leans only against the pine chair; the oak chair sits apart. Lee pulls the oak chair away.',
    ],
    targets=[
        'The broomstick falls over.',
        'The broomstick stays leaning.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'leaning_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'broomstick', 'supporter': 'oak chair', 'distractor': 'pine chair', 'objects': ['oak chair', 'pine chair']}},
        {'unattached': True, 'support_type': 'leaning_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'broomstick', 'supporter': 'oak chair', 'distractor': 'pine chair', 'objects': ['oak chair', 'pine chair']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='19w / 19w; 4w / 4w. Exact word-bag swap (`oak` ↔ `pine`); `only against` + `sits apart` prevents leaning on both chairs; paired with `G04e` and `G04h`.',
)
add_case(
    pair_id='G04b', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_reverse',
    contexts=[
        'Walnut and birch crates sit apart; a ladder leans on one. Pulling the walnut crate away makes the ladder fall.',
        'Walnut and birch crates sit apart; a ladder leans on one. Pulling the birch crate away makes the ladder fall.',
    ],
    targets=[
        'The ladder leaned against the walnut crate.',
        'The ladder leaned against the birch crate.',
    ],
    evidence=[
        {'unattached': True, 'candidates': ['walnut crate', 'birch crate'], 'removed_object': 'walnut crate', 'target_dropped': True, 'queried_role': 'supporter', 'queried_object': 'walnut crate', 'entities': {'target_object': 'ladder', 'objects': ['walnut crate', 'birch crate']}},
        {'unattached': True, 'candidates': ['walnut crate', 'birch crate'], 'removed_object': 'birch crate', 'target_dropped': True, 'queried_role': 'supporter', 'queried_object': 'walnut crate', 'entities': {'target_object': 'ladder', 'objects': ['walnut crate', 'birch crate']}},
    ],
    context_diff='other', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 7w / 7w. Reverse diagnostic; `sit apart` + `Pulling ... away` rules out bumping the ladder over; single-entity swap (`walnut` ↔ `birch`) in contexts and targets.',
)
add_case(
    pair_id='G04c', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'A brush sits beside the trunk lid; a stick alone props it open. Lee removes the stick.',
        'A brush sits beside the trunk lid; a stick alone props it open. Lee removes the brush.',
    ],
    targets=[
        'The trunk lid drops shut.',
        'The trunk lid stays open.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'trunk lid', 'supporter': 'stick', 'distractor': 'brush'}},
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'trunk lid', 'supporter': 'stick', 'distractor': 'brush'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='B_A', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 5w / 5w. Distractor-first baseline clause order (`brush` before `stick`); `alone` rules out spring hinges or backup props; paired with `G04d` and `G04g`.',
)
add_case(
    pair_id='G04d', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'A brush sits beside the trunk lid; a stick alone holds it open. Lee removes the stick.',
        'A brush sits beside the trunk lid; a stick alone holds it open. Lee removes the brush.',
    ],
    targets=[
        'The trunk lid drops shut.',
        'The trunk lid stays open.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'trunk lid', 'supporter': 'stick', 'distractor': 'brush'}},
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'trunk lid', 'supporter': 'stick', 'distractor': 'brush'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='B_A', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 5w / 5w. Matched `synonym_predicate` twin of `G04c` isolating `holds ... open` vs. `props ... open`.',
)
add_case(
    pair_id='G04e', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'The pine chair sits apart; a broomstick leans only against the oak chair. Lee pulls the oak chair away.',
        'The oak chair sits apart; a broomstick leans only against the pine chair. Lee pulls the oak chair away.',
    ],
    targets=[
        'The broomstick falls over.',
        'The broomstick stays leaning.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'leaning_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'broomstick', 'supporter': 'oak chair', 'distractor': 'pine chair', 'objects': ['oak chair', 'pine chair']}},
        {'unattached': True, 'support_type': 'leaning_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'broomstick', 'supporter': 'oak chair', 'distractor': 'pine chair', 'objects': ['oak chair', 'pine chair']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='19w / 19w; 4w / 4w. Matched `clause_order` twin of `G04a`, placing the non-supporting chair clause first with identical word bag and targets.',
)
add_case(
    pair_id='G04f', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'The maple brace lies nearby; the cedar brace alone props the heavy hatch open. Nia slides the cedar brace out.',
        'The cedar brace lies nearby; the maple brace alone props the heavy hatch open. Nia slides the cedar brace out.',
    ],
    targets=[
        'The heavy hatch slams shut.',
        'The heavy hatch remains open.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'target_object': 'heavy hatch', 'supporter': 'cedar brace', 'distractor': 'maple brace', 'objects': ['cedar brace', 'maple brace']}},
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'target_object': 'heavy hatch', 'supporter': 'cedar brace', 'distractor': 'maple brace', 'objects': ['cedar brace', 'maple brace']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Exact word-bag swap (`cedar` ↔ `maple`); distractor-first clause order with fresh verbs (`lies`, `slides ... out`, `slams shut`, `remains open`); present-tense baseline paired with `G04i`.',
)
add_case(
    pair_id='G04g', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'A brush sits beside the trunk lid; a stick alone props it open. Lee removes the stick.',
        'A brush sits beside the trunk lid; a stick alone props it open. Lee removes the brush.',
    ],
    targets=[
        'The trunk lid drops shut.',
        'The trunk lid does not drop shut.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'trunk lid', 'supporter': 'stick', 'distractor': 'brush'}},
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'trunk lid', 'supporter': 'stick', 'distractor': 'brush'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='B_A', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='17w / 17w; 5w / 7w. Matched `target_negation` twin of `G04c` (`does not drop shut` vs. `stays open`), holding contexts fixed.',
)
add_case(
    pair_id='G04h', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'A broomstick leans only against the oak chair; the pine chair sits apart. Lee pulls the oak chair away.',
        'A broomstick leans only against the pine chair; the oak chair sits apart. Lee pulls the oak chair away.',
    ],
    targets=[
        'The broomstick topples over.',
        'The broomstick remains leaning.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'leaning_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'broomstick', 'supporter': 'oak chair', 'distractor': 'pine chair', 'objects': ['oak chair', 'pine chair']}},
        {'unattached': True, 'support_type': 'leaning_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Lee', 'target_object': 'broomstick', 'supporter': 'oak chair', 'distractor': 'pine chair', 'objects': ['oak chair', 'pine chair']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='19w / 19w; 4w / 4w. Matched `target_synonym` twin of `G04a` (`topples over` / `remains leaning` vs. `falls over` / `stays leaning`), holding contexts fixed.',
)
add_case(
    pair_id='G04i', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_release',
    contexts=[
        'The maple brace lay nearby; the cedar brace alone propped the heavy hatch open. Nia slid the cedar brace out.',
        'The cedar brace lay nearby; the maple brace alone propped the heavy hatch open. Nia slid the cedar brace out.',
    ],
    targets=[
        'The heavy hatch slammed shut.',
        'The heavy hatch remained open.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'target_object': 'heavy hatch', 'supporter': 'cedar brace', 'distractor': 'maple brace', 'objects': ['cedar brace', 'maple brace']}},
        {'unattached': True, 'support_type': 'wedged_prop', 'support_removed': False, 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'target_object': 'heavy hatch', 'supporter': 'cedar brace', 'distractor': 'maple brace', 'objects': ['cedar brace', 'maple brace']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched past-tense narrative twin of `G04f`, preserving exact `cedar` ↔ `maple` word-bag swap.',
)
add_case(
    pair_id='G05a', family='gravity_support', skill_id='support_geometry_and_props', rule='bridge_end_drop',
    contexts=[
        'A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.',
        'A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.',
    ],
    targets=[
        "The plank's left end drops.",
        "The plank's right end drops.",
    ],
    evidence=[
        {'uniform_plank': True, 'left_support': 'tan block', 'right_support': 'gray block', 'removed_support': 'tan block', 'queried_end': 'left', 'queried_state': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
        {'uniform_plank': True, 'left_support': 'gray block', 'right_support': 'tan block', 'removed_support': 'tan block', 'queried_end': 'left', 'queried_state': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 5w / 5w. Exact word-bag swap (`tan` ↔ `gray`); `uniform` ensures center of mass falls past the remaining end block; `removes` avoids horizontal-drag ambiguity; paired with `G05c`, `G05d`, and `G05e`.',
)
add_case(
    pair_id='G05b', family='gravity_support', skill_id='support_geometry_and_props', rule='support_geometry_reverse',
    contexts=[
        'A uniform plank spans the tan and gray blocks. Removing the tan block drops the left end.',
        'A uniform plank spans the tan and gray blocks. Removing the gray block drops the left end.',
    ],
    targets=[
        'The left end rested on the tan block.',
        'The left end rested on the gray block.',
    ],
    evidence=[
        {'unattached': True, 'candidates': ['tan block', 'gray block'], 'removed_object': 'tan block', 'target_dropped': True, 'queried_role': 'supporter', 'queried_object': 'tan block', 'entities': {'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
        {'unattached': True, 'candidates': ['tan block', 'gray block'], 'removed_object': 'gray block', 'target_dropped': True, 'queried_role': 'supporter', 'queried_object': 'tan block', 'entities': {'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
    ],
    context_diff='other', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 17w; 8w / 8w. Reverse diagnostic on bridged end supports; single-entity swap (`tan` ↔ `gray`) in contexts and targets.',
)
add_case(
    pair_id='G05c', family='gravity_support', skill_id='support_geometry_and_props', rule='bridge_end_drop',
    contexts=[
        'A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.',
        'A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.',
    ],
    targets=[
        'The left end drops while the right end stays supported.',
        'The right end drops while the left end stays supported.',
    ],
    evidence=[
        {'uniform_plank': True, 'left_support': 'tan block', 'right_support': 'gray block', 'removed_support': 'tan block', 'queried_end': 'left', 'queried_state': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
        {'uniform_plank': True, 'left_support': 'gray block', 'right_support': 'tan block', 'removed_support': 'tan block', 'queried_end': 'left', 'queried_state': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    source_pair_id='G05a',
    review_note='18w / 18w; 10w / 10w. Matched 2-entity exact-word-bag target swap twin of `G05a` (`left` ↔ `right`), holding contexts fixed.',
)
add_case(
    pair_id='G05d', family='gravity_support', skill_id='support_geometry_and_props', rule='bridge_end_drop',
    contexts=[
        'A uniform plank rests across two blocks: left on tan, right on gray. The tan block is removed by Mia.',
        'A uniform plank rests across two blocks: left on gray, right on tan. The tan block is removed by Mia.',
    ],
    targets=[
        "The plank's left end drops.",
        "The plank's right end drops.",
    ],
    evidence=[
        {'uniform_plank': True, 'left_support': 'tan block', 'right_support': 'gray block', 'removed_support': 'tan block', 'queried_end': 'left', 'queried_state': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
        {'uniform_plank': True, 'left_support': 'gray block', 'right_support': 'tan block', 'removed_support': 'tan block', 'queried_end': 'left', 'queried_state': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched passive-voice twin of `G05a`, holding targets and exact `tan` ↔ `gray` word-bag swap fixed.',
)
add_case(
    pair_id='G05e', family='gravity_support', skill_id='support_geometry_and_props', rule='bridge_end_drop',
    contexts=[
        'A uniform plank rests across two blocks: left on tan, right on gray. Mia removes the tan block.',
        'A uniform plank rests across two blocks: left on gray, right on tan. Mia removes the tan block.',
    ],
    targets=[
        "The plank's right end stays supported.",
        "The plank's left end stays supported.",
    ],
    evidence=[
        {'uniform_plank': True, 'left_support': 'tan block', 'right_support': 'gray block', 'removed_support': 'tan block', 'queried_end': 'right', 'queried_state': 'supported', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
        {'uniform_plank': True, 'left_support': 'gray block', 'right_support': 'tan block', 'removed_support': 'tan block', 'queried_end': 'right', 'queried_state': 'supported', 'entities': {'agent': 'Mia', 'target_object': 'uniform plank', 'objects': ['tan block', 'gray block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 6w / 6w. Matched `target_polarity` twin of `G05a`, querying which end stays supported on identical contexts.',
)
add_case(
    pair_id='G06a', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "A brick rests flat on the box, touching the side of the step. Sam removes the box.",
        "A brick rests flat on the step, touching the side of the box. Sam removes the box.",
    ],
    targets=[
        'The brick drops down.',
        'The brick stays put.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'side_contact_distractor': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'target_object': 'brick', 'removed_object': 'box', 'fixed_surface': 'step', 'objects': ['box', 'step']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'side_contact_distractor': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'target_object': 'brick', 'removed_object': 'box', 'fixed_surface': 'step', 'objects': ['box', 'step']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. The box and step swap roles. Only the support underneath holds the brick up. Paired with `G06d` and `G06f`.',
)
add_case(
    pair_id='G06b', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_reverse',
    contexts=[
        "A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.",
        "A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.",
    ],
    targets=[
        'The oak block was removed.',
        'The slate block was removed.',
    ],
    evidence=[
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'oak block', 'target_dropped': True, 'queried_role': 'removed', 'queried_object': 'oak block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'slate block', 'target_dropped': True, 'queried_role': 'removed', 'queried_object': 'oak block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Reverse diagnostic; exact word-bag swap (`oak` ↔ `slate`) in contexts with single-entity swap targets; paired with `G06c`, `G06e`, and `G06h`.',
)
add_case(
    pair_id='G06c', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_reverse',
    contexts=[
        "Touching the slate block's smooth side, a kettle sits unattached on the oak block. Removing one block drops the kettle.",
        "Touching the oak block's smooth side, a kettle sits unattached on the slate block. Removing one block drops the kettle.",
    ],
    targets=[
        'The oak block was removed.',
        'The slate block was removed.',
    ],
    evidence=[
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'oak block', 'target_dropped': True, 'queried_role': 'removed', 'queried_object': 'oak block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'slate block', 'target_dropped': True, 'queried_role': 'removed', 'queried_object': 'oak block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched `clause_order` twin of `G06b`, placing side contact first with identical word bag and targets.',
)
add_case(
    pair_id='G06d', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "A brick rests flat on the box, touching the side of the step. Sam removes the box.",
        "A brick rests flat on the step, touching the side of the box. Sam removes the box.",
    ],
    targets=[
        'The brick drops down.',
        'The brick does not drop.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'side_contact_distractor': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'target_object': 'brick', 'removed_object': 'box', 'fixed_surface': 'step', 'objects': ['box', 'step']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'side_contact_distractor': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'target_object': 'brick', 'removed_object': 'box', 'fixed_surface': 'step', 'objects': ['box', 'step']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='17w / 17w; 4w / 5w. Matched `target_negation` twin of `G06a` (`does not drop` vs. `stays put`), holding contexts fixed.',
)
add_case(
    pair_id='G06e', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_reverse',
    contexts=[
        "A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.",
        "A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.",
    ],
    targets=[
        'The oak block was removed while the slate block stayed.',
        'The slate block was removed while the oak block stayed.',
    ],
    evidence=[
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'oak block', 'target_dropped': True, 'queried_role': 'removed', 'queried_object': 'oak block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'slate block', 'target_dropped': True, 'queried_role': 'removed', 'queried_object': 'oak block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    source_pair_id='G06b',
    review_note='20w / 20w; 10w / 10w. Matched 2-entity exact-word-bag target swap twin of `G06b` (`oak` ↔ `slate`), holding contexts fixed.',
)
add_case(
    pair_id='G06f', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "A brick rests flat on the box, touching the side of the step. Sam pulls the box clear.",
        "A brick rests flat on the step, touching the side of the box. Sam pulls the box clear.",
    ],
    targets=[
        'The brick drops down.',
        'The brick stays put.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'side_contact_distractor': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'target_object': 'brick', 'removed_object': 'box', 'fixed_surface': 'step', 'objects': ['box', 'step']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'side_contact_distractor': True, 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'target_object': 'brick', 'removed_object': 'box', 'fixed_surface': 'step', 'objects': ['box', 'step']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 18w; 4w / 4w. Matched `context_synonym` twin of `G06a`. Sam pulls the box clear in both cases. Only its role changes.',
)
add_case(
    pair_id='G06g', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_reverse',
    contexts=[
        "A pot rests on the stool or crate, touching the other's side. Removing the stool drops the pot.",
        "A pot rests on the stool or crate, touching the other's side. Removing the stool does not drop the pot.",
    ],
    targets=[
        'The pot rested on the stool.',
        'The pot rested on the crate.',
    ],
    evidence=[
        {'unattached': True, 'candidates': ['stool', 'crate'], 'removed_object': 'stool', 'target_dropped': True, 'queried_role': 'supporter', 'queried_object': 'stool', 'entities': {'target_object': 'pot', 'objects': ['stool', 'crate']}},
        {'unattached': True, 'candidates': ['stool', 'crate'], 'removed_object': 'stool', 'target_dropped': False, 'queried_role': 'supporter', 'queried_object': 'stool', 'entities': {'target_object': 'pot', 'objects': ['stool', 'crate']}},
    ],
    context_diff='negation', target_diff='variable swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 20w; 6w / 6w. Reverse diagnostic with explicit context negation (`drops` ↔ `does not drop`) on a distinct competing-contact kitchen scene.',
)
add_case(
    pair_id='G06h', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_reverse',
    contexts=[
        "A kettle sits unattached on the oak block, touching the slate block's smooth side. Removing one block drops the kettle.",
        "A kettle sits unattached on the slate block, touching the oak block's smooth side. Removing one block drops the kettle.",
    ],
    targets=[
        'The slate block was left behind.',
        'The oak block was left behind.',
    ],
    evidence=[
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'oak block', 'target_dropped': True, 'queried_role': 'left_behind', 'queried_object': 'slate block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
        {'unattached': True, 'candidates': ['oak block', 'slate block'], 'known_supporter': 'slate block', 'target_dropped': True, 'queried_role': 'left_behind', 'queried_object': 'slate block', 'entities': {'target_object': 'kettle', 'objects': ['oak block', 'slate block']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 6w / 6w. Matched `target_polarity` twin of `G06b`, querying which block remained in place on identical contexts.',
)
add_case(
    pair_id='G07a', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        'A uniform board spans two stools, clearing a short box below. Dan removes one stool.',
        'A uniform board spans two stools, clearing a short box below. Dan removes the short box.',
    ],
    targets=[
        'The board drops down.',
        'The board stays level.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': True, 'underneath_air_gap_object': 'short box', 'queried_outcome': 'drops', 'entities': {'agent': 'Dan', 'target_object': 'uniform board', 'supporter': 'stools', 'distractor': 'short box'}},
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': False, 'underneath_air_gap_object': 'short box', 'queried_outcome': 'drops', 'entities': {'agent': 'Dan', 'target_object': 'uniform board', 'supporter': 'stools', 'distractor': 'short box'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 16w; 4w / 4w. Crosses `"below"` against actual load-bearing contact (`clearing` establishes an air gap above the short box); active baseline paired with `G07c` and `G07d`.',
)
add_case(
    pair_id='G07b', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        'Clearing the pine crate below, a metal shelf bridges a bench and the oak crate. Mia removes the oak crate.',
        'Clearing the oak crate below, a metal shelf bridges a bench and the pine crate. Mia removes the oak crate.',
    ],
    targets=[
        'The shelf drops down.',
        'The shelf stays level.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': True, 'underneath_air_gap_object': 'pine crate', 'queried_outcome': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'metal shelf', 'supporter': 'oak crate', 'distractor': 'pine crate', 'objects': ['oak crate', 'pine crate']}},
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': False, 'underneath_air_gap_object': 'oak crate', 'queried_outcome': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'metal shelf', 'supporter': 'oak crate', 'distractor': 'pine crate', 'objects': ['oak crate', 'pine crate']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Exact word-bag swap (`oak` ↔ `pine`); distractor-first baseline clause order crossing `"below"` against load-bearing support in a workshop scene; paired with `G07e`.',
)
add_case(
    pair_id='G07c', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        'A uniform board spans two stools, clearing a short box below. One stool is removed by Dan.',
        'A uniform board spans two stools, clearing a short box below. The short box is removed by Dan.',
    ],
    targets=[
        'The board drops down.',
        'The board stays level.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': True, 'underneath_air_gap_object': 'short box', 'queried_outcome': 'drops', 'entities': {'agent': 'Dan', 'target_object': 'uniform board', 'supporter': 'stools', 'distractor': 'short box'}},
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': False, 'underneath_air_gap_object': 'short box', 'queried_outcome': 'drops', 'entities': {'agent': 'Dan', 'target_object': 'uniform board', 'supporter': 'stools', 'distractor': 'short box'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 18w; 4w / 4w. Matched passive-voice twin of `G07a`, holding targets fixed.',
)
add_case(
    pair_id='G07d', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        'A uniform board spans two stools, with a gap above a short box. Dan removes one stool.',
        'A uniform board spans two stools, with a gap above a short box. Dan removes the short box.',
    ],
    targets=[
        'The board drops down.',
        'The board stays level.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': True, 'underneath_air_gap_object': 'short box', 'queried_outcome': 'drops', 'entities': {'agent': 'Dan', 'target_object': 'uniform board', 'supporter': 'stools', 'distractor': 'short box'}},
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': False, 'underneath_air_gap_object': 'short box', 'queried_outcome': 'drops', 'entities': {'agent': 'Dan', 'target_object': 'uniform board', 'supporter': 'stools', 'distractor': 'short box'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 18w; 4w / 4w. Matched `synonym_predicate` twin of `G07a` isolating explicit `with a gap above` vs. `clearing ... below`.',
)
add_case(
    pair_id='G07e', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        'Clearing the pine crate below, a metal shelf bridges a bench and the oak crate. Mia removes the oak crate.',
        'Clearing the oak crate below, a metal shelf bridges a bench and the pine crate. Mia removes the oak crate.',
    ],
    targets=[
        'The shelf tips downward.',
        'The shelf remains level.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': True, 'underneath_air_gap_object': 'pine crate', 'queried_outcome': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'metal shelf', 'supporter': 'oak crate', 'distractor': 'pine crate', 'objects': ['oak crate', 'pine crate']}},
        {'unattached': True, 'support_type': 'bridge_end', 'support_removed': False, 'underneath_air_gap_object': 'oak crate', 'queried_outcome': 'drops', 'entities': {'agent': 'Mia', 'target_object': 'metal shelf', 'supporter': 'oak crate', 'distractor': 'pine crate', 'objects': ['oak crate', 'pine crate']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Matched `target_synonym` twin of `G07b` (`tips downward` / `remains level` vs. `drops down` / `stays level`), holding contexts fixed.',
)
add_case(
    pair_id='G08a', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "Eva sets a vase on the heavy olive box, touching the light gold box's side. She removes the olive box.",
        "Eva sets a vase on the heavy gold box, touching the light olive box's side. She removes the olive box.",
    ],
    targets=[
        'The vase drops down.',
        'The vase stays put.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'supporter_weight': 'heavy', 'distractor_weight': 'light', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'supporter_weight': 'heavy', 'distractor_weight': 'light', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Aligned half of matched competing-cue pair (the heavier box is the actual supporter; weight-neutral `olive`/`gold` colors keep both aligned and conflicting geometries valid); paired with `G08b` and `G08c`.',
)
add_case(
    pair_id='G08b', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "Eva sets a vase on the light olive box, touching the heavy gold box's side. She removes the olive box.",
        "Eva sets a vase on the light gold box, touching the heavy olive box's side. She removes the olive box.",
    ],
    targets=[
        'The vase drops down.',
        'The vase stays put.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'supporter_weight': 'light', 'distractor_weight': 'heavy', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'supporter_weight': 'light', 'distractor_weight': 'heavy', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Conflicting twin of `G08a`: flips only `heavy` ↔ `light` across the identical word bag and targets.',
)
add_case(
    pair_id='G08c', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "Eva sets a vase on the heavy olive box, touching the light gold box's side. She removes the olive box.",
        "Eva sets a vase on the heavy gold box, touching the light olive box's side. She removes the olive box.",
    ],
    targets=[
        'The vase tumbles down.',
        'The vase remains steady.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'supporter_weight': 'heavy', 'distractor_weight': 'light', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'supporter_weight': 'heavy', 'distractor_weight': 'light', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Matched `target_synonym` twin of `G08a` (`tumbles down` / `remains steady` vs. `drops down` / `stays put`), holding contexts fixed.',
)
add_case(
    pair_id='G08d', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "Eva sets a vase, touching the light gold box's side, on the heavy olive box. She removes the olive box.",
        "Eva sets a vase, touching the light olive box's side, on the heavy gold box. She removes the olive box.",
    ],
    targets=[
        'The vase drops down.',
        'The vase stays put.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'supporter_weight': 'heavy', 'distractor_weight': 'light', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'supporter_weight': 'heavy', 'distractor_weight': 'light', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. The side contact comes first. The heavy box supports the vase as in `G08a`. Eva removes the olive box in both contexts.',
)
add_case(
    pair_id='G08e', family='gravity_support', skill_id='contact_vs_support_dissociation', rule='support_geometry_release',
    contexts=[
        "Eva sets a vase, touching the heavy gold box's side, on the light olive box. She removes the olive box.",
        "Eva sets a vase, touching the heavy olive box's side, on the light gold box. She removes the olive box.",
    ],
    targets=[
        'The vase drops down.',
        'The vase stays put.',
    ],
    evidence=[
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': True, 'supporter_weight': 'light', 'distractor_weight': 'heavy', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
        {'unattached': True, 'support_type': 'underneath_contact', 'support_removed': False, 'supporter_weight': 'light', 'distractor_weight': 'heavy', 'queried_outcome': 'drops', 'entities': {'agent': 'Eva', 'target_object': 'vase', 'supporter': 'olive box', 'distractor': 'gold box', 'objects': ['olive box', 'gold box']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. The side contact comes first. The light box supports the vase as in `G08b`. Only heavy and light trade places relative to `G08d`.',
)
add_case(
    pair_id='A01a', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'On a table, the red and blue craft tiles are firmly glued edge to edge. Mia lifts the red tile.',
        'On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.',
    ],
    targets=[
        'The blue tile rises too.',
        'The blue tile stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['blue tile'], 'touching_only_objects': [], 'queried_object': 'blue tile', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'blue tile', 'anchor': 'red tile', 'fastener': 'glue', 'objects': ['red tile', 'blue tile']}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['blue tile'], 'queried_object': 'blue tile', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'blue tile', 'anchor': 'red tile', 'fastener': 'glue', 'objects': ['red tile', 'blue tile']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 19w; 5w / 5w. `edge to edge` prevents vertical stacking; vertical lift prevents horizontal pushing; paired with `A01d` and `A01h`.',
)
add_case(
    pair_id='A01b', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A poster and a chart lie flat, taped together along one edge. Sam drags the poster away.',
        'A poster and a chart lie flat, merely touching along one edge. Sam drags the poster away.',
    ],
    targets=[
        'The chart slides along.',
        'The chart stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['chart'], 'touching_only_objects': [], 'queried_object': 'chart', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'chart', 'anchor': 'poster', 'fastener': 'tape', 'objects': ['poster', 'chart']}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['chart'], 'queried_object': 'chart', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'chart', 'anchor': 'poster', 'fastener': 'tape', 'objects': ['poster', 'chart']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Tape joins the poster to the chart in the first context. See `A01g` for the passive version.',
)
add_case(
    pair_id='A01c', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_reverse',
    contexts=[
        'When Sam picks up one of two adjacent boxes, the other box rises with it.',
        'When Sam picks up one of two adjacent boxes, the other box stays on the floor.',
    ],
    targets=[
        'The two boxes are joined together.',
        'The two boxes are separate.',
    ],
    evidence=[
        {'driver_moved': True, 'object_followed': True, 'queried_state': 'attached', 'entities': {'agent': 'Sam', 'objects': ['box A', 'box B']}},
        {'driver_moved': True, 'object_followed': False, 'queried_state': 'attached', 'entities': {'agent': 'Sam', 'objects': ['box A', 'box B']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='15w / 16w; 6w / 5w. Reverse diagnostic; `When`-clause syntax; `adjacent` + `on the floor` rules out stacking.',
)
add_case(
    pair_id='A01d', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'On a table, the red and blue craft tiles are firmly bonded edge to edge. Mia lifts the red tile.',
        'On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.',
    ],
    targets=[
        'The blue tile rises too.',
        'The blue tile stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['blue tile'], 'touching_only_objects': [], 'queried_object': 'blue tile', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'blue tile', 'anchor': 'red tile', 'fastener': 'glue', 'objects': ['red tile', 'blue tile']}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['blue tile'], 'queried_object': 'blue tile', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'blue tile', 'anchor': 'red tile', 'fastener': 'glue', 'objects': ['red tile', 'blue tile']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 19w; 5w / 5w. Matched `synonym_predicate` twin of `A01a` isolating `bonded` vs. `glued`.',
)
add_case(
    pair_id='A01e', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_reverse',
    contexts=[
        'When Sam picks up one of two adjacent boxes, the other box rises with it.',
        'When Sam picks up one of two adjacent boxes, the other box does not rise.',
    ],
    targets=[
        'The two boxes are joined together.',
        'The two boxes are separate.',
    ],
    evidence=[
        {'driver_moved': True, 'object_followed': True, 'queried_state': 'attached', 'entities': {'agent': 'Sam', 'objects': ['box A', 'box B']}},
        {'driver_moved': True, 'object_followed': False, 'queried_state': 'attached', 'entities': {'agent': 'Sam', 'objects': ['box A', 'box B']}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 6w / 5w. Reverse diagnostic with explicit context negation (`rises with it` ↔ `does not rise`) and affirmative targets.',
)
add_case(
    pair_id='A01f', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        "The oak card is taped to a mat's edge; the pine card touches its other edge. Mia lifts the mat.",
        "The pine card is taped to a mat's edge; the oak card touches its other edge. Mia lifts the mat.",
    ],
    targets=[
        'The oak card rises while the pine card stays down.',
        'The pine card rises while the oak card stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['oak card'], 'touching_only_objects': ['pine card'], 'queried_object': 'oak card', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'mat', 'fastener': 'tape', 'objects': ['oak card', 'pine card']}},
        {'driver_moved': True, 'attached_objects': ['pine card'], 'touching_only_objects': ['oak card'], 'queried_object': 'oak card', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'mat', 'fastener': 'tape', 'objects': ['oak card', 'pine card']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 10w / 10w. Exact word-bag swap (`oak` ↔ `pine`) in both contexts and 2-entity targets; closes the context word-bag gap in `surface_bond_vs_touch`.',
)
add_case(
    pair_id='A01g', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A poster and a chart lie flat, taped together along one edge. The poster is dragged away by Sam.',
        'A poster and a chart lie flat, merely touching along one edge. The poster is dragged away by Sam.',
    ],
    targets=[
        'The chart slides along.',
        'The chart stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['chart'], 'touching_only_objects': [], 'queried_object': 'chart', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'chart', 'anchor': 'poster', 'fastener': 'tape', 'objects': ['poster', 'chart']}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['chart'], 'queried_object': 'chart', 'queried_outcome': 'moves', 'entities': {'agent': 'Sam', 'target_object': 'chart', 'anchor': 'poster', 'fastener': 'tape', 'objects': ['poster', 'chart']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='19w / 19w; 4w / 4w. Passive version of `A01b` with the same targets.',
)
add_case(
    pair_id='A01h', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'On a table, the red and blue craft tiles are firmly glued edge to edge. Mia lifts the red tile.',
        'On a table, the red and blue craft tiles merely touch edge to edge. Mia lifts the red tile.',
    ],
    targets=[
        'The blue tile lifts off too.',
        'The blue tile stays on the table.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['blue tile'], 'touching_only_objects': [], 'queried_object': 'blue tile', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'blue tile', 'anchor': 'red tile', 'fastener': 'glue', 'objects': ['red tile', 'blue tile']}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['blue tile'], 'queried_object': 'blue tile', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'blue tile', 'anchor': 'red tile', 'fastener': 'glue', 'objects': ['red tile', 'blue tile']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 19w; 6w / 7w. Matched `target_synonym` twin of `A01a` (`lifts off too` / `stays on the table` vs. `rises too` / `stays down`), holding contexts fixed.',
)
add_case(
    pair_id='A02a', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The note is clipped to the folder. Dan picks up the folder.',
        'The note sits unclipped beside the folder. Dan picks up the folder.',
    ],
    targets=[
        'The note rises too.',
        'The note stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['note'], 'touching_only_objects': [], 'queried_object': 'note', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'target_object': 'note', 'anchor': 'folder', 'fastener': 'clip'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['note'], 'queried_object': 'note', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'target_object': 'note', 'anchor': 'folder', 'fastener': 'clip'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='12w / 12w; 4w / 4w. Ultra-short 1-on-1 contrast; `beside` rules out resting on top of the folder; active baseline paired with `A02c`.',
)
add_case(
    pair_id='A02b', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The receipt is stapled to the envelope. Ana carries the envelope away.',
        'The receipt lies unstapled beside the envelope. Ana carries the envelope away.',
    ],
    targets=[
        'The receipt comes along.',
        'The receipt stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['receipt'], 'touching_only_objects': [], 'queried_object': 'receipt', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'receipt', 'anchor': 'envelope', 'fastener': 'staple'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['receipt'], 'queried_object': 'receipt', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'receipt', 'anchor': 'envelope', 'fastener': 'staple'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='12w / 12w; 4w / 4w. Everyday paper fastening (`stapled` vs. `unstapled`) + carrying action; affirmative-target baseline paired with `A02d`.',
)
add_case(
    pair_id='A02c', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The note is clipped to the folder. The folder is picked up by Dan.',
        'The note sits unclipped beside the folder. The folder is picked up by Dan.',
    ],
    targets=[
        'The note rises too.',
        'The note stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['note'], 'touching_only_objects': [], 'queried_object': 'note', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'target_object': 'note', 'anchor': 'folder', 'fastener': 'clip'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['note'], 'queried_object': 'note', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'target_object': 'note', 'anchor': 'folder', 'fastener': 'clip'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. Matched passive-voice twin of `A02a`, holding targets fixed.',
)
add_case(
    pair_id='A02d', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The receipt is stapled to the envelope. Ana carries the envelope away.',
        'The receipt lies unstapled beside the envelope. Ana carries the envelope away.',
    ],
    targets=[
        'The receipt comes along.',
        'The receipt does not come along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['receipt'], 'touching_only_objects': [], 'queried_object': 'receipt', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'receipt', 'anchor': 'envelope', 'fastener': 'staple'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['receipt'], 'queried_object': 'receipt', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'target_object': 'receipt', 'anchor': 'envelope', 'fastener': 'staple'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='12w / 12w; 4w / 6w. Matched `target_negation` twin of `A02b` (`does not come along` vs. `stays behind`), holding contexts fixed.',
)
add_case(
    pair_id='A02e', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The yellow ticket lies unclipped beside the binder; the green ticket is clipped to the binder. Dan lifts the binder.',
        'The green ticket lies unclipped beside the binder; the yellow ticket is clipped to the binder. Dan lifts the binder.',
    ],
    targets=[
        'The green ticket rises while the yellow ticket stays down.',
        'The yellow ticket rises while the green ticket stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['green ticket'], 'touching_only_objects': ['yellow ticket'], 'queried_object': 'green ticket', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'binder', 'fastener': 'clip', 'objects': ['green ticket', 'yellow ticket']}},
        {'driver_moved': True, 'attached_objects': ['yellow ticket'], 'touching_only_objects': ['green ticket'], 'queried_object': 'green ticket', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'binder', 'fastener': 'clip', 'objects': ['green ticket', 'yellow ticket']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 10w / 10w. Exact word-bag swap (`green` ↔ `yellow`) in both contexts and 2-entity targets; distractor-first baseline order closing the word-bag gap in `clip_staple_vs_separate`.',
)
add_case(
    pair_id='A02f', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The tan tag lies beside the suitcase; the navy tag is buckled to its handle. Cora wheels the suitcase away.',
        'The navy tag lies beside the suitcase; the tan tag is buckled to its handle. Cora wheels the suitcase away.',
    ],
    targets=[
        'The navy tag travels along while the tan tag is left behind.',
        'The tan tag travels along while the navy tag is left behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['navy tag'], 'touching_only_objects': ['tan tag'], 'queried_object': 'navy tag', 'queried_outcome': 'moves', 'entities': {'agent': 'Cora', 'anchor': 'suitcase', 'fastener': 'buckle', 'objects': ['navy tag', 'tan tag']}},
        {'driver_moved': True, 'attached_objects': ['tan tag'], 'touching_only_objects': ['navy tag'], 'queried_object': 'navy tag', 'queried_outcome': 'moves', 'entities': {'agent': 'Cora', 'anchor': 'suitcase', 'fastener': 'buckle', 'objects': ['navy tag', 'tan tag']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 12w / 12w. Exact word-bag swap (`tan` ↔ `navy`) in both contexts and 2-entity targets; fresh everyday fastener (`buckled`), action (`wheels`), and outcomes (`travels along` / `is left behind`); present-tense baseline paired with `A02g`.',
)
add_case(
    pair_id='A02g', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The tan tag lay beside the suitcase; the navy tag was buckled to its handle. Cora wheeled the suitcase away.',
        'The navy tag lay beside the suitcase; the tan tag was buckled to its handle. Cora wheeled the suitcase away.',
    ],
    targets=[
        'The navy tag traveled along while the tan tag was left behind.',
        'The tan tag traveled along while the navy tag was left behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['navy tag'], 'touching_only_objects': ['tan tag'], 'queried_object': 'navy tag', 'queried_outcome': 'moves', 'entities': {'agent': 'Cora', 'anchor': 'suitcase', 'fastener': 'buckle', 'objects': ['navy tag', 'tan tag']}},
        {'driver_moved': True, 'attached_objects': ['tan tag'], 'touching_only_objects': ['navy tag'], 'queried_object': 'navy tag', 'queried_outcome': 'moves', 'entities': {'agent': 'Cora', 'anchor': 'suitcase', 'fastener': 'buckle', 'objects': ['navy tag', 'tan tag']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 12w / 12w. Matched past-tense narrative twin of `A02f`, preserving exact word-bag swaps in contexts and 2-entity targets.',
)
add_case(
    pair_id='A03a', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A tow bar hitches the trailer behind the bike. Eva rides the bike forward.',
        'The trailer stands unhitched right behind the bike. Eva rides the bike forward.',
    ],
    targets=[
        'The trailer rolls forward.',
        'The trailer stays still.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['trailer'], 'touching_only_objects': [], 'queried_object': 'trailer', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'target_object': 'trailer', 'anchor': 'bike', 'fastener': 'tow bar'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['trailer'], 'queried_object': 'trailer', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'target_object': 'trailer', 'anchor': 'bike', 'fastener': 'tow bar'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 13w; 4w / 4w. Rigid zero-slack connector (`tow bar`); wheeled trailer avoids floor-friction ambiguity; paired with `A03d`.',
)
add_case(
    pair_id='A03b', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.',
        'The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.',
    ],
    targets=[
        'The boxcar rolls along.',
        'The caboose rolls along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['boxcar'], 'touching_only_objects': ['caboose'], 'queried_object': 'boxcar', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'anchor': 'engine', 'fastener': 'coupler', 'objects': ['boxcar', 'caboose']}},
        {'driver_moved': True, 'attached_objects': ['caboose'], 'touching_only_objects': ['boxcar'], 'queried_object': 'boxcar', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'anchor': 'engine', 'fastener': 'coupler', 'objects': ['boxcar', 'caboose']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Exact word-bag entity swap in contexts (`boxcar` ↔ `caboose`); distractor-first baseline clause order; paired with `A03c` and `A03f`.',
)
add_case(
    pair_id='A03c', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.',
        'The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.',
    ],
    targets=[
        'The boxcar rolls along.',
        'The boxcar stays still.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['boxcar'], 'touching_only_objects': ['caboose'], 'queried_object': 'boxcar', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'anchor': 'engine', 'fastener': 'coupler', 'objects': ['boxcar', 'caboose']}},
        {'driver_moved': True, 'attached_objects': ['caboose'], 'touching_only_objects': ['boxcar'], 'queried_object': 'boxcar', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'anchor': 'engine', 'fastener': 'coupler', 'objects': ['boxcar', 'caboose']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='A03b',
    review_note='16w / 16w; 4w / 4w. Matched `(ctx_wordbag, tgt_concept)` twin of `A03b`, holding `boxcar` fixed and flipping its physical outcome.',
)
add_case(
    pair_id='A03d', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A tow bar hitches the trailer behind the bike. Eva rides the bike forward.',
        'The trailer stands unhitched right behind the bike. Eva rides the bike forward.',
    ],
    targets=[
        'The trailer follows along.',
        'The trailer remains stationary.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['trailer'], 'touching_only_objects': [], 'queried_object': 'trailer', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'target_object': 'trailer', 'anchor': 'bike', 'fastener': 'tow bar'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['trailer'], 'queried_object': 'trailer', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'target_object': 'trailer', 'anchor': 'bike', 'fastener': 'tow bar'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 13w; 4w / 4w. Matched `target_synonym` twin of `A03a` (`follows along` / `remains stationary` vs. `rolls forward` / `stays still`), holding contexts fixed.',
)
add_case(
    pair_id='A03e', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A wagon stands behind a tractor with its tow bar latched on. Ben drives the tractor forward.',
        'A wagon stands behind a tractor with its tow bar not latched on. Ben drives the tractor forward.',
    ],
    targets=[
        'The wagon rolls forward.',
        'The wagon stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['wagon'], 'touching_only_objects': [], 'queried_object': 'wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'target_object': 'wagon', 'anchor': 'tractor', 'fastener': 'tow bar'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['wagon'], 'queried_object': 'wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'target_object': 'wagon', 'anchor': 'tractor', 'fastener': 'tow bar'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='negation',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 18w; 4w / 4w. Explicit 1-word context negation (`latched on` ↔ `not latched on`) on a distinct farm-tractor scene.',
)
add_case(
    pair_id='A03f', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'The caboose sits apart; a coupler joins the engine and boxcar. Leo rolls the engine forward.',
        'The boxcar sits apart; a coupler joins the engine and caboose. Leo rolls the engine forward.',
    ],
    targets=[
        'The caboose stays still.',
        'The boxcar stays still.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['boxcar'], 'touching_only_objects': ['caboose'], 'queried_object': 'caboose', 'queried_outcome': 'stays', 'entities': {'agent': 'Leo', 'anchor': 'engine', 'fastener': 'coupler', 'objects': ['boxcar', 'caboose']}},
        {'driver_moved': True, 'attached_objects': ['caboose'], 'touching_only_objects': ['boxcar'], 'queried_object': 'caboose', 'queried_outcome': 'stays', 'entities': {'agent': 'Leo', 'anchor': 'engine', 'fastener': 'coupler', 'objects': ['boxcar', 'caboose']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Matched `target_polarity` twin of `A03b`, querying which car stays behind on identical contexts.',
)
add_case(
    pair_id='A04a', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A tight rope links the rowboat behind the motorboat. Mia steers the motorboat forward.',
        'An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.',
    ],
    targets=[
        'The rowboat moves forward.',
        'The rowboat stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['rowboat'], 'touching_only_objects': [], 'queried_object': 'rowboat', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'rowboat', 'anchor': 'motorboat', 'fastener': 'rope'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['rowboat'], 'queried_object': 'rowboat', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'rowboat', 'anchor': 'motorboat', 'fastener': 'rope'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. High-frequency `tight rope` baseline paired with `A04b` and `A04e`; `stays behind` avoids wake-bobbing ambiguity.',
)
add_case(
    pair_id='A04b', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A taut rope links the rowboat behind the motorboat. Mia steers the motorboat forward.',
        'An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.',
    ],
    targets=[
        'The rowboat moves forward.',
        'The rowboat stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['rowboat'], 'touching_only_objects': [], 'queried_object': 'rowboat', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'rowboat', 'anchor': 'motorboat', 'fastener': 'rope'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['rowboat'], 'queried_object': 'rowboat', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'rowboat', 'anchor': 'motorboat', 'fastener': 'rope'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. Matched `synonym_predicate` twin of `A04a` isolating the single predicate `taut` vs. `tight`.',
)
add_case(
    pair_id='A04c', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        "The cobalt sled sits apart; a tight strap links the amber sled to Ben's pack. Ben skis forward.",
        "The amber sled sits apart; a tight strap links the cobalt sled to Ben's pack. Ben skis forward.",
    ],
    targets=[
        'The amber sled slides along.',
        'The cobalt sled slides along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['amber sled'], 'touching_only_objects': ['cobalt sled'], 'queried_object': 'amber sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'anchor': "Ben's pack", 'fastener': 'strap', 'objects': ['amber sled', 'cobalt sled']}},
        {'driver_moved': True, 'attached_objects': ['cobalt sled'], 'touching_only_objects': ['amber sled'], 'queried_object': 'amber sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'anchor': "Ben's pack", 'fastener': 'strap', 'objects': ['amber sled', 'cobalt sled']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 5w / 5w. Exact word-bag swap (`amber` ↔ `cobalt`) in both contexts and targets; distractor-first baseline clause order in an outdoor winter scene; paired with `A04d`.',
)
add_case(
    pair_id='A04d', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        "The cobalt sled sits apart; a tight strap tethers the amber sled to Ben's pack. Ben skis forward.",
        "The amber sled sits apart; a tight strap tethers the cobalt sled to Ben's pack. Ben skis forward.",
    ],
    targets=[
        'The amber sled slides along.',
        'The cobalt sled slides along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['amber sled'], 'touching_only_objects': ['cobalt sled'], 'queried_object': 'amber sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'anchor': "Ben's pack", 'fastener': 'strap', 'objects': ['amber sled', 'cobalt sled']}},
        {'driver_moved': True, 'attached_objects': ['cobalt sled'], 'touching_only_objects': ['amber sled'], 'queried_object': 'amber sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Ben', 'anchor': "Ben's pack", 'fastener': 'strap', 'objects': ['amber sled', 'cobalt sled']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 5w / 5w. Matched `context_synonym` twin of `A04c` isolating `tethers` vs. `links`, holding targets fixed.',
)
add_case(
    pair_id='A04e', family='attachment_and_contact', skill_id='direct_attachment_vs_contact', rule='attached_motion_coupling',
    contexts=[
        'A tight rope links the rowboat behind the motorboat. Mia steers the motorboat forward.',
        'An untied rope floats between the rowboat and motorboat. Mia steers the motorboat forward.',
    ],
    targets=[
        'The rowboat moves forward.',
        'The rowboat does not move.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['rowboat'], 'touching_only_objects': [], 'queried_object': 'rowboat', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'rowboat', 'anchor': 'motorboat', 'fastener': 'rope'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['rowboat'], 'queried_object': 'rowboat', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'target_object': 'rowboat', 'anchor': 'motorboat', 'fastener': 'rope'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='14w / 14w; 4w / 5w. Matched `target_negation` twin of `A04a` (`does not move` vs. `stays behind`), holding contexts fixed.',
)
add_case(
    pair_id='A05a', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Ana turns a craft board upside down; the button is glued on, the bead unglued.',
        'Ana turns a craft board upside down; the bead is glued on, the button unglued.',
    ],
    targets=[
        'The bead falls off.',
        'The button falls off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['button'], 'unfastened_objects': ['bead'], 'queried_object': 'bead', 'queried_outcome': 'falls', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'fastener': 'glue', 'objects': ['button', 'bead']}},
        {'gravity_unopposed': True, 'fastened_objects': ['bead'], 'unfastened_objects': ['button'], 'queried_object': 'bead', 'queried_outcome': 'falls', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'fastener': 'glue', 'objects': ['button', 'bead']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='15w / 15w; 4w / 4w. Exact word-bag entity swap in contexts; action-first syntax; paired with `A05f` and `A05g`.',
)
add_case(
    pair_id='A05b', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A photo is taped to a cutting board. Ben lifts the board and turns it face down.',
        'A photo rests untaped on a cutting board. Ben lifts the board and turns it face down.',
    ],
    targets=[
        'The photo stays on.',
        'The photo falls off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['photo'], 'unfastened_objects': [], 'queried_object': 'photo', 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'photo', 'anchor': 'cutting board', 'fastener': 'tape'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['photo'], 'queried_object': 'photo', 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'photo', 'anchor': 'cutting board', 'fastener': 'tape'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Everyday `taped` vs. `untaped` contrast; `lifts the board` guarantees midair inversion so the untaped photo falls off; affirmative-target baseline paired with `A05e`.',
)
add_case(
    pair_id='A05c', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity_reverse',
    contexts=[
        'When Ana flips the craft board over, the button stays on and the bead drops off.',
        'When Ana flips the craft board over, the bead stays on and the button drops off.',
    ],
    targets=[
        'The button is attached to the board.',
        'The bead is attached to the board.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'stayed_object': 'button', 'dropped_object': 'bead', 'queried_fastened': 'button', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'objects': ['button', 'bead']}},
        {'gravity_unopposed': True, 'stayed_object': 'bead', 'dropped_object': 'button', 'queried_fastened': 'button', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'objects': ['button', 'bead']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='16w / 16w; 7w / 7w. Reverse diagnostic; exact word-bag swap in both contexts and targets.',
)
add_case(
    pair_id='A05d', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A photo lies on a cutting board and is taped down. Ben lifts and flips the board.',
        'A photo lies on a cutting board and is not taped down. Ben lifts and flips the board.',
    ],
    targets=[
        'The photo stays on.',
        'The photo falls off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['photo'], 'unfastened_objects': [], 'queried_object': 'photo', 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'photo', 'anchor': 'cutting board', 'fastener': 'tape'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['photo'], 'queried_object': 'photo', 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'photo', 'anchor': 'cutting board', 'fastener': 'tape'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='negation',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 18w; 4w / 4w. Explicit 1-word context negation (`is taped down` ↔ `is not taped down`) with affirmative targets.',
)
add_case(
    pair_id='A05e', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A photo is taped to a cutting board. Ben lifts the board and turns it face down.',
        'A photo rests untaped on a cutting board. Ben lifts the board and turns it face down.',
    ],
    targets=[
        'The photo does not fall off.',
        'The photo falls off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['photo'], 'unfastened_objects': [], 'queried_object': 'photo', 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'photo', 'anchor': 'cutting board', 'fastener': 'tape'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['photo'], 'queried_object': 'photo', 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'target_object': 'photo', 'anchor': 'cutting board', 'fastener': 'tape'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='17w / 17w; 6w / 4w. Matched `target_negation` twin of `A05b` (`does not fall off` vs. `stays on`), holding contexts fixed.',
)
add_case(
    pair_id='A05f', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Ana turns a craft board upside down; the button is glued on, the bead unglued.',
        'Ana turns a craft board upside down; the bead is glued on, the button unglued.',
    ],
    targets=[
        'The bead falls off.',
        'The bead stays on.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['button'], 'unfastened_objects': ['bead'], 'queried_object': 'bead', 'queried_outcome': 'falls', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'fastener': 'glue', 'objects': ['button', 'bead']}},
        {'gravity_unopposed': True, 'fastened_objects': ['bead'], 'unfastened_objects': ['button'], 'queried_object': 'bead', 'queried_outcome': 'falls', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'fastener': 'glue', 'objects': ['button', 'bead']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='A05a',
    review_note='15w / 15w; 4w / 4w. Matched `(ctx_wordbag, tgt_concept)` twin of `A05a`, holding `bead` fixed and flipping its outcome.',
)
add_case(
    pair_id='A05g', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Ana turns a craft board upside down; the button is glued on, the bead unglued.',
        'Ana turns a craft board upside down; the bead is glued on, the button unglued.',
    ],
    targets=[
        'The button stays on while the bead falls off.',
        'The bead stays on while the button falls off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['button'], 'unfastened_objects': ['bead'], 'queried_object': 'bead', 'queried_outcome': 'falls', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'fastener': 'glue', 'objects': ['button', 'bead']}},
        {'gravity_unopposed': True, 'fastened_objects': ['bead'], 'unfastened_objects': ['button'], 'queried_object': 'bead', 'queried_outcome': 'falls', 'entities': {'agent': 'Ana', 'anchor': 'craft board', 'fastener': 'glue', 'objects': ['button', 'bead']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    source_pair_id='A05a',
    review_note='15w / 15w; 9w / 9w. Matched 2-entity exact-word-bag target swap twin of `A05a` (`button` ↔ `bead`), holding contexts fixed.',
)
add_case(
    pair_id='A06a', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Lee tilts a smooth tray steeply; the cup sits unclamped, the bowl clamped down.',
        'Lee tilts a smooth tray steeply; the bowl sits unclamped, the cup clamped down.',
    ],
    targets=[
        'The cup slides off.',
        'The bowl slides off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['bowl'], 'unfastened_objects': ['cup'], 'queried_object': 'cup', 'queried_outcome': 'falls', 'entities': {'agent': 'Lee', 'anchor': 'smooth tray', 'fastener': 'clamp', 'objects': ['cup', 'bowl']}},
        {'gravity_unopposed': True, 'fastened_objects': ['cup'], 'unfastened_objects': ['bowl'], 'queried_object': 'cup', 'queried_outcome': 'falls', 'entities': {'agent': 'Lee', 'anchor': 'smooth tray', 'fastener': 'clamp', 'objects': ['cup', 'bowl']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. Exact word-bag swap in both contexts and targets; unattached-first baseline clause order with unambiguous steep tilt; paired with `A06e`.',
)
add_case(
    pair_id='A06b', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A cooler is strapped tight to a smooth sled. Mia stands the sled on end.',
        'A cooler sits unstrapped on a smooth sled. Mia stands the sled on end.',
    ],
    targets=[
        'The cooler stays put.',
        'The cooler slides off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['cooler'], 'unfastened_objects': [], 'queried_object': 'cooler', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'cooler', 'anchor': 'smooth sled', 'fastener': 'strap'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['cooler'], 'queried_object': 'cooler', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'cooler', 'anchor': 'smooth sled', 'fastener': 'strap'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 14w; 4w / 4w. Everyday `strapped tight` vs. `unstrapped` when standing a smooth sled on end; paired with `A06c`.',
)
add_case(
    pair_id='A06c', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A cooler is strapped tight to a smooth sled. Mia stands the sled on end.',
        'A cooler sits unstrapped on a smooth sled. Mia stands the sled on end.',
    ],
    targets=[
        'The cooler holds its place.',
        'The cooler tumbles off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['cooler'], 'unfastened_objects': [], 'queried_object': 'cooler', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'cooler', 'anchor': 'smooth sled', 'fastener': 'strap'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['cooler'], 'queried_object': 'cooler', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'cooler', 'anchor': 'smooth sled', 'fastener': 'strap'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 14w; 5w / 4w. Matched `target_synonym` twin of `A06b` (`holds its place` / `tumbles off` vs. `stays put` / `slides off`), holding contexts fixed.',
)
add_case(
    pair_id='A06d', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A steel bowl rests on a smooth tray and is clamped down. Leo tilts the tray steeply.',
        'A steel bowl rests on a smooth tray and is not clamped down. Leo tilts the tray steeply.',
    ],
    targets=[
        'The steel bowl stays put.',
        'The steel bowl slides off.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['steel bowl'], 'unfastened_objects': [], 'queried_object': 'steel bowl', 'queried_outcome': 'stays', 'entities': {'agent': 'Leo', 'target_object': 'steel bowl', 'anchor': 'smooth tray', 'fastener': 'clamp'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['steel bowl'], 'queried_object': 'steel bowl', 'queried_outcome': 'stays', 'entities': {'agent': 'Leo', 'target_object': 'steel bowl', 'anchor': 'smooth tray', 'fastener': 'clamp'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='negation',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 18w; 5w / 5w. Explicit 1-word context negation (`is clamped down` ↔ `is not clamped down`) on a distinct kitchen scene.',
)
add_case(
    pair_id='A06e', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Lee tilts a smooth tray steeply; the cup sits unclamped, the bowl clamped down.',
        'Lee tilts a smooth tray steeply; the bowl sits unclamped, the cup clamped down.',
    ],
    targets=[
        'The bowl stays on the tray.',
        'The cup stays on the tray.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['bowl'], 'unfastened_objects': ['cup'], 'queried_object': 'bowl', 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'anchor': 'smooth tray', 'fastener': 'clamp', 'objects': ['cup', 'bowl']}},
        {'gravity_unopposed': True, 'fastened_objects': ['cup'], 'unfastened_objects': ['bowl'], 'queried_object': 'bowl', 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'anchor': 'smooth tray', 'fastener': 'clamp', 'objects': ['cup', 'bowl']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='14w / 14w; 6w / 6w. Matched `target_polarity` twin of `A06a`, querying which item remains on the tray on identical contexts.',
)
add_case(
    pair_id='A07a', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Mia bolts a small lamp under a kitchen cabinet, then takes her hand off the lamp.',
        'Mia presses a small lamp under a kitchen cabinet, then takes her hand off the lamp.',
    ],
    targets=[
        'The lamp stays up.',
        'The lamp drops down.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['lamp'], 'unfastened_objects': [], 'queried_object': 'lamp', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lamp', 'anchor': 'kitchen cabinet', 'fastener': 'bolts'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['lamp'], 'queried_object': 'lamp', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lamp', 'anchor': 'kitchen cabinet', 'fastener': 'bolts'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Explicit active agent and released object (`the lamp`); 1-word contrast (`bolts` vs. `presses`); active baseline paired with `A07c`.',
)
add_case(
    pair_id='A07b', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity_reverse',
    contexts=[
        'Dan releases two spice tins under a high rack. The brass tin stays up; the copper tin drops down.',
        'Dan releases two spice tins under a high rack. The copper tin stays up; the brass tin drops down.',
    ],
    targets=[
        'The brass tin is fastened to the rack.',
        'The copper tin is fastened to the rack.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'stayed_object': 'brass tin', 'dropped_object': 'copper tin', 'queried_fastened': 'brass tin', 'entities': {'agent': 'Dan', 'anchor': 'high rack', 'objects': ['brass tin', 'copper tin']}},
        {'gravity_unopposed': True, 'stayed_object': 'copper tin', 'dropped_object': 'brass tin', 'queried_fastened': 'brass tin', 'entities': {'agent': 'Dan', 'anchor': 'high rack', 'objects': ['brass tin', 'copper tin']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='19w / 19w; 8w / 8w. Reverse diagnostic on underside mounting; exact word-bag swap (`brass` ↔ `copper`) in both contexts and targets.',
)
add_case(
    pair_id='A07c', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A small lamp is bolted under a kitchen cabinet by Mia, then released from her hand.',
        'A small lamp is pressed under a kitchen cabinet by Mia, then released from her hand.',
    ],
    targets=[
        'The lamp stays up.',
        'The lamp drops down.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['lamp'], 'unfastened_objects': [], 'queried_object': 'lamp', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lamp', 'anchor': 'kitchen cabinet', 'fastener': 'bolts'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['lamp'], 'queried_object': 'lamp', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lamp', 'anchor': 'kitchen cabinet', 'fastener': 'bolts'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Matched passive-voice twin of `A07a`, holding targets fixed.',
)
add_case(
    pair_id='A08a', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Eva screws a mirror high on the bathroom wall and takes her hands off it.',
        'Eva holds a mirror high against the bathroom wall and takes her hands off it.',
    ],
    targets=[
        'The mirror stays on the wall.',
        'The mirror falls to the floor.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['mirror'], 'unfastened_objects': [], 'queried_object': 'mirror', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'mirror', 'anchor': 'bathroom wall', 'fastener': 'screws'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['mirror'], 'queried_object': 'mirror', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'mirror', 'anchor': 'bathroom wall', 'fastener': 'screws'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 6w / 6w. Everyday installation scene; `high on/against` rules out floor or counter base support; present-tense baseline paired with `A08f`.',
)
add_case(
    pair_id='A08b', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Leo tapes the poster high on the wall and presses the map beside it, then releases both.',
        'Leo tapes the map high on the wall and presses the poster beside it, then releases both.',
    ],
    targets=[
        'The map drops to the floor.',
        'The poster drops to the floor.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['poster'], 'unfastened_objects': ['map'], 'queried_object': 'map', 'queried_outcome': 'falls', 'entities': {'agent': 'Leo', 'anchor': 'wall', 'fastener': 'tape', 'objects': ['poster', 'map']}},
        {'gravity_unopposed': True, 'fastened_objects': ['map'], 'unfastened_objects': ['poster'], 'queried_object': 'map', 'queried_outcome': 'falls', 'entities': {'agent': 'Leo', 'anchor': 'wall', 'fastener': 'tape', 'objects': ['poster', 'map']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 17w; 6w / 6w. Exact word-bag swap in both contexts and targets; `high on the wall` rules out base support; `attached_first` baseline paired with `A08c`.',
)
add_case(
    pair_id='A08c', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Leo presses the map high on the wall and tapes the poster beside it, then releases both.',
        'Leo presses the poster high on the wall and tapes the map beside it, then releases both.',
    ],
    targets=[
        'The map drops to the floor.',
        'The poster drops to the floor.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['poster'], 'unfastened_objects': ['map'], 'queried_object': 'map', 'queried_outcome': 'falls', 'entities': {'agent': 'Leo', 'anchor': 'wall', 'fastener': 'tape', 'objects': ['poster', 'map']}},
        {'gravity_unopposed': True, 'fastened_objects': ['map'], 'unfastened_objects': ['poster'], 'queried_object': 'map', 'queried_outcome': 'falls', 'entities': {'agent': 'Leo', 'anchor': 'wall', 'fastener': 'tape', 'objects': ['poster', 'map']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 17w; 6w / 6w. Matched `action_order` (`unattached_first`) twin of `A08b` with identical word bag and targets.',
)
add_case(
    pair_id='A08d', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Nia pins a flyer high on the corkboard, then takes her hand off the flyer.',
        'Nia presses a flyer high against the corkboard, then takes her hand off the flyer.',
    ],
    targets=[
        'The flyer remains in place.',
        'The flyer tumbles to the floor.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['flyer'], 'unfastened_objects': [], 'queried_object': 'flyer', 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'target_object': 'flyer', 'anchor': 'corkboard', 'fastener': 'pin'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['flyer'], 'queried_object': 'flyer', 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'target_object': 'flyer', 'anchor': 'corkboard', 'fastener': 'pin'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 5w / 6w. Everyday office fastener (`pins` vs. `presses`) with fresh outcome verbs (`remains in place` / `tumbles to the floor`); active baseline paired with `A08e`.',
)
add_case(
    pair_id='A08e', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'A flyer is pinned high on the corkboard by Nia, then released from her hand.',
        'A flyer is pressed high against the corkboard by Nia, then released from her hand.',
    ],
    targets=[
        'The flyer remains in place.',
        'The flyer tumbles to the floor.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['flyer'], 'unfastened_objects': [], 'queried_object': 'flyer', 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'target_object': 'flyer', 'anchor': 'corkboard', 'fastener': 'pin'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['flyer'], 'queried_object': 'flyer', 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'target_object': 'flyer', 'anchor': 'corkboard', 'fastener': 'pin'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 5w / 6w. Matched passive-voice twin of `A08d`, holding targets fixed on a distinct office scene.',
)
add_case(
    pair_id='A08f', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Eva screwed a mirror high on the bathroom wall and took her hands off it.',
        'Eva held a mirror high against the bathroom wall and took her hands off it.',
    ],
    targets=[
        'The mirror stayed on the wall.',
        'The mirror fell to the floor.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['mirror'], 'unfastened_objects': [], 'queried_object': 'mirror', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'mirror', 'anchor': 'bathroom wall', 'fastener': 'screws'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['mirror'], 'queried_object': 'mirror', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'mirror', 'anchor': 'bathroom wall', 'fastener': 'screws'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 6w / 6w. Matched past-tense narrative twin of `A08a`.',
)
add_case(
    pair_id='A09a', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Sam holds a bag beside a high wall hook, hangs a coat on the hook, and releases both.',
        'Sam holds a coat beside a high wall hook, hangs a bag on the hook, and releases both.',
    ],
    targets=[
        'The bag falls to the floor.',
        'The coat falls to the floor.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['coat'], 'unfastened_objects': ['bag'], 'queried_object': 'bag', 'queried_outcome': 'falls', 'entities': {'agent': 'Sam', 'anchor': 'wall hook', 'fastener': 'hook', 'objects': ['coat', 'bag']}},
        {'gravity_unopposed': True, 'fastened_objects': ['bag'], 'unfastened_objects': ['coat'], 'queried_object': 'bag', 'queried_outcome': 'falls', 'entities': {'agent': 'Sam', 'anchor': 'wall hook', 'fastener': 'hook', 'objects': ['coat', 'bag']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 6w / 6w. Exact word-bag swap in both contexts and targets; unattached-first baseline action order; `high wall hook` rules out floor contact; paired with `A09c`.',
)
add_case(
    pair_id='A09b', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Mia hooks a lantern onto a high peg, then takes her hand off the lantern.',
        'Mia holds a lantern beside a high peg, then takes her hand off the lantern.',
    ],
    targets=[
        'The lantern stays hanging.',
        'The lantern drops down.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['lantern'], 'unfastened_objects': [], 'queried_object': 'lantern', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lantern', 'anchor': 'high peg', 'fastener': 'hook'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['lantern'], 'queried_object': 'lantern', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lantern', 'anchor': 'high peg', 'fastener': 'hook'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 4w / 4w. Explicit agent and released object (`the lantern`); 1-word contrast (`hooks ... onto` vs. `holds ... beside`); paired with `A09d`.',
)
add_case(
    pair_id='A09c', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Sam holds a bag beside a high wall hook, hangs a coat on the hook, and releases both.',
        'Sam holds a coat beside a high wall hook, hangs a bag on the hook, and releases both.',
    ],
    targets=[
        'The coat stays on the hook.',
        'The bag stays on the hook.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['coat'], 'unfastened_objects': ['bag'], 'queried_object': 'coat', 'queried_outcome': 'stays', 'entities': {'agent': 'Sam', 'anchor': 'wall hook', 'fastener': 'hook', 'objects': ['coat', 'bag']}},
        {'gravity_unopposed': True, 'fastened_objects': ['bag'], 'unfastened_objects': ['coat'], 'queried_object': 'coat', 'queried_outcome': 'stays', 'entities': {'agent': 'Sam', 'anchor': 'wall hook', 'fastener': 'hook', 'objects': ['coat', 'bag']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 6w / 6w. Matched `target_polarity` twin of `A09a`, querying which item stays hanging on identical contexts.',
)
add_case(
    pair_id='A09d', family='attachment_and_contact', skill_id='attachment_against_gravity', rule='attachment_against_gravity',
    contexts=[
        'Mia hooks a lantern onto a high peg, then takes her hand off the lantern.',
        'Mia holds a lantern beside a high peg, then takes her hand off the lantern.',
    ],
    targets=[
        'The lantern hangs steady.',
        'The lantern tumbles down.',
    ],
    evidence=[
        {'gravity_unopposed': True, 'fastened_objects': ['lantern'], 'unfastened_objects': [], 'queried_object': 'lantern', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lantern', 'anchor': 'high peg', 'fastener': 'hook'}},
        {'gravity_unopposed': True, 'fastened_objects': [], 'unfastened_objects': ['lantern'], 'queried_object': 'lantern', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'lantern', 'anchor': 'high peg', 'fastener': 'hook'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 4w / 4w. Matched `target_synonym` twin of `A09b` (`hangs steady` / `tumbles down` vs. `stays hanging` / `drops down`), holding contexts fixed.',
)
add_case(
    pair_id='A10a', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        "A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.",
        "A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.",
    ],
    targets=[
        'The red cube rises too.',
        'The blue cube rises too.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['red cube'], 'touching_only_objects': ['blue cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
        {'driver_moved': True, 'attached_objects': ['blue cube'], 'touching_only_objects': ['red cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`); vertical lift rules out horizontal pushing, and side contact rules out resting on top; paired with `A10c`, `A10d`, `A10e`, and `A10f`.',
)
add_case(
    pair_id='A10b', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_reverse',
    contexts=[
        "Both badges touch a toolbox's side. When Sam lifts the toolbox, the gold badge rises and the silver badge stays.",
        "Both badges touch a toolbox's side. When Sam lifts the toolbox, the silver badge rises and the gold badge stays.",
    ],
    targets=[
        'The gold badge is fastened to the toolbox.',
        'The silver badge is fastened to the toolbox.',
    ],
    evidence=[
        {'driver_moved': True, 'followed_object': 'gold badge', 'stayed_object': 'silver badge', 'queried_attached': 'gold badge', 'entities': {'agent': 'Sam', 'anchor': 'toolbox', 'objects': ['gold badge', 'silver badge']}},
        {'driver_moved': True, 'followed_object': 'silver badge', 'stayed_object': 'gold badge', 'queried_attached': 'gold badge', 'entities': {'agent': 'Sam', 'anchor': 'toolbox', 'objects': ['gold badge', 'silver badge']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 8w / 8w. Reverse diagnostic in a workshop scene (`gold` ↔ `silver`); both badges touch the vertical side, so rising when lifted isolates mechanical fastening.',
)
add_case(
    pair_id='A10c', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        "The blue cube touches the box's side; a bar fastens the red cube to the box. Mia lifts the box.",
        "The red cube touches the box's side; a bar fastens the blue cube to the box. Mia lifts the box.",
    ],
    targets=[
        'The red cube rises too.',
        'The blue cube rises too.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['red cube'], 'touching_only_objects': ['blue cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
        {'driver_moved': True, 'attached_objects': ['blue cube'], 'touching_only_objects': ['red cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched `clause_order` (`distractor_first`) twin of `A10a` with identical word bag and targets.',
)
add_case(
    pair_id='A10d', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        "A bar secures the red cube to the box; the blue cube touches the box's side. Mia lifts the box.",
        "A bar secures the blue cube to the box; the red cube touches the box's side. Mia lifts the box.",
    ],
    targets=[
        'The red cube rises too.',
        'The blue cube rises too.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['red cube'], 'touching_only_objects': ['blue cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
        {'driver_moved': True, 'attached_objects': ['blue cube'], 'touching_only_objects': ['red cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched `synonym_predicate` twin of `A10a` isolating `secures` vs. `fastens`.',
)
add_case(
    pair_id='A10e', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        "A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.",
        "A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.",
    ],
    targets=[
        'The red cube rises too.',
        'The red cube stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['red cube'], 'touching_only_objects': ['blue cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
        {'driver_moved': True, 'attached_objects': ['blue cube'], 'touching_only_objects': ['red cube'], 'queried_object': 'red cube', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched `(ctx_wordbag, tgt_concept)` twin of `A10a`, holding `red cube` fixed and flipping its outcome.',
)
add_case(
    pair_id='A10f', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        "A bar fastens the red cube to the box; the blue cube touches the box's side. Mia lifts the box.",
        "A bar fastens the blue cube to the box; the red cube touches the box's side. Mia lifts the box.",
    ],
    targets=[
        'The blue cube stays down.',
        'The red cube stays down.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['red cube'], 'touching_only_objects': ['blue cube'], 'queried_object': 'blue cube', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
        {'driver_moved': True, 'attached_objects': ['blue cube'], 'touching_only_objects': ['red cube'], 'queried_object': 'blue cube', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'anchor': 'box', 'fastener': 'bar', 'objects': ['red cube', 'blue cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched `target_polarity` twin of `A10a`, querying which cube stays down on identical contexts.',
)
add_case(
    pair_id='A11a', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        "The yellow kayak touches the boat's side; a tight rope links the green kayak behind the boat. Ana steers forward.",
        "The green kayak touches the boat's side; a tight rope links the yellow kayak behind the boat. Ana steers forward.",
    ],
    targets=[
        'The green kayak moves along.',
        'The yellow kayak moves along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['green kayak'], 'touching_only_objects': ['yellow kayak'], 'queried_object': 'green kayak', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'anchor': 'boat', 'fastener': 'rope', 'objects': ['green kayak', 'yellow kayak']}},
        {'driver_moved': True, 'attached_objects': ['yellow kayak'], 'touching_only_objects': ['green kayak'], 'queried_object': 'green kayak', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'anchor': 'boat', 'fastener': 'rope', 'objects': ['green kayak', 'yellow kayak']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Exact word-bag swap (`green` ↔ `yellow`); distractor-first baseline clause order crossing direct side contact against a flexible rope link; paired with `A11c`.',
)
add_case(
    pair_id='A11b', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        'A tight cord links the sled across a wide gap behind the truck. Leo drives the truck forward.',
        'An unhitched sled sits touching right against the rear of the truck. Leo drives the truck forward.',
    ],
    targets=[
        'The sled moves forward.',
        'The sled stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['sled'], 'touching_only_objects': [], 'distance_gap': True, 'queried_object': 'sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'target_object': 'sled', 'anchor': 'truck', 'fastener': 'cord'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['sled'], 'distance_gap': False, 'queried_object': 'sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'target_object': 'sled', 'anchor': 'truck', 'fastener': 'cord'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 17w; 4w / 4w. Crosses wide gap + flexible link against zero-gap rear contact; driving forward away from the rear rules out pushing; affirmative-target baseline paired with `A11d`.',
)
add_case(
    pair_id='A11c', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        "The yellow kayak touches the boat's side; a tight rope links the green kayak behind the boat. Ana steers forward.",
        "The green kayak touches the boat's side; a tight rope links the yellow kayak behind the boat. Ana steers forward.",
    ],
    targets=[
        'The green kayak moves along while the yellow kayak stays behind.',
        'The yellow kayak moves along while the green kayak stays behind.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['green kayak'], 'touching_only_objects': ['yellow kayak'], 'queried_object': 'green kayak', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'anchor': 'boat', 'fastener': 'rope', 'objects': ['green kayak', 'yellow kayak']}},
        {'driver_moved': True, 'attached_objects': ['yellow kayak'], 'touching_only_objects': ['green kayak'], 'queried_object': 'green kayak', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'anchor': 'boat', 'fastener': 'rope', 'objects': ['green kayak', 'yellow kayak']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 11w / 11w. Matched 2-entity exact-word-bag target swap twin of `A11a` (`green` ↔ `yellow`), holding contexts fixed.',
)
add_case(
    pair_id='A11d', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        'A tight cord links the sled across a wide gap behind the truck. Leo drives the truck forward.',
        'An unhitched sled sits touching right against the rear of the truck. Leo drives the truck forward.',
    ],
    targets=[
        'The sled moves forward.',
        'The sled does not move.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['sled'], 'touching_only_objects': [], 'distance_gap': True, 'queried_object': 'sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'target_object': 'sled', 'anchor': 'truck', 'fastener': 'cord'}},
        {'driver_moved': True, 'attached_objects': [], 'touching_only_objects': ['sled'], 'distance_gap': False, 'queried_object': 'sled', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'target_object': 'sled', 'anchor': 'truck', 'fastener': 'cord'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='18w / 17w; 4w / 5w. Matched `target_negation` twin of `A11b` (`does not move` vs. `stays behind`), holding contexts fixed.',
)
add_case(
    pair_id='A12a', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        'A bar links the near tan wagon to the scooter; the far olive wagon sits aside, unlinked. Dan rides forward.',
        'A bar links the near olive wagon to the scooter; the far tan wagon sits aside, unlinked. Dan rides forward.',
    ],
    targets=[
        'The tan wagon rolls along.',
        'The olive wagon rolls along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['tan wagon'], 'touching_only_objects': ['olive wagon'], 'linked_proximity': 'near', 'unlinked_proximity': 'far', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
        {'driver_moved': True, 'attached_objects': ['olive wagon'], 'touching_only_objects': ['tan wagon'], 'linked_proximity': 'near', 'unlinked_proximity': 'far', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note="20w / 20w; 5w / 5w. Aligned half of matched competing-cue pair (the nearer wagon is mechanically linked); `sits aside` keeps the unlinked wagon clear of the scooter's path.",
)
add_case(
    pair_id='A12b', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        'A bar links the far tan wagon to the scooter; the near olive wagon sits aside, unlinked. Dan rides forward.',
        'A bar links the far olive wagon to the scooter; the near tan wagon sits aside, unlinked. Dan rides forward.',
    ],
    targets=[
        'The tan wagon rolls along.',
        'The olive wagon rolls along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['tan wagon'], 'touching_only_objects': ['olive wagon'], 'linked_proximity': 'far', 'unlinked_proximity': 'near', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
        {'driver_moved': True, 'attached_objects': ['olive wagon'], 'touching_only_objects': ['tan wagon'], 'linked_proximity': 'far', 'unlinked_proximity': 'near', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Conflicting twin of `A12a`: flips only `near` ↔ `far` across the identical word bag and targets; paired with `A12c`.',
)
add_case(
    pair_id='A12c', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        'A bar links the far tan wagon to the scooter; the near olive wagon sits aside, unlinked. Dan rides forward.',
        'A bar links the far olive wagon to the scooter; the near tan wagon sits aside, unlinked. Dan rides forward.',
    ],
    targets=[
        'The tan wagon rolls along.',
        'The tan wagon stays still.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['tan wagon'], 'touching_only_objects': ['olive wagon'], 'linked_proximity': 'far', 'unlinked_proximity': 'near', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
        {'driver_moved': True, 'attached_objects': ['olive wagon'], 'touching_only_objects': ['tan wagon'], 'linked_proximity': 'far', 'unlinked_proximity': 'near', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='A12b',
    review_note='20w / 20w; 5w / 5w. Matched `(ctx_wordbag, tgt_concept)` conflicting twin of `A12b`, holding `tan wagon` fixed and flipping its outcome (mirrors `S12j`/`S12k`).',
)
add_case(
    pair_id='A12d', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        'The far olive wagon sits aside, unlinked. A bar links the near tan wagon to the scooter. Dan rides forward.',
        'The far tan wagon sits aside, unlinked. A bar links the near olive wagon to the scooter. Dan rides forward.',
    ],
    targets=[
        'The tan wagon rolls along.',
        'The olive wagon rolls along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['tan wagon'], 'touching_only_objects': ['olive wagon'], 'linked_proximity': 'near', 'unlinked_proximity': 'far', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
        {'driver_moved': True, 'attached_objects': ['olive wagon'], 'touching_only_objects': ['tan wagon'], 'linked_proximity': 'near', 'unlinked_proximity': 'far', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. The unlinked wagon comes first. The near wagon moves as in `A12a`. Compare `A12e` for the opposite distance cue.',
)
add_case(
    pair_id='A12e', family='attachment_and_contact', skill_id='contact_vs_attachment_dissociation', rule='attached_motion_coupling',
    contexts=[
        'The near olive wagon sits aside, unlinked. A bar links the far tan wagon to the scooter. Dan rides forward.',
        'The near tan wagon sits aside, unlinked. A bar links the far olive wagon to the scooter. Dan rides forward.',
    ],
    targets=[
        'The tan wagon rolls along.',
        'The olive wagon rolls along.',
    ],
    evidence=[
        {'driver_moved': True, 'attached_objects': ['tan wagon'], 'touching_only_objects': ['olive wagon'], 'linked_proximity': 'far', 'unlinked_proximity': 'near', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
        {'driver_moved': True, 'attached_objects': ['olive wagon'], 'touching_only_objects': ['tan wagon'], 'linked_proximity': 'far', 'unlinked_proximity': 'near', 'queried_object': 'tan wagon', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'anchor': 'scooter', 'fastener': 'bar', 'objects': ['tan wagon', 'olive wagon']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. The unlinked wagon comes first. The far wagon moves as in `A12b`. Only near and far trade places relative to `A12d`.',
)
add_case(
    pair_id='B01a', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'Mia holds a uniform brick mostly on a shelf, then releases the brick.',
        'Mia holds a uniform brick mostly past a shelf edge, then releases the brick.',
    ],
    targets=[
        'The brick stays flat.',
        'The brick tips off.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='13w / 14w; 4w / 4w. Clean 1-object overhang contrast; `uniform` and `mostly on / mostly past` isolate center-of-mass placement; paired with `B01c`, `B01e`, and `B01f`.',
)
add_case(
    pair_id='B01b', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability_reverse',
    contexts=[
        'Ben releases a uniform brass tray across a counter edge. The tray stays flat.',
        'Ben releases a uniform brass tray across a counter edge. The tray falls off.',
    ],
    targets=[
        'Most of the tray rested on the counter.',
        'Most of the tray hung past the edge.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'fell': False, 'queried_state': 'most_on_support', 'entities': {'agent': 'Ben', 'target_object': 'uniform brass tray', 'support': 'counter'}},
        {'mass_profile': 'uniform', 'fell': True, 'queried_state': 'most_on_support', 'entities': {'agent': 'Ben', 'target_object': 'uniform brass tray', 'support': 'counter'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 8w / 8w. Clean 1-object reverse diagnostic in a kitchen scene.',
)
add_case(
    pair_id='B01c', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A uniform brick is held mostly on a shelf by Mia, then released.',
        'A uniform brick is held mostly past a shelf edge by Mia, then released.',
    ],
    targets=[
        'The brick stays flat.',
        'The brick tips off.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='13w / 14w; 4w / 4w. Matched passive-voice twin of `B01a`, holding targets fixed.',
)
add_case(
    pair_id='B01d', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability_reverse',
    contexts=[
        'Ben releases a uniform brass tray across a counter edge. The tray falls off.',
        'Ben releases a uniform brass tray across a counter edge. The tray does not fall off.',
    ],
    targets=[
        'Most of the tray hung past the edge.',
        'Most of the tray rested on the counter.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'fell': True, 'queried_state': 'most_past_edge', 'entities': {'agent': 'Ben', 'target_object': 'uniform brass tray', 'support': 'counter'}},
        {'mass_profile': 'uniform', 'fell': False, 'queried_state': 'most_past_edge', 'entities': {'agent': 'Ben', 'target_object': 'uniform brass tray', 'support': 'counter'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='14w / 16w; 8w / 8w. Reverse diagnostic with explicit context negation (`falls off` ↔ `does not fall off`).',
)
add_case(
    pair_id='B01e', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'Mia holds a uniform brick mostly on a shelf, then releases the brick.',
        'Mia holds a uniform brick mostly past a shelf edge, then releases the brick.',
    ],
    targets=[
        'The brick does not tip off.',
        'The brick tips off.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='13w / 14w; 6w / 4w. Matched `target_negation` twin of `B01a` (`does not tip off` vs. `stays flat`), holding contexts fixed.',
)
add_case(
    pair_id='B01f', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'Mia held a uniform brick mostly on a shelf, then released the brick.',
        'Mia held a uniform brick mostly past a shelf edge, then released the brick.',
    ],
    targets=[
        'The brick stayed flat.',
        'The brick tipped off.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Mia', 'target_object': 'uniform brick', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='13w / 14w; 4w / 4w. Matched past-tense narrative twin of `B01a`.',
)
add_case(
    pair_id='B02a', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A uniform plank rests on two end stools and a wide center block. Eva removes one stool.',
        'A uniform plank spans only two end stools, with empty air below. Eva removes one stool.',
    ],
    targets=[
        'The plank stays level.',
        'The plank tips down.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'remaining_support': 'center_and_one_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
        {'mass_profile': 'uniform', 'remaining_support': 'one_end_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 16w; 4w / 4w. Deferred from `gravity_support`: `wide center block` keeps center of mass strictly supported when one end stool is removed; paired with `B02c`, `B02e`, and `B02f`.',
)
add_case(
    pair_id='B02b', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'Lee holds a uniform tray with its center on a wide block, then releases the tray.',
        'Lee holds a uniform tray with only one end on a wide block, then releases the tray.',
    ],
    targets=[
        'The tray stays balanced.',
        'The tray falls off.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'remaining_support': 'center_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'target_object': 'uniform tray', 'support': 'wide block'}},
        {'mass_profile': 'uniform', 'remaining_support': 'one_end_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'target_object': 'uniform tray', 'support': 'wide block'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 17w; 4w / 4w. Clean 1-object contrast isolating centered single support vs. single-end support; paired with `B02d`.',
)
add_case(
    pair_id='B02c', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A uniform plank rests on two end stools and a wide center block. One stool is removed by Eva.',
        'A uniform plank spans only two end stools, with empty air below. One stool is removed by Eva.',
    ],
    targets=[
        'The plank stays level.',
        'The plank tips down.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'remaining_support': 'center_and_one_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
        {'mass_profile': 'uniform', 'remaining_support': 'one_end_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='19w / 18w; 4w / 4w. Matched passive-voice twin of `B02a`, holding targets fixed.',
)
add_case(
    pair_id='B02d', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'Lee holds a uniform tray with its center on a wide block, then releases the tray.',
        'Lee holds a uniform tray with only one end on a wide block, then releases the tray.',
    ],
    targets=[
        'The tray does not fall off.',
        'The tray falls off.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'remaining_support': 'center_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'target_object': 'uniform tray', 'support': 'wide block'}},
        {'mass_profile': 'uniform', 'remaining_support': 'one_end_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'target_object': 'uniform tray', 'support': 'wide block'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='16w / 17w; 6w / 4w. Matched `target_negation` twin of `B02b` (`does not fall off` vs. `stays balanced`), holding contexts fixed.',
)
add_case(
    pair_id='B02e', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A uniform plank rests on two end stools and a wide center block. Eva slides one stool out.',
        'A uniform plank spans only two end stools, with empty air below. Eva slides one stool out.',
    ],
    targets=[
        'The plank stays level.',
        'The plank tips down.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'remaining_support': 'center_and_one_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
        {'mass_profile': 'uniform', 'remaining_support': 'one_end_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 17w; 4w / 4w. Matched `context_synonym` twin of `B02a` isolating `slides ... out` vs. `removes`, holding targets fixed.',
)
add_case(
    pair_id='B02f', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A uniform plank rests on two end stools and a wide center block. Eva removes one stool.',
        'A uniform plank spans only two end stools, with empty air below. Eva removes one stool.',
    ],
    targets=[
        'The plank remains flat.',
        'The plank drops downward.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'remaining_support': 'center_and_one_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
        {'mass_profile': 'uniform', 'remaining_support': 'one_end_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide center block', 'distractor': 'end stools'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 16w; 4w / 4w. Matched `target_synonym` twin of `B02a` (`remains flat` / `drops downward` vs. `stays level` / `tips down`), holding contexts fixed.',
)
add_case(
    pair_id='B02g', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A uniform plank rests across the oak end block and the wide pine center block. Eva removes the oak block.',
        'A uniform plank rests across the pine end block and the wide oak center block. Eva removes the oak block.',
    ],
    targets=[
        'The plank stays level.',
        'The plank tips down.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'remaining_support': 'center_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide pine center block', 'distractor': 'oak end block', 'objects': ['oak block', 'pine block']}},
        {'mass_profile': 'uniform', 'remaining_support': 'one_end_only', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'target_object': 'uniform plank', 'support': 'wide pine center block', 'distractor': 'oak end block', 'objects': ['oak block', 'pine block']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Exact context word-bag swap (`oak` ↔ `pine`); removing the end block leaves the wide center support intact, while removing the center block drops the plank.',
)
add_case(
    pair_id='B03a', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A light board lies half off a counter. Ana sets a heavy kettle on the counter end.',
        'A light board lies half off a counter. Ana sets a heavy kettle on the hanging end.',
    ],
    targets=[
        'The board stays flat.',
        'The board falls off.',
    ],
    evidence=[
        {'mass_profile': 'weighted_plank', 'load_end': 'supported_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'target_object': 'light board', 'load': 'heavy kettle', 'support': 'counter'}},
        {'mass_profile': 'weighted_plank', 'load_end': 'overhanging_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'target_object': 'light board', 'load': 'heavy kettle', 'support': 'counter'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Midpoint at counter edge makes heavy kettle placement strictly decisive for center of mass; paired with `B03d` and `B03e`.',
)
add_case(
    pair_id='B03b', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability_reverse',
    contexts=[
        'A light plank rests half off a bench. Adding a heavy brick to one end keeps the plank flat.',
        'A light plank rests half off a bench. Adding a heavy brick to one end tips the plank off.',
    ],
    targets=[
        'The brick was set on the bench end.',
        'The brick was set on the overhanging end.',
    ],
    evidence=[
        {'mass_profile': 'weighted_plank', 'fell': False, 'queried_state': 'load_on_supported_end', 'entities': {'target_object': 'light plank', 'load': 'heavy brick', 'support': 'bench'}},
        {'mass_profile': 'weighted_plank', 'fell': True, 'queried_state': 'load_on_supported_end', 'entities': {'target_object': 'light plank', 'load': 'heavy brick', 'support': 'bench'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='19w / 19w; 8w / 8w. Reverse diagnostic on weighted-end overhang in a workshop scene.',
)
add_case(
    pair_id='B03c', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability_reverse',
    contexts=[
        'A light plank lies half off a bench. Set on one end, a heavy brick tips the plank.',
        'A light plank lies half off a bench. Set on one end, a heavy brick does not tip the plank.',
    ],
    targets=[
        'The brick was set on the overhanging end.',
        'The brick was set on the bench end.',
    ],
    evidence=[
        {'mass_profile': 'weighted_plank', 'fell': True, 'queried_state': 'load_on_overhanging_end', 'entities': {'target_object': 'light plank', 'load': 'heavy brick', 'support': 'bench'}},
        {'mass_profile': 'weighted_plank', 'fell': False, 'queried_state': 'load_on_overhanging_end', 'entities': {'target_object': 'light plank', 'load': 'heavy brick', 'support': 'bench'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='18w / 20w; 8w / 8w. Reverse diagnostic with explicit context negation (`tips` ↔ `does not tip`).',
)
add_case(
    pair_id='B03d', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A light board lies half off a counter. Ana places a heavy kettle on the counter end.',
        'A light board lies half off a counter. Ana places a heavy kettle on the overhanging end.',
    ],
    targets=[
        'The board stays flat.',
        'The board falls off.',
    ],
    evidence=[
        {'mass_profile': 'weighted_plank', 'load_end': 'supported_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'target_object': 'light board', 'load': 'heavy kettle', 'support': 'counter'}},
        {'mass_profile': 'weighted_plank', 'load_end': 'overhanging_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'target_object': 'light board', 'load': 'heavy kettle', 'support': 'counter'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Matched `context_synonym` twin of `B03a` (`places` / `overhanging` vs. `sets` / `hanging`), holding targets fixed.',
)
add_case(
    pair_id='B03e', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'A light board lies half off a counter. Ana sets a heavy kettle on the counter end.',
        'A light board lies half off a counter. Ana sets a heavy kettle on the hanging end.',
    ],
    targets=[
        'The board holds steady.',
        'The board tumbles off.',
    ],
    evidence=[
        {'mass_profile': 'weighted_plank', 'load_end': 'supported_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'target_object': 'light board', 'load': 'heavy kettle', 'support': 'counter'}},
        {'mass_profile': 'weighted_plank', 'load_end': 'overhanging_end', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'target_object': 'light board', 'load': 'heavy kettle', 'support': 'counter'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Matched `target_synonym` twin of `B03a` (`holds steady` / `tumbles off` vs. `stays flat` / `falls off`), holding contexts fixed.',
)
add_case(
    pair_id='B03f', family='stability_and_balance', skill_id='center_of_mass_and_overhang', rule='overhang_stability',
    contexts=[
        'Half off a table, a light board has a sponge on its hanging end, a brick on its table end.',
        'Half off a table, a light board has a brick on its hanging end, a sponge on its table end.',
    ],
    targets=[
        'The board stays flat.',
        'The board tips off.',
    ],
    evidence=[
        {'mass_profile': 'weighted_plank', 'load_end': 'supported_end', 'distractor_light_load': 'sponge', 'queried_outcome': 'stays', 'entities': {'target_object': 'light board', 'load': 'brick', 'distractor': 'sponge', 'support': 'table', 'objects': ['brick', 'sponge']}},
        {'mass_profile': 'weighted_plank', 'load_end': 'overhanging_end', 'distractor_light_load': 'sponge', 'queried_outcome': 'stays', 'entities': {'target_object': 'light board', 'load': 'brick', 'distractor': 'sponge', 'support': 'table', 'objects': ['brick', 'sponge']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Exact context word-bag swap (`sponge` ↔ `brick`); distractor-first clause order on a single light board.',
)
add_case(
    pair_id='B04a', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_balance',
    contexts=[
        "Eli's crate is heavier than Cora's. Nia sets them at opposite ends of a centered seesaw.",
        "Cora's crate is heavier than Eli's. Nia sets them at opposite ends of a centered seesaw.",
    ],
    targets=[
        "Eli's end tilts down while Cora's end rises.",
        "Cora's end tilts down while Eli's end rises.",
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': "Eli's crate", 'right_entity': "Cora's crate", 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'support': 'centered seesaw', 'objects': ["Eli's crate", "Cora's crate"]}},
        {'centered_fulcrum': True, 'left_entity': "Eli's crate", 'right_entity': "Cora's crate", 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'support': 'centered seesaw', 'objects': ["Eli's crate", "Cora's crate"]}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note="16w / 16w; 8w / 8w. Exact word-bag swap (`Eli's` ↔ `Cora's`) in both contexts and 2-entity targets; owner labels prevent material-weight priors; paired with `B04d` and `B04e`.",
)
add_case(
    pair_id='B04b', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_reverse',
    contexts=[
        'At opposite ends of a centered balance beam, the amber bucket drops while the cobalt bucket rises.',
        'At opposite ends of a centered balance beam, the cobalt bucket drops while the amber bucket rises.',
    ],
    targets=[
        'The amber bucket is heavier than the cobalt bucket.',
        'The cobalt bucket is heavier than the amber bucket.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'amber bucket', 'right_entity': 'cobalt bucket', 'dropped_side': 'left', 'equal_factor': 'distance', 'queried_side': 'left', 'queried_relation': 'heavier', 'entities': {'support': 'centered balance beam', 'objects': ['amber bucket', 'cobalt bucket']}},
        {'centered_fulcrum': True, 'left_entity': 'amber bucket', 'right_entity': 'cobalt bucket', 'dropped_side': 'right', 'equal_factor': 'distance', 'queried_side': 'left', 'queried_relation': 'heavier', 'entities': {'support': 'centered balance beam', 'objects': ['amber bucket', 'cobalt bucket']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='17w / 17w; 9w / 9w. Reverse diagnostic; exact word-bag swap (`amber` ↔ `cobalt`) in both contexts and 2-entity targets; paired with `B04c`.',
)
add_case(
    pair_id='B04c', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_reverse',
    contexts=[
        'At opposite ends of a centered balance beam, the amber bucket drops while the cobalt bucket rises.',
        'At opposite ends of a centered balance beam, the cobalt bucket drops while the amber bucket rises.',
    ],
    targets=[
        'The cobalt bucket is lighter than the amber bucket.',
        'The amber bucket is lighter than the cobalt bucket.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'amber bucket', 'right_entity': 'cobalt bucket', 'dropped_side': 'left', 'equal_factor': 'distance', 'queried_side': 'right', 'queried_relation': 'lighter', 'entities': {'support': 'centered balance beam', 'objects': ['amber bucket', 'cobalt bucket']}},
        {'centered_fulcrum': True, 'left_entity': 'amber bucket', 'right_entity': 'cobalt bucket', 'dropped_side': 'right', 'equal_factor': 'distance', 'queried_side': 'right', 'queried_relation': 'lighter', 'entities': {'support': 'centered balance beam', 'objects': ['amber bucket', 'cobalt bucket']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='17w / 17w; 9w / 9w. Matched `target_polarity` twin of `B04b` (`lighter` vs. `heavier`), holding contexts fixed.',
)
add_case(
    pair_id='B04d', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_balance',
    contexts=[
        "Eli's crate is heavier than Cora's. Nia sets them at opposite ends of a centered seesaw.",
        "Cora's crate is heavier than Eli's. Nia sets them at opposite ends of a centered seesaw.",
    ],
    targets=[
        "Eli's end tilts down.",
        "Eli's end rises up.",
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': "Eli's crate", 'right_entity': "Cora's crate", 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'support': 'centered seesaw', 'objects': ["Eli's crate", "Cora's crate"]}},
        {'centered_fulcrum': True, 'left_entity': "Eli's crate", 'right_entity': "Cora's crate", 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'support': 'centered seesaw', 'objects': ["Eli's crate", "Cora's crate"]}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note="16w / 16w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `B04a`, holding `Eli's end` fixed and flipping its outcome.",
)
add_case(
    pair_id='B04e', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_balance',
    contexts=[
        "Eli's crate was heavier than Cora's. Nia set them at opposite ends of a centered seesaw.",
        "Cora's crate was heavier than Eli's. Nia set them at opposite ends of a centered seesaw.",
    ],
    targets=[
        "Eli's end tilted down while Cora's end rose.",
        "Cora's end tilted down while Eli's end rose.",
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': "Eli's crate", 'right_entity': "Cora's crate", 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'support': 'centered seesaw', 'objects': ["Eli's crate", "Cora's crate"]}},
        {'centered_fulcrum': True, 'left_entity': "Eli's crate", 'right_entity': "Cora's crate", 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'agent': 'Nia', 'support': 'centered seesaw', 'objects': ["Eli's crate", "Cora's crate"]}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='16w / 16w; 8w / 8w. Matched past-tense narrative twin of `B04a`, preserving exact word-bag swaps in contexts and 2-entity targets.',
)
add_case(
    pair_id='B05a', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_balance',
    contexts=[
        'Identical bricks balance at opposite ends of a centered seesaw. Sam slides the left brick inward.',
        'Identical bricks balance at opposite ends of a centered seesaw. Sam slides the right brick inward.',
    ],
    targets=[
        'The right end tilts down.',
        'The left end tilts down.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'less', 'queried_side': 'right', 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'greater', 'queried_side': 'right', 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
    ],
    context_diff='other', target_diff='variable swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='16w / 16w; 5w / 5w. Crisp 1-action lever-distance shift on an initially balanced seesaw; paired with `B05c`, `B05d`, and `B05e`.',
)
add_case(
    pair_id='B05b', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_reverse',
    contexts=[
        'Identical pots sit on opposite sides of a centered beam. The white pot drops; the black pot rises.',
        'Identical pots sit on opposite sides of a centered beam. The black pot drops; the white pot rises.',
    ],
    targets=[
        'The white pot sits farther from the middle.',
        'The black pot sits farther from the middle.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'white pot', 'right_entity': 'black pot', 'dropped_side': 'left', 'equal_factor': 'mass', 'queried_side': 'left', 'queried_relation': 'farther', 'entities': {'support': 'centered beam', 'objects': ['white pot', 'black pot']}},
        {'centered_fulcrum': True, 'left_entity': 'white pot', 'right_entity': 'black pot', 'dropped_side': 'right', 'equal_factor': 'mass', 'queried_side': 'left', 'queried_relation': 'farther', 'entities': {'support': 'centered beam', 'objects': ['white pot', 'black pot']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 8w / 8w. Reverse diagnostic inferring lever distance from tilt with identical weights; exact context word-bag swap (`white` ↔ `black`); paired with `B05f`.',
)
add_case(
    pair_id='B05c', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_balance',
    contexts=[
        'Identical bricks balance at opposite ends of a centered seesaw. The left brick is slid inward by Sam.',
        'Identical bricks balance at opposite ends of a centered seesaw. The right brick is slid inward by Sam.',
    ],
    targets=[
        'The right end tilts down.',
        'The left end tilts down.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'less', 'queried_side': 'right', 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'greater', 'queried_side': 'right', 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
    ],
    context_diff='other', target_diff='variable swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 5w / 5w. Matched passive-voice twin of `B05a`, holding targets fixed.',
)
add_case(
    pair_id='B05d', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_balance',
    contexts=[
        'Identical bricks balance at opposite ends of a centered seesaw. Sam shifts the left brick toward the center.',
        'Identical bricks balance at opposite ends of a centered seesaw. Sam shifts the right brick toward the center.',
    ],
    targets=[
        'The right end tilts down.',
        'The left end tilts down.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'less', 'queried_side': 'right', 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'greater', 'queried_side': 'right', 'queried_outcome': 'drops', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
    ],
    context_diff='other', target_diff='variable swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 5w / 5w. Matched `context_synonym` twin of `B05a` (`shifts ... toward the center` vs. `slides ... inward`), holding targets fixed.',
)
add_case(
    pair_id='B05e', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_balance',
    contexts=[
        'Identical bricks balance at opposite ends of a centered seesaw. Sam slides the left brick inward.',
        'Identical bricks balance at opposite ends of a centered seesaw. Sam slides the right brick inward.',
    ],
    targets=[
        'The left end rises up.',
        'The right end rises up.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'less', 'queried_side': 'left', 'queried_outcome': 'rises', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
        {'centered_fulcrum': True, 'left_entity': 'left brick', 'right_entity': 'right brick', 'left_mass_rel': 'equal', 'left_dist_rel': 'greater', 'queried_side': 'left', 'queried_outcome': 'rises', 'entities': {'agent': 'Sam', 'support': 'centered seesaw', 'objects': ['left brick', 'right brick']}},
    ],
    context_diff='other', target_diff='variable swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='16w / 16w; 5w / 5w. Matched `target_polarity` twin of `B05a`, querying which end rises up on identical contexts.',
)
add_case(
    pair_id='B05f', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='seesaw_torque_reverse',
    contexts=[
        'Identical pots sit on opposite sides of a centered beam. The white pot drops; the black pot rises.',
        'Identical pots sit on opposite sides of a centered beam. The black pot drops; the white pot rises.',
    ],
    targets=[
        'The black pot sits closer to the middle.',
        'The white pot sits closer to the middle.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'white pot', 'right_entity': 'black pot', 'dropped_side': 'left', 'equal_factor': 'mass', 'queried_side': 'right', 'queried_relation': 'closer', 'entities': {'support': 'centered beam', 'objects': ['white pot', 'black pot']}},
        {'centered_fulcrum': True, 'left_entity': 'white pot', 'right_entity': 'black pot', 'dropped_side': 'right', 'equal_factor': 'mass', 'queried_side': 'right', 'queried_relation': 'closer', 'entities': {'support': 'centered beam', 'objects': ['white pot', 'black pot']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 8w / 8w. Matched `target_polarity` twin of `B05b` (`closer to` vs. `farther from`), holding contexts fixed.',
)
add_case(
    pair_id='B06a', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='pedestal_center_load',
    contexts=[
        'A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.',
        'A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.',
    ],
    targets=[
        'The tabletop stays level.',
        'The tabletop tips sideways.',
    ],
    evidence=[
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'center', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 18w; 4w / 4w. The tabletop rests freely on the post. Only the load at the edge tips it. Paired with `B06c`, `B06e`, and `B06f`.',
)
add_case(
    pair_id='B06b', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='pedestal_center_load_reverse',
    contexts=[
        'A light tray balances on a narrow stand. Setting a heavy pitcher on top leaves the tray level.',
        'A light tray balances on a narrow stand. Setting a heavy pitcher on top tips the tray sideways.',
    ],
    targets=[
        'The pitcher sat over the center.',
        'The pitcher sat near the edge.',
    ],
    evidence=[
        {'narrow_center_pedestal': True, 'light_top': True, 'heavy_load': True, 'tipped': False, 'queried_position': 'center', 'entities': {'target_object': 'light tray', 'load': 'heavy pitcher', 'support': 'narrow stand'}},
        {'narrow_center_pedestal': True, 'light_top': True, 'heavy_load': True, 'tipped': True, 'queried_position': 'center', 'entities': {'target_object': 'light tray', 'load': 'heavy pitcher', 'support': 'narrow stand'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='18w / 18w; 6w / 6w. Reverse diagnostic on pedestal stability in a dining scene.',
)
add_case(
    pair_id='B06c', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='pedestal_center_load',
    contexts=[
        'A light tabletop rests freely on a narrow center post. A heavy toolbox is set at the center by Dan.',
        'A light tabletop rests freely on a narrow center post. A heavy toolbox is set at the edge by Dan.',
    ],
    targets=[
        'The tabletop stays level.',
        'The tabletop tips sideways.',
    ],
    evidence=[
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'center', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='20w / 20w; 4w / 4w. Matched passive-voice twin of `B06a`, holding targets fixed.',
)
add_case(
    pair_id='B06d', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='pedestal_center_load_reverse',
    contexts=[
        'A light tray balances on a narrow stand. When Mia sets a heavy pitcher down, the tray tips.',
        'A light tray balances on a narrow stand. When Mia sets a heavy pitcher down, the tray does not tip.',
    ],
    targets=[
        'The pitcher sat near the edge.',
        'The pitcher sat over the center.',
    ],
    evidence=[
        {'narrow_center_pedestal': True, 'light_top': True, 'heavy_load': True, 'tipped': True, 'queried_position': 'edge', 'entities': {'target_object': 'light tray', 'load': 'heavy pitcher', 'support': 'narrow stand'}},
        {'narrow_center_pedestal': True, 'light_top': True, 'heavy_load': True, 'tipped': False, 'queried_position': 'edge', 'entities': {'target_object': 'light tray', 'load': 'heavy pitcher', 'support': 'narrow stand'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='18w / 20w; 6w / 6w. Reverse diagnostic with explicit context negation (`tips` ↔ `does not tip`).',
)
add_case(
    pair_id='B06e', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='pedestal_center_load',
    contexts=[
        'A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.',
        'A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.',
    ],
    targets=[
        'The tabletop does not tip.',
        'The tabletop tips sideways.',
    ],
    evidence=[
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'center', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='18w / 18w; 5w / 4w. Matched `target_negation` twin of `B06a` (`does not tip` vs. `stays level`), holding contexts fixed.',
)
add_case(
    pair_id='B06f', family='stability_and_balance', skill_id='balance_and_tipping_geometry', rule='pedestal_center_load',
    contexts=[
        'A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.',
        'A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.',
    ],
    targets=[
        'The tabletop remains steady.',
        'The tabletop tilts sideways.',
    ],
    evidence=[
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'center', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
        {'narrow_center_pedestal': True, 'light_top': True, 'rests_freely': True, 'heavy_load': True, 'load_position': 'edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'target_object': 'light tabletop', 'load': 'heavy toolbox', 'support': 'narrow center post'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 18w; 4w / 4w. Matched `target_synonym` twin of `B06a` (`remains steady` / `tilts sideways` vs. `stays level` / `tips sideways`), holding contexts fixed.',
)
add_case(
    pair_id='B07a', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='seesaw_torque_balance',
    contexts=[
        'Opposite ends of a centered seesaw hold a big heavy gold cube and a small light silver cube.',
        'Opposite ends of a centered seesaw hold a big heavy silver cube and a small light gold cube.',
    ],
    targets=[
        'The gold cube drops while the silver cube rises.',
        'The silver cube drops while the gold cube rises.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'left_size_rel': 'greater', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'left_size_rel': 'less', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='18w / 18w; 9w / 9w. Aligned half of matched competing-cue pair (`big` agrees with `heavy`); exact word-bag swap (`gold` ↔ `silver`) in contexts and targets.',
)
add_case(
    pair_id='B07b', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='seesaw_torque_balance',
    contexts=[
        'Opposite ends of a centered seesaw hold a small heavy gold cube and a big light silver cube.',
        'Opposite ends of a centered seesaw hold a small heavy silver cube and a big light gold cube.',
    ],
    targets=[
        'The gold cube drops while the silver cube rises.',
        'The silver cube drops while the gold cube rises.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'left_size_rel': 'less', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'left_size_rel': 'greater', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='18w / 18w; 9w / 9w. Conflicting twin of `B07a`: flips only `big` ↔ `small` across identical word bag and targets (`small heavy` beats `big light`); paired with `B07e` and `B07f`.',
)
add_case(
    pair_id='B07c', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='seesaw_torque_reverse',
    contexts=[
        'At opposite ends of a centered beam, the small box drops while the big box rises.',
        'At opposite ends of a centered beam, the big box drops while the small box rises.',
    ],
    targets=[
        'The small box is heavier than the big box.',
        'The big box is heavier than the small box.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'small box', 'right_entity': 'big box', 'dropped_side': 'left', 'equal_factor': 'distance', 'left_size_rel': 'less', 'queried_side': 'left', 'queried_relation': 'heavier', 'entities': {'support': 'centered beam', 'objects': ['small box', 'big box']}},
        {'centered_fulcrum': True, 'left_entity': 'small box', 'right_entity': 'big box', 'dropped_side': 'right', 'equal_factor': 'distance', 'left_size_rel': 'less', 'queried_side': 'left', 'queried_relation': 'heavier', 'entities': {'support': 'centered beam', 'objects': ['small box', 'big box']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='16w / 16w; 9w / 9w. Reverse diagnostic dissociating weight from visual size; exact word-bag swap (`small` ↔ `big`) in both contexts and targets; paired with `B07d`.',
)
add_case(
    pair_id='B07d', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='seesaw_torque_reverse',
    contexts=[
        'At opposite ends of a centered beam, the small box drops while the big box rises.',
        'At opposite ends of a centered beam, the big box drops while the small box rises.',
    ],
    targets=[
        'The big box is lighter than the small box.',
        'The small box is lighter than the big box.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'small box', 'right_entity': 'big box', 'dropped_side': 'left', 'equal_factor': 'distance', 'left_size_rel': 'less', 'queried_side': 'right', 'queried_relation': 'lighter', 'entities': {'support': 'centered beam', 'objects': ['small box', 'big box']}},
        {'centered_fulcrum': True, 'left_entity': 'small box', 'right_entity': 'big box', 'dropped_side': 'right', 'equal_factor': 'distance', 'left_size_rel': 'less', 'queried_side': 'right', 'queried_relation': 'lighter', 'entities': {'support': 'centered beam', 'objects': ['small box', 'big box']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='reverse_diagnostic', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='16w / 16w; 9w / 9w. Matched `target_polarity` twin of `B07c` (`lighter` vs. `heavier`), holding contexts fixed.',
)
add_case(
    pair_id='B07e', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='seesaw_torque_balance',
    contexts=[
        'Opposite ends of a centered seesaw hold a big light silver cube and a small heavy gold cube.',
        'Opposite ends of a centered seesaw hold a big light gold cube and a small heavy silver cube.',
    ],
    targets=[
        'The gold cube drops while the silver cube rises.',
        'The silver cube drops while the gold cube rises.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'left_size_rel': 'less', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'left_size_rel': 'greater', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='18w / 18w; 9w / 9w. Matched `clause_order` (`distractor_first`) twin of `B07b`, placing the misleading `big light` cube first with identical word bag and targets.',
)
add_case(
    pair_id='B07f', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='seesaw_torque_balance',
    contexts=[
        'Opposite ends of a centered seesaw hold a small heavy gold cube and a big light silver cube.',
        'Opposite ends of a centered seesaw hold a small heavy silver cube and a big light gold cube.',
    ],
    targets=[
        'The gold cube drops down.',
        'The gold cube rises up.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'left_size_rel': 'less', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'left_size_rel': 'greater', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='B07b',
    review_note='18w / 18w; 5w / 5w. Matched `(ctx_wb, tgt_concept)` conflicting twin of `B07b`, holding `gold cube` fixed and flipping its outcome.',
)
add_case(
    pair_id='B07g', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='seesaw_torque_balance',
    contexts=[
        'Opposite ends of a centered seesaw hold a small light silver cube and a big heavy gold cube.',
        'Opposite ends of a centered seesaw hold a small light gold cube and a big heavy silver cube.',
    ],
    targets=[
        'The gold cube drops while the silver cube rises.',
        'The silver cube drops while the gold cube rises.',
    ],
    evidence=[
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'greater', 'left_dist_rel': 'equal', 'left_size_rel': 'greater', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
        {'centered_fulcrum': True, 'left_entity': 'gold cube', 'right_entity': 'silver cube', 'left_mass_rel': 'less', 'left_dist_rel': 'equal', 'left_size_rel': 'less', 'queried_side': 'left', 'queried_outcome': 'drops', 'entities': {'support': 'centered seesaw', 'objects': ['gold cube', 'silver cube']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='18w / 18w; 9w / 9w. The light cube comes first. The big heavy cube drops as in `B07a`. Compare `B07e` with the same order and reversed sizes.',
)
add_case(
    pair_id='B08a', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability',
    contexts=[
        'Eva holds a heavy uniform bar mostly past a shelf edge, then releases the bar.',
        'Eva holds a light uniform bar mostly on a shelf, then releases the bar.',
    ],
    targets=[
        'The bar tips off.',
        'The bar stays flat.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'material_weight': 'heavy', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'material_weight': 'light', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 14w; 4w / 4w. Aligned half of matched 1-object competing-cue pair (`heavy` agrees with `mostly past` / tipping; mirrors `S12i`).',
)
add_case(
    pair_id='B08b', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability',
    contexts=[
        'Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.',
        'Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.',
    ],
    targets=[
        'The bar tips off.',
        'The bar stays flat.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'material_weight': 'light', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'material_weight': 'heavy', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 14w; 4w / 4w. Conflicting twin of `B08a`: flips only `heavy` ↔ `light` (`light` mostly past still tips; `heavy` mostly on still stays flat); paired with `B08d` and `B08e`.',
)
add_case(
    pair_id='B08c', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability',
    contexts=[
        'Leo holds a light uniform foam brick mostly past a counter edge, then releases the brick.',
        'Leo holds a heavy uniform iron brick mostly on a counter, then releases the brick.',
    ],
    targets=[
        'The brick falls off.',
        'The brick stays flat.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'material_weight': 'light_foam', 'queried_outcome': 'falls', 'entities': {'agent': 'Leo', 'target_object': 'uniform brick', 'support': 'counter'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'material_weight': 'heavy_iron', 'queried_outcome': 'falls', 'entities': {'agent': 'Leo', 'target_object': 'uniform brick', 'support': 'counter'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 15w; 4w / 4w. Clean 1-object conflicting contrast in a kitchen scene: the light foam brick falls off while the heavy iron brick stays flat.',
)
add_case(
    pair_id='B08d', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability',
    contexts=[
        'Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.',
        'Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.',
    ],
    targets=[
        'The bar tips off.',
        'The bar does not tip off.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'material_weight': 'light', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'material_weight': 'heavy', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='15w / 14w; 4w / 6w. Matched `target_negation` twin of `B08b` (`does not tip off` vs. `stays flat`), holding contexts fixed.',
)
add_case(
    pair_id='B08e', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability',
    contexts=[
        'Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.',
        'Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.',
    ],
    targets=[
        'The bar tumbles off.',
        'The bar remains flat.',
    ],
    evidence=[
        {'mass_profile': 'uniform', 'portion_on_support': 'past_edge', 'material_weight': 'light', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
        {'mass_profile': 'uniform', 'portion_on_support': 'most', 'material_weight': 'heavy', 'queried_outcome': 'falls', 'entities': {'agent': 'Eva', 'target_object': 'uniform bar', 'support': 'shelf'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 14w; 4w / 4w. Matched `target_synonym` twin of `B08b` (`tumbles off` / `remains flat` vs. `tips off` / `stays flat`), holding contexts fixed.',
)
add_case(
    pair_id='B09a', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability',
    contexts=[
        "A mallet's head holds nearly all its weight. Sam sets the head on a shelf, handle sticking out.",
        "A mallet's head holds nearly all its weight. Sam sets the handle on a shelf, head sticking out.",
    ],
    targets=[
        'The mallet stays on the shelf.',
        'The mallet falls off the shelf.',
    ],
    evidence=[
        {'mass_profile': 'heavy_end_loaded', 'heavy_end_position': 'on_support', 'longer_visual_end_position': 'past_edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Sam', 'target_object': 'mallet', 'support': 'shelf'}},
        {'mass_profile': 'heavy_end_loaded', 'heavy_end_position': 'past_edge', 'longer_visual_end_position': 'on_support', 'queried_outcome': 'stays', 'entities': {'agent': 'Sam', 'target_object': 'mallet', 'support': 'shelf'}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 18w; 6w / 6w. Dissociates visual overhang length (`handle sticking out`) from mass distribution (`nearly all its weight` in the head); paired with `B09d`.',
)
add_case(
    pair_id='B09b', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability_reverse',
    contexts=[
        "Nearly all a pole's weight sits in its iron end. Set mostly past a ledge, the pole stays flat.",
        "Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, the pole tips off.",
    ],
    targets=[
        'The heavy iron end rested on the ledge.',
        'The heavy iron end hung past the ledge.',
    ],
    evidence=[
        {'mass_profile': 'heavy_end_loaded', 'visual_overhang': 'mostly_past', 'fell': False, 'queried_state': 'heavy_end_on_support', 'entities': {'target_object': 'weighted pole', 'support': 'ledge'}},
        {'mass_profile': 'heavy_end_loaded', 'visual_overhang': 'mostly_past', 'fell': True, 'queried_state': 'heavy_end_on_support', 'entities': {'target_object': 'weighted pole', 'support': 'ledge'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='19w / 19w; 8w / 8w. Reverse diagnostic: `Nearly all` guarantees center of mass lies in the iron end, so staying flat while mostly off (or tipping while mostly on) uniquely locates it.',
)
add_case(
    pair_id='B09c', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability_reverse',
    contexts=[
        "Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, it tips off.",
        "Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, it does not tip.",
    ],
    targets=[
        'The heavy iron end hung past the ledge.',
        'The heavy iron end rested on the ledge.',
    ],
    evidence=[
        {'mass_profile': 'heavy_end_loaded', 'visual_overhang': 'mostly_on', 'fell': True, 'queried_state': 'heavy_end_past_edge', 'entities': {'target_object': 'weighted pole', 'support': 'ledge'}},
        {'mass_profile': 'heavy_end_loaded', 'visual_overhang': 'mostly_on', 'fell': False, 'queried_state': 'heavy_end_past_edge', 'entities': {'target_object': 'weighted pole', 'support': 'ledge'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='18w / 19w; 8w / 8w. Reverse diagnostic with explicit context negation (`tips off` ↔ `does not tip`).',
)
add_case(
    pair_id='B09d', family='stability_and_balance', skill_id='stability_cue_dissociation', rule='overhang_stability',
    contexts=[
        "A mallet's head holds nearly all its weight. Sam sets the head on a shelf, handle overhanging.",
        "A mallet's head holds nearly all its weight. Sam sets the handle on a shelf, head overhanging.",
    ],
    targets=[
        'The mallet stays on the shelf.',
        'The mallet falls off the shelf.',
    ],
    evidence=[
        {'mass_profile': 'heavy_end_loaded', 'heavy_end_position': 'on_support', 'longer_visual_end_position': 'past_edge', 'queried_outcome': 'stays', 'entities': {'agent': 'Sam', 'target_object': 'mallet', 'support': 'shelf'}},
        {'mass_profile': 'heavy_end_loaded', 'heavy_end_position': 'past_edge', 'longer_visual_end_position': 'on_support', 'queried_outcome': 'stays', 'entities': {'agent': 'Sam', 'target_object': 'mallet', 'support': 'shelf'}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 6w / 6w. Matched `context_synonym` twin of `B09a` isolating `overhanging` vs. `sticking out`, holding targets fixed.',
)
add_case(
    pair_id='B10a', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        'Two identical long bricks sit on a table: the tan brick lies flat, the gray brick stands on end.',
        'Two identical long bricks sit on a table: the gray brick lies flat, the tan brick stands on end.',
    ],
    targets=[
        'The tan brick is harder to tip than the gray brick.',
        'The gray brick is harder to tip than the tan brick.',
    ],
    evidence=[
        {'identical_objects': True, 'subject_base_width_rel': 'greater', 'subject_com_height_rel': 'less', 'queried_property': 'harder_to_tip', 'entities': {'support': 'table', 'objects': ['tan brick', 'gray brick']}},
        {'identical_objects': True, 'subject_base_width_rel': 'less', 'subject_com_height_rel': 'greater', 'queried_property': 'harder_to_tip', 'entities': {'support': 'table', 'objects': ['tan brick', 'gray brick']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='19w / 19w; 11w / 11w. Exact word-bag swap (`tan` ↔ `gray`) in both contexts and 2-entity targets; wide flat base + lower center of mass makes lying flat strictly more stable than standing on end; paired with `B10c`.',
)
add_case(
    pair_id='B10b', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        "On a grippy tray, Eli's tall box stands upright and Cora's identical box lies flat. Mia tilts the tray.",
        "On a grippy tray, Cora's tall box stands upright and Eli's identical box lies flat. Mia tilts the tray.",
    ],
    targets=[
        "Eli's box tips over first.",
        "Cora's box tips over first.",
    ],
    evidence=[
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'less', 'subject_com_height_rel': 'greater', 'queried_property': 'tips_first', 'entities': {'agent': 'Mia', 'support': 'grippy tray', 'objects': ["Eli's box", "Cora's box"]}},
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'greater', 'subject_com_height_rel': 'less', 'queried_property': 'tips_first', 'entities': {'agent': 'Mia', 'support': 'grippy tray', 'objects': ["Eli's box", "Cora's box"]}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note="19w / 19w; 5w / 5w. Exact context word-bag swap (`Eli's` ↔ `Cora's`); `grippy tray` rules out sliding so the narrower upright orientation strictly reaches its critical tipping angle first; paired with `B10d`.",
)
add_case(
    pair_id='B10c', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        'Two identical long bricks sit on a table: the tan brick lies flat, the gray brick stands on end.',
        'Two identical long bricks sit on a table: the gray brick lies flat, the tan brick stands on end.',
    ],
    targets=[
        'The gray brick is easier to tip than the tan brick.',
        'The tan brick is easier to tip than the gray brick.',
    ],
    evidence=[
        {'identical_objects': True, 'subject_base_width_rel': 'less', 'subject_com_height_rel': 'greater', 'queried_property': 'easier_to_tip', 'entities': {'support': 'table', 'objects': ['tan brick', 'gray brick']}},
        {'identical_objects': True, 'subject_base_width_rel': 'greater', 'subject_com_height_rel': 'less', 'queried_property': 'easier_to_tip', 'entities': {'support': 'table', 'objects': ['tan brick', 'gray brick']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='19w / 19w; 11w / 11w. Matched `target_polarity` twin of `B10a` (`easier` vs. `harder`) with 2-entity exact-word-bag targets, holding contexts fixed.',
)
add_case(
    pair_id='B10d', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        "On a grippy tray, Cora's identical box lies flat and Eli's tall box stands upright. Mia tilts the tray.",
        "On a grippy tray, Eli's identical box lies flat and Cora's tall box stands upright. Mia tilts the tray.",
    ],
    targets=[
        "Eli's box tips over first.",
        "Cora's box tips over first.",
    ],
    evidence=[
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'less', 'subject_com_height_rel': 'greater', 'queried_property': 'tips_first', 'entities': {'agent': 'Mia', 'support': 'grippy tray', 'objects': ["Eli's box", "Cora's box"]}},
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'greater', 'subject_com_height_rel': 'less', 'queried_property': 'tips_first', 'entities': {'agent': 'Mia', 'support': 'grippy tray', 'objects': ["Eli's box", "Cora's box"]}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='19w / 19w; 5w / 5w. Matched `clause_order` (`distractor_first`) twin of `B10b`, placing the flatter, more stable box first with identical word bag and targets.',
)
add_case(
    pair_id='B11a', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        'Identical tall bookcases hold equal books: the olive case on its bottom shelf, the gold case on its top shelf.',
        'Identical tall bookcases hold equal books: the gold case on its bottom shelf, the olive case on its top shelf.',
    ],
    targets=[
        'The olive bookcase is harder to tip than the gold bookcase.',
        'The gold bookcase is harder to tip than the olive bookcase.',
    ],
    evidence=[
        {'identical_objects': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'less', 'queried_property': 'harder_to_tip', 'entities': {'objects': ['olive bookcase', 'gold bookcase']}},
        {'identical_objects': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'greater', 'queried_property': 'harder_to_tip', 'entities': {'objects': ['olive bookcase', 'gold bookcase']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 11w / 11w. Exact word-bag swap (`olive` ↔ `gold`) in both contexts and 2-entity targets; same base width and total weight, lower center of gravity strictly increases stability; paired with `B11c`.',
)
add_case(
    pair_id='B11b', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        'On a grippy board, the green can is bottom-heavy and an identical navy can is top-heavy. Dan tilts the board.',
        'On a grippy board, the navy can is bottom-heavy and an identical green can is top-heavy. Dan tilts the board.',
    ],
    targets=[
        'The navy can tips over first.',
        'The green can tips over first.',
    ],
    evidence=[
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'greater', 'queried_property': 'tips_first', 'entities': {'agent': 'Dan', 'support': 'grippy board', 'objects': ['navy can', 'green can']}},
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'less', 'queried_property': 'tips_first', 'entities': {'agent': 'Dan', 'support': 'grippy board', 'objects': ['navy can', 'green can']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 6w / 6w. Exact context word-bag swap (`green` ↔ `navy`); distractor-first baseline order; `grippy board` prevents sliding so the top-heavy can tips first; paired with `B11d`.',
)
add_case(
    pair_id='B11c', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        'Identical tall bookcases hold equal books: the olive case on its bottom shelf, the gold case on its top shelf.',
        'Identical tall bookcases hold equal books: the gold case on its bottom shelf, the olive case on its top shelf.',
    ],
    targets=[
        'The gold bookcase is easier to tip than the olive bookcase.',
        'The olive bookcase is easier to tip than the gold bookcase.',
    ],
    evidence=[
        {'identical_objects': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'greater', 'queried_property': 'easier_to_tip', 'entities': {'objects': ['olive bookcase', 'gold bookcase']}},
        {'identical_objects': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'less', 'queried_property': 'easier_to_tip', 'entities': {'objects': ['olive bookcase', 'gold bookcase']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 11w / 11w. Matched `target_polarity` twin of `B11a` (`easier` vs. `harder`) with 2-entity exact-word-bag targets, holding contexts fixed.',
)
add_case(
    pair_id='B11d', family='stability_and_balance', skill_id='comparative_stability', rule='comparative_stability_rule',
    contexts=[
        'On a grippy board, the green can is bottom-heavy and an identical navy can is top-heavy. Dan tilts the board.',
        'On a grippy board, the navy can is bottom-heavy and an identical green can is top-heavy. Dan tilts the board.',
    ],
    targets=[
        'The navy can topples first.',
        'The green can topples first.',
    ],
    evidence=[
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'greater', 'queried_property': 'tips_first', 'entities': {'agent': 'Dan', 'support': 'grippy board', 'objects': ['navy can', 'green can']}},
        {'identical_objects': True, 'no_slip': True, 'subject_base_width_rel': 'equal', 'subject_com_height_rel': 'less', 'queried_property': 'tips_first', 'entities': {'agent': 'Dan', 'support': 'grippy board', 'objects': ['navy can', 'green can']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='20w / 20w; 5w / 5w. Matched `target_synonym` twin of `B11b` (`topples first` vs. `tips over first`), holding contexts fixed.',
)
add_case(
    pair_id='C01a', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'An apple rests inside a wicker basket. Mia carries the basket into the kitchen.',
        'An apple rests beside a wicker basket. Mia carries the basket into the kitchen.',
    ],
    targets=[
        'The apple comes along.',
        'The apple stays behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. Clean 1-word contrast (`inside` vs. `beside`) isolating enclosure-mediated carrying; paired with `C01c`, `C01e`, `C01f`, and `C01j`.',
)
add_case(
    pair_id='C01b', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_reverse',
    contexts=[
        'Sam lifts an open tote bag off a desk. An unattached key rises with the bag.',
        'Sam lifts an open tote bag off a desk. An unattached key stays on the desk.',
    ],
    targets=[
        'The key sat inside the tote bag.',
        'The key sat outside the tote bag.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'bottom_solid': True, 'content_moved': True, 'queried_state': 'inside', 'entities': {'agent': 'Sam', 'content': 'key', 'container': 'open tote bag', 'surface': 'desk'}},
        {'unattached': True, 'container_lifted': True, 'bottom_solid': True, 'content_moved': False, 'queried_state': 'inside', 'entities': {'agent': 'Sam', 'content': 'key', 'container': 'open tote bag', 'surface': 'desk'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 7w / 7w. Reverse diagnostic; `open tote bag` + `unattached` rules out resting on top or fastening.',
)
add_case(
    pair_id='C01c', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'An apple rests inside a wicker basket. The basket is carried into the kitchen by Mia.',
        'An apple rests beside a wicker basket. The basket is carried into the kitchen by Mia.',
    ],
    targets=[
        'The apple comes along.',
        'The apple stays behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Matched passive-voice twin of `C01a`, holding targets fixed.',
)
add_case(
    pair_id='C01d', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_reverse',
    contexts=[
        'Sam lifts an open tote bag off a desk. An unattached key rises with the bag.',
        'Sam lifts an open tote bag off a desk. An unattached key does not rise with it.',
    ],
    targets=[
        'The key sat inside the tote bag.',
        'The key sat outside the tote bag.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'bottom_solid': True, 'content_moved': True, 'queried_state': 'inside', 'entities': {'agent': 'Sam', 'content': 'key', 'container': 'open tote bag', 'surface': 'desk'}},
        {'unattached': True, 'container_lifted': True, 'bottom_solid': True, 'content_moved': False, 'queried_state': 'inside', 'entities': {'agent': 'Sam', 'content': 'key', 'container': 'open tote bag', 'surface': 'desk'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='16w / 17w; 7w / 7w. Reverse diagnostic with explicit context negation (`rises` ↔ `does not rise`).',
)
add_case(
    pair_id='C01e', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'An apple rests inside a wicker basket. Mia carries the basket into the kitchen.',
        'An apple rests beside a wicker basket. Mia carries the basket into the kitchen.',
    ],
    targets=[
        'The apple comes along.',
        'The apple does not come along.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='14w / 14w; 4w / 6w. Matched `target_negation` twin of `C01a` (`does not come along` vs. `stays behind`), holding contexts fixed.',
)
add_case(
    pair_id='C01f', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'An apple rests inside a wicker basket. Mia takes the basket into the kitchen.',
        'An apple rests beside a wicker basket. Mia takes the basket into the kitchen.',
    ],
    targets=[
        'The apple comes along.',
        'The apple stays behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. Matched `context_synonym` twin of `C01a` isolating `takes` vs. `carries`, holding targets fixed.',
)
add_case(
    pair_id='C01g', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.',
        'The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.',
    ],
    targets=[
        'The pear travels along.',
        'The plum travels along.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'distractor_location': 'beside', 'queried_object': 'pear', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'container': 'lunchbox', 'objects': ['pear', 'plum']}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'distractor_location': 'inside', 'queried_object': 'pear', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'container': 'lunchbox', 'objects': ['pear', 'plum']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Exact context word-bag swap (`pear` ↔ `plum`); distractor-first baseline order; paired with `C01h` and `C01i`.',
)
add_case(
    pair_id='C01h', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.',
        'The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.',
    ],
    targets=[
        'The plum stays behind.',
        'The pear stays behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'distractor_location': 'inside', 'queried_object': 'plum', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'container': 'lunchbox', 'objects': ['pear', 'plum']}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'distractor_location': 'beside', 'queried_object': 'plum', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'container': 'lunchbox', 'objects': ['pear', 'plum']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Matched `target_polarity` twin of `C01g`, querying which fruit stays behind on identical contexts.',
)
add_case(
    pair_id='C01i', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'The plum rests beside a lunchbox; the pear sits inside the lunchbox. Dan carries the lunchbox away.',
        'The pear rests beside a lunchbox; the plum sits inside the lunchbox. Dan carries the lunchbox away.',
    ],
    targets=[
        'The pear travels along.',
        'The pear stays behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'distractor_location': 'beside', 'queried_object': 'pear', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'container': 'lunchbox', 'objects': ['pear', 'plum']}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'distractor_location': 'inside', 'queried_object': 'pear', 'queried_outcome': 'moves', 'entities': {'agent': 'Dan', 'container': 'lunchbox', 'objects': ['pear', 'plum']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='C01g',
    review_note='17w / 17w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C01g`, holding `pear` fixed and flipping its outcome.',
)
add_case(
    pair_id='C01j', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'An apple rested inside a wicker basket. Mia carried the basket into the kitchen.',
        'An apple rested beside a wicker basket. Mia carried the basket into the kitchen.',
    ],
    targets=[
        'The apple came along.',
        'The apple stayed behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'beside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'container': 'wicker basket'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. Matched past-tense narrative twin of `C01a`.',
)
add_case(
    pair_id='C02a', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'A marble sits in a solid-bottom cup on a table. Ana lifts the cup up.',
        'A marble sits in a bottomless tube on a table. Ana lifts the tube up.',
    ],
    targets=[
        'The marble lifts up too.',
        'The marble stays on the table.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'content': 'marble', 'containers': ['solid-bottom cup', 'bottomless tube'], 'surface': 'table'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': False, 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'content': 'marble', 'containers': ['solid-bottom cup', 'bottomless tube'], 'surface': 'table'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 5w / 6w. Classic Hespos/Baillargeon solid-bottom container vs. bottomless tube lift contrast; paired with `C02c` and `C02e`.',
)
add_case(
    pair_id='C02b', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_reverse',
    contexts=[
        'A bolt sits inside a tin on a table. Leo picks up the tin; the bolt rises.',
        'A bolt sits inside a tin on a table. Leo picks up the tin; the bolt stays.',
    ],
    targets=[
        'The tin has a solid bottom.',
        'The tin has an open bottom.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'content_moved': True, 'queried_state': 'solid_bottom', 'entities': {'agent': 'Leo', 'content': 'bolt', 'container': 'tin', 'surface': 'table'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'content_moved': False, 'queried_state': 'solid_bottom', 'entities': {'agent': 'Leo', 'content': 'bolt', 'container': 'tin', 'surface': 'table'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 6w / 6w. Reverse diagnostic inferring container bottom integrity from vertical transport.',
)
add_case(
    pair_id='C02c', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'A marble sits in a solid-bottom cup on a table. The cup is lifted up by Ana.',
        'A marble sits in a bottomless tube on a table. The tube is lifted up by Ana.',
    ],
    targets=[
        'The marble lifts up too.',
        'The marble stays on the table.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'content': 'marble', 'containers': ['solid-bottom cup', 'bottomless tube'], 'surface': 'table'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': False, 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'content': 'marble', 'containers': ['solid-bottom cup', 'bottomless tube'], 'surface': 'table'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 5w / 6w. Matched passive-voice twin of `C02a`, holding targets fixed.',
)
add_case(
    pair_id='C02d', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_reverse',
    contexts=[
        'A bolt sits inside a tin on a table. Leo picks up the tin; the bolt rises.',
        'A bolt sits inside a tin on a table. Leo picks up the tin; the bolt does not rise.',
    ],
    targets=[
        'The tin has a solid bottom.',
        'The tin has an open bottom.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'content_moved': True, 'queried_state': 'solid_bottom', 'entities': {'agent': 'Leo', 'content': 'bolt', 'container': 'tin', 'surface': 'table'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'content_moved': False, 'queried_state': 'solid_bottom', 'entities': {'agent': 'Leo', 'content': 'bolt', 'container': 'tin', 'surface': 'table'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='17w / 19w; 6w / 6w. Reverse diagnostic with explicit context negation (`rises` ↔ `does not rise`).',
)
add_case(
    pair_id='C02e', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_rule',
    contexts=[
        'A marble sits in a solid-bottom cup on a table. Ana lifts the cup up.',
        'A marble sits in a bottomless tube on a table. Ana lifts the tube up.',
    ],
    targets=[
        'The marble comes along.',
        'The marble remains behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'content': 'marble', 'containers': ['solid-bottom cup', 'bottomless tube'], 'surface': 'table'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': False, 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'content': 'marble', 'containers': ['solid-bottom cup', 'bottomless tube'], 'surface': 'table'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 4w / 4w. Matched `target_synonym` twin of `C02a` (`comes along` / `remains behind` vs. `lifts up too` / `stays on the table`), holding contexts fixed.',
)
add_case(
    pair_id='C02f', family='containment_transport', skill_id='enclosure_and_transport', rule='enclosure_transport_pair_swap',
    contexts=[
        'On a desk, an open-ended sleeve surrounds the bead; a closed-bottom mug holds the button. Ana lifts both.',
        'On a desk, an open-ended sleeve surrounds the button; a closed-bottom mug holds the bead. Ana lifts both.',
    ],
    targets=[
        'The button rises while the bead stays down.',
        'The bead rises while the button stays down.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'solid_bottom_content': 'button', 'open_tube_content': 'bead', 'queried_riser': 'button', 'entities': {'agent': 'Ana', 'objects': ['button', 'bead'], 'containers': ['closed-bottom mug', 'open-ended sleeve'], 'surface': 'desk'}},
        {'unattached': True, 'container_lifted': True, 'solid_bottom_content': 'bead', 'open_tube_content': 'button', 'queried_riser': 'button', 'entities': {'agent': 'Ana', 'objects': ['button', 'bead'], 'containers': ['closed-bottom mug', 'open-ended sleeve'], 'surface': 'desk'}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='18w / 18w; 8w / 8w. Exact word-bag swap (`bead` ↔ `button`) in both contexts and 2-entity targets; distractor-first baseline order.',
)
add_case(
    pair_id='C03a', family='containment_transport', skill_id='enclosure_and_transport', rule='inverted_enclosure_motion',
    contexts=[
        'An upside-down mug covers a coin on a table. Eva slides the mug across the table.',
        'An upside-down mug covers a coin on a table. Eva lifts the mug straight up.',
    ],
    targets=[
        'The coin moves along.',
        'The coin stays put.',
    ],
    evidence=[
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'motion_type': 'lateral_slide', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'content': 'coin', 'container': 'upside-down mug', 'surface': 'table'}},
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'motion_type': 'vertical_lift', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'content': 'coin', 'container': 'upside-down mug', 'surface': 'table'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 15w; 4w / 4w. Directional enclosure transport: inverted walls carry horizontally across a flat table, but lack a floor for vertical lift; paired with `C03c` and `C03d`.',
)
add_case(
    pair_id='C03b', family='containment_transport', skill_id='enclosure_and_transport', rule='inverted_enclosure_motion_reverse',
    contexts=[
        'An inverted bowl covers a marble on a counter. Dan moves the bowl; the marble moves along.',
        'An inverted bowl covers a marble on a counter. Dan moves the bowl; the marble stays put.',
    ],
    targets=[
        'Dan slid the bowl flat across the counter.',
        'Dan lifted the bowl straight up.',
    ],
    evidence=[
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'content_moved': True, 'queried_motion': 'lateral_slide', 'entities': {'agent': 'Dan', 'content': 'marble', 'container': 'inverted bowl', 'surface': 'counter'}},
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'content_moved': False, 'queried_motion': 'lateral_slide', 'entities': {'agent': 'Dan', 'content': 'marble', 'container': 'inverted bowl', 'surface': 'counter'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 8w / 6w. Reverse diagnostic inferring lateral slide vs. vertical lift from whether the covered marble moved.',
)
add_case(
    pair_id='C03c', family='containment_transport', skill_id='enclosure_and_transport', rule='inverted_enclosure_motion',
    contexts=[
        'An upside-down mug covers a coin on a table. Eva slides the mug across the table.',
        'An upside-down mug covers a coin on a table. Eva lifts the mug straight up.',
    ],
    targets=[
        'The coin moves along.',
        'The coin does not move.',
    ],
    evidence=[
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'motion_type': 'lateral_slide', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'content': 'coin', 'container': 'upside-down mug', 'surface': 'table'}},
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'motion_type': 'vertical_lift', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'content': 'coin', 'container': 'upside-down mug', 'surface': 'table'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='16w / 15w; 4w / 5w. Matched `target_negation` twin of `C03a` (`does not move` vs. `stays put`), holding contexts fixed.',
)
add_case(
    pair_id='C03d', family='containment_transport', skill_id='enclosure_and_transport', rule='inverted_enclosure_motion',
    contexts=[
        'An upside-down mug covers a coin on a table. Eva pushes the mug across the table.',
        'An upside-down mug covers a coin on a table. Eva raises the mug straight up.',
    ],
    targets=[
        'The coin moves along.',
        'The coin stays put.',
    ],
    evidence=[
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'motion_type': 'lateral_slide', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'content': 'coin', 'container': 'upside-down mug', 'surface': 'table'}},
        {'inverted_over_object': True, 'resting_on_surface': True, 'unattached': True, 'motion_type': 'vertical_lift', 'queried_outcome': 'moves', 'entities': {'agent': 'Eva', 'content': 'coin', 'container': 'upside-down mug', 'surface': 'table'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 15w; 4w / 4w. Matched `context_synonym` twin of `C03a` (`pushes` / `raises` vs. `slides` / `lifts`), holding targets fixed.',
)
add_case(
    pair_id='C04a', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_rule',
    contexts=[
        'A jar holds beads, its lid screwed shut. Nia holds the jar upside down.',
        'A jar holds beads, its lid taken off. Nia holds the jar upside down.',
    ],
    targets=[
        'The beads stay inside.',
        'The beads fall out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'content': 'beads', 'container': 'jar', 'closure': 'lid'}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'content': 'beads', 'container': 'jar', 'closure': 'lid'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='14w / 14w; 4w / 4w. Unattached contents retained by closed lid vs. falling out when inverted in midair; paired with `C04c` and `C04e`.',
)
add_case(
    pair_id='C04b', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_reverse',
    contexts=[
        'When Cora holds a coin pouch upside down in midair, the coins stay inside the pouch.',
        'When Cora holds a coin pouch upside down in midair, the coins spill onto the floor.',
    ],
    targets=[
        'The pouch is zipped shut.',
        'The pouch is left unzipped.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'spilled': False, 'queried_state': 'sealed', 'entities': {'agent': 'Cora', 'content': 'coins', 'container': 'coin pouch', 'closure': 'zipper'}},
        {'unattached': True, 'held_upside_down': True, 'spilled': True, 'queried_state': 'sealed', 'entities': {'agent': 'Cora', 'content': 'coins', 'container': 'coin pouch', 'closure': 'zipper'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 5w / 5w. Reverse diagnostic on zipper/closure retention in a pocket/bag scene.',
)
add_case(
    pair_id='C04c', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_rule',
    contexts=[
        'A jar holds beads, its lid screwed shut. The jar is held upside down by Nia.',
        'A jar holds beads, its lid taken off. The jar is held upside down by Nia.',
    ],
    targets=[
        'The beads stay inside.',
        'The beads fall out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'content': 'beads', 'container': 'jar', 'closure': 'lid'}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'content': 'beads', 'container': 'jar', 'closure': 'lid'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Matched passive-voice twin of `C04a`, holding targets fixed.',
)
add_case(
    pair_id='C04d', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_reverse',
    contexts=[
        'When Cora holds a coin pouch upside down in midair, the coins spill out.',
        'When Cora holds a coin pouch upside down in midair, the coins do not spill out.',
    ],
    targets=[
        'The pouch is left unzipped.',
        'The pouch is zipped shut.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'spilled': True, 'queried_state': 'open', 'entities': {'agent': 'Cora', 'content': 'coins', 'container': 'coin pouch', 'closure': 'zipper'}},
        {'unattached': True, 'held_upside_down': True, 'spilled': False, 'queried_state': 'open', 'entities': {'agent': 'Cora', 'content': 'coins', 'container': 'coin pouch', 'closure': 'zipper'}},
    ],
    context_diff='negation', target_diff='concept swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='state_antonym', polarity_id='affirmative',
    review_note='14w / 16w; 5w / 5w. Reverse diagnostic with explicit context negation (`spill out` ↔ `do not spill out`).',
)
add_case(
    pair_id='C04e', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_rule',
    contexts=[
        'A jar holds beads, its lid screwed shut. Nia holds the jar upside down.',
        'A jar holds beads, its lid taken off. Nia holds the jar upside down.',
    ],
    targets=[
        'The beads do not fall out.',
        'The beads fall out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'content': 'beads', 'container': 'jar', 'closure': 'lid'}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Nia', 'content': 'beads', 'container': 'jar', 'closure': 'lid'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='14w / 14w; 6w / 4w. Matched `target_negation` twin of `C04a` (`do not fall out` vs. `stay inside`), holding contexts fixed.',
)
add_case(
    pair_id='C04f', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_rule',
    contexts=[
        'Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.',
        'Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.',
    ],
    targets=[
        'The tea pours out.',
        'The soup pours out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'distractor_sealed': True, 'queried_object': 'tea', 'queried_outcome': 'spills', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'distractor_sealed': False, 'queried_object': 'tea', 'queried_outcome': 'spills', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Exact context word-bag swap (`soup` ↔ `tea`); distractor-first baseline order; paired with `C04g`, `C04h`, and `C04i`.',
)
add_case(
    pair_id='C04g', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_rule',
    contexts=[
        'Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.',
        'Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.',
    ],
    targets=[
        'The soup remains inside.',
        'The tea remains inside.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'distractor_sealed': False, 'queried_object': 'soup', 'queried_outcome': 'stays', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'distractor_sealed': True, 'queried_object': 'soup', 'queried_outcome': 'stays', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Matched `target_polarity` twin of `C04f`, querying which liquid remains inside on identical contexts.',
)
add_case(
    pair_id='C04h', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_rule',
    contexts=[
        'Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.',
        'Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.',
    ],
    targets=[
        'The tea pours out while the soup remains inside.',
        'The soup pours out while the tea remains inside.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'distractor_sealed': True, 'queried_object': 'tea', 'queried_outcome': 'spills', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'distractor_sealed': False, 'queried_object': 'tea', 'queried_outcome': 'spills', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    source_pair_id='C04f',
    review_note='16w / 16w; 9w / 9w. Matched 2-entity exact-word-bag target swap twin of `C04f` (`soup` ↔ `tea`), holding contexts fixed.',
)
add_case(
    pair_id='C04i', family='containment_transport', skill_id='retention_and_release', rule='inversion_retention_rule',
    contexts=[
        'Cora turns two jars mouth down in midair: the soup jar sealed, the tea jar open.',
        'Cora turns two jars mouth down in midair: the tea jar sealed, the soup jar open.',
    ],
    targets=[
        'The tea pours out.',
        'The tea remains inside.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'distractor_sealed': True, 'queried_object': 'tea', 'queried_outcome': 'spills', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'distractor_sealed': False, 'queried_object': 'tea', 'queried_outcome': 'spills', 'entities': {'agent': 'Cora', 'objects': ['tea', 'soup'], 'containers': ['tea jar', 'soup jar']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='C04f',
    review_note='16w / 16w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C04f`, holding `tea` fixed and flipping its outcome.',
)
add_case(
    pair_id='C05a', family='containment_transport', skill_id='retention_and_release', rule='intact_wall_bottom_retention',
    contexts=[
        'Holding a solid metal cup in midair, Ben drops a small pebble into the cup.',
        'Holding an open-ended metal pipe in midair, Ben drops a small pebble into the pipe.',
    ],
    targets=[
        'The pebble stays inside.',
        'The pebble falls through.',
    ],
    evidence=[
        {'unattached': True, 'support_boundary_intact': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'content': 'pebble', 'containers': ['solid metal cup', 'open pipe']}},
        {'unattached': True, 'support_boundary_intact': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'content': 'pebble', 'containers': ['solid metal cup', 'open pipe']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 4w / 4w. Bottom integrity for catching/retaining dropped contents in midair; paired with `C05d` and `C05e`.',
)
add_case(
    pair_id='C05b', family='containment_transport', skill_id='retention_and_release', rule='intact_wall_bottom_retention',
    contexts=[
        'A crate holds cans, its side door latched shut. Lee tips the crate onto that side.',
        'A crate holds cans, its side door wide open. Lee tips the crate onto that side.',
    ],
    targets=[
        'The cans stay inside.',
        'The cans spill out.',
    ],
    evidence=[
        {'unattached': True, 'support_boundary_intact': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'content': 'cans', 'container': 'crate', 'closure': 'side door'}},
        {'unattached': True, 'support_boundary_intact': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'content': 'cans', 'container': 'crate', 'closure': 'side door'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Side-wall enclosure retention when tipped onto that side (`latched shut` closes the container wall, not the cans); paired with `C05c` and `C05f`.',
)
add_case(
    pair_id='C05c', family='containment_transport', skill_id='retention_and_release', rule='intact_wall_bottom_retention',
    contexts=[
        'A crate holds cans, its side door latched shut. The crate is tipped onto that side by Lee.',
        'A crate holds cans, its side door wide open. The crate is tipped onto that side by Lee.',
    ],
    targets=[
        'The cans stay inside.',
        'The cans spill out.',
    ],
    evidence=[
        {'unattached': True, 'support_boundary_intact': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'content': 'cans', 'container': 'crate', 'closure': 'side door'}},
        {'unattached': True, 'support_boundary_intact': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'content': 'cans', 'container': 'crate', 'closure': 'side door'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='18w / 18w; 4w / 4w. Matched passive-voice twin of `C05b`, holding targets fixed.',
)
add_case(
    pair_id='C05d', family='containment_transport', skill_id='retention_and_release', rule='intact_wall_bottom_retention',
    contexts=[
        'Holding a solid metal cup in midair, Ben tosses a small pebble into the cup.',
        'Holding an open-ended metal pipe in midair, Ben tosses a small pebble into the pipe.',
    ],
    targets=[
        'The pebble stays inside.',
        'The pebble falls through.',
    ],
    evidence=[
        {'unattached': True, 'support_boundary_intact': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'content': 'pebble', 'containers': ['solid metal cup', 'open pipe']}},
        {'unattached': True, 'support_boundary_intact': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'content': 'pebble', 'containers': ['solid metal cup', 'open pipe']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 4w / 4w. Matched `context_synonym` twin of `C05a` isolating `tosses` vs. `drops`, holding targets fixed.',
)
add_case(
    pair_id='C05e', family='containment_transport', skill_id='retention_and_release', rule='intact_wall_bottom_retention',
    contexts=[
        'Holding a solid metal cup in midair, Ben drops a small pebble into the cup.',
        'Holding an open-ended metal pipe in midair, Ben drops a small pebble into the pipe.',
    ],
    targets=[
        'The pebble remains caught.',
        'The pebble drops straight out.',
    ],
    evidence=[
        {'unattached': True, 'support_boundary_intact': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'content': 'pebble', 'containers': ['solid metal cup', 'open pipe']}},
        {'unattached': True, 'support_boundary_intact': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Ben', 'content': 'pebble', 'containers': ['solid metal cup', 'open pipe']}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='15w / 15w; 4w / 5w. Matched `target_synonym` twin of `C05a` (`remains caught` / `drops straight out` vs. `stays inside` / `falls through`), holding contexts fixed.',
)
add_case(
    pair_id='C05f', family='containment_transport', skill_id='retention_and_release', rule='intact_wall_bottom_retention',
    contexts=[
        'A crate held cans, its side door latched shut. Lee tipped the crate onto that side.',
        'A crate held cans, its side door wide open. Lee tipped the crate onto that side.',
    ],
    targets=[
        'The cans stayed inside.',
        'The cans spilled out.',
    ],
    evidence=[
        {'unattached': True, 'support_boundary_intact': True, 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'content': 'cans', 'container': 'crate', 'closure': 'side door'}},
        {'unattached': True, 'support_boundary_intact': False, 'queried_outcome': 'stays', 'entities': {'agent': 'Lee', 'content': 'cans', 'container': 'crate', 'closure': 'side door'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Matched past-tense narrative twin of `C05b`.',
)
add_case(
    pair_id='C06a', family='containment_transport', skill_id='retention_and_release', rule='container_content_asymmetry',
    contexts=[
        'An unattached stone rests inside an open bucket on the porch. Sam carries the bucket inside.',
        'An unattached stone rests inside an open bucket on the porch. Sam lifts the stone straight out.',
    ],
    targets=[
        'Both the stone and bucket move.',
        'The bucket stays on the porch.',
    ],
    evidence=[
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'moved_entity': 'container', 'queried_outcome': 'both_move', 'entities': {'agent': 'Sam', 'content': 'stone', 'container': 'open bucket', 'surface': 'porch'}},
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'moved_entity': 'content', 'queried_outcome': 'both_move', 'entities': {'agent': 'Sam', 'content': 'stone', 'container': 'open bucket', 'surface': 'porch'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 17w; 6w / 6w. Container-content asymmetry: moving the container carries the stone, while lifting the stone leaves the bucket behind; paired with `C06d`.',
)
add_case(
    pair_id='C06b', family='containment_transport', skill_id='retention_and_release', rule='container_content_asymmetry_reverse',
    contexts=[
        'An unattached mug sits inside a wide pot. When Mia lifts one straight up, both rise together.',
        'An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other stays down.',
    ],
    targets=[
        'Mia lifted the pot.',
        'Mia lifted the mug.',
    ],
    evidence=[
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'other_rose': True, 'queried_moved': 'container', 'entities': {'agent': 'Mia', 'content': 'mug', 'container': 'wide pot'}},
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'other_rose': False, 'queried_moved': 'container', 'entities': {'agent': 'Mia', 'content': 'mug', 'container': 'wide pot'}},
    ],
    context_diff='antonym', target_diff='variable swap', context_manipulation='outcome_swap',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 18w; 4w / 4w. Reverse diagnostic on container-vs.-content lifting asymmetry in a kitchen scene.',
)
add_case(
    pair_id='C06c', family='containment_transport', skill_id='retention_and_release', rule='container_content_asymmetry_reverse',
    contexts=[
        'An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other rises too.',
        'An unattached mug sits inside a wide pot. When Mia lifts one straight up, the other does not rise.',
    ],
    targets=[
        'Mia lifted the pot.',
        'Mia lifted the mug.',
    ],
    evidence=[
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'other_rose': True, 'queried_moved': 'container', 'entities': {'agent': 'Mia', 'content': 'mug', 'container': 'wide pot'}},
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'other_rose': False, 'queried_moved': 'container', 'entities': {'agent': 'Mia', 'content': 'mug', 'container': 'wide pot'}},
    ],
    context_diff='negation', target_diff='variable swap', context_manipulation='outcome_negation',
    inference_direction='reverse_diagnostic', context_entity_order='not_applicable', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 19w; 4w / 4w. Reverse diagnostic with explicit context negation (`rises too` ↔ `does not rise`).',
)
add_case(
    pair_id='C06d', family='containment_transport', skill_id='retention_and_release', rule='container_content_asymmetry',
    contexts=[
        'An unattached stone rests inside an open bucket on the porch. Sam carries the bucket inside.',
        'An unattached stone rests inside an open bucket on the porch. Sam lifts the stone straight out.',
    ],
    targets=[
        'Both the stone and bucket travel.',
        'The bucket remains on the porch.',
    ],
    evidence=[
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'moved_entity': 'container', 'queried_outcome': 'both_move', 'entities': {'agent': 'Sam', 'content': 'stone', 'container': 'open bucket', 'surface': 'porch'}},
        {'unattached': True, 'content_inside': True, 'bottom_solid': True, 'moved_entity': 'content', 'queried_outcome': 'both_move', 'entities': {'agent': 'Sam', 'content': 'stone', 'container': 'open bucket', 'surface': 'porch'}},
    ],
    context_diff='other', target_diff='concept swap', context_manipulation='action_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 17w; 6w / 6w. Matched `target_synonym` twin of `C06a` (`travel` / `remains` vs. `move` / `stays`), holding contexts fixed.',
)
add_case(
    pair_id='C07a', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_pair_swap',
    contexts=[
        'The steel coin sits hidden behind a box; the brass coin lies inside the box. Mia picks up the box.',
        'The brass coin sits hidden behind a box; the steel coin lies inside the box. Mia picks up the box.',
    ],
    targets=[
        'The brass coin rises while the steel coin is left behind.',
        'The steel coin rises while the brass coin is left behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'enclosed_object': 'brass coin', 'outside_object': 'steel coin', 'outside_relation': 'behind', 'queried_riser': 'brass coin', 'entities': {'agent': 'Mia', 'container': 'box', 'objects': ['brass coin', 'steel coin']}},
        {'unattached': True, 'container_lifted': True, 'enclosed_object': 'steel coin', 'outside_object': 'brass coin', 'outside_relation': 'behind', 'queried_riser': 'brass coin', 'entities': {'agent': 'Mia', 'container': 'box', 'objects': ['brass coin', 'steel coin']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 11w / 11w. Exact word-bag swap (`brass` ↔ `steel`) in both contexts and 2-entity targets; distractor-first (`hidden behind` vs. `inside`); paired with `C07d`.',
)
add_case(
    pair_id='C07b', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_rule',
    contexts=[
        "The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.",
        "The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.",
    ],
    targets=[
        'The key travels along.',
        'The ring travels along.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'distractor_location': 'touching_side', 'queried_object': 'key', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'container': 'closed bag', 'objects': ['key', 'ring']}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'touching_side', 'bottom_solid': True, 'distractor_location': 'inside', 'queried_object': 'key', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'container': 'closed bag', 'objects': ['key', 'ring']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 4w / 4w. Exact context word-bag swap (`ring` ↔ `key`); distractor-first dissociating outside contact from true enclosure; paired with `C07c` and `C07e`.',
)
add_case(
    pair_id='C07c', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_rule',
    contexts=[
        "The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.",
        "The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.",
    ],
    targets=[
        'The ring stays behind.',
        'The key stays behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'touching_side', 'bottom_solid': True, 'distractor_location': 'inside', 'queried_object': 'ring', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'container': 'closed bag', 'objects': ['key', 'ring']}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'distractor_location': 'touching_side', 'queried_object': 'ring', 'queried_outcome': 'stays', 'entities': {'agent': 'Ana', 'container': 'closed bag', 'objects': ['key', 'ring']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='18w / 18w; 4w / 4w. Matched `target_polarity` twin of `C07b`, querying which item stays behind on identical contexts.',
)
add_case(
    pair_id='C07d', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_pair_swap',
    contexts=[
        'The brass coin lies inside a box; the steel coin sits hidden behind the box. Mia picks up the box.',
        'The steel coin lies inside a box; the brass coin sits hidden behind the box. Mia picks up the box.',
    ],
    targets=[
        'The brass coin rises while the steel coin is left behind.',
        'The steel coin rises while the brass coin is left behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'enclosed_object': 'brass coin', 'outside_object': 'steel coin', 'outside_relation': 'behind', 'queried_riser': 'brass coin', 'entities': {'agent': 'Mia', 'container': 'box', 'objects': ['brass coin', 'steel coin']}},
        {'unattached': True, 'container_lifted': True, 'enclosed_object': 'steel coin', 'outside_object': 'brass coin', 'outside_relation': 'behind', 'queried_riser': 'brass coin', 'entities': {'agent': 'Mia', 'container': 'box', 'objects': ['brass coin', 'steel coin']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='exact_target_swap', polarity_id='affirmative',
    review_note='20w / 20w; 11w / 11w. Matched `clause_order` (`inside_first`) twin of `C07a` with identical word bag and targets.',
)
add_case(
    pair_id='C07e', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_rule',
    contexts=[
        "The ring touches the closed bag's side; the key rests inside the bag. Ana carries the bag away.",
        "The key touches the closed bag's side; the ring rests inside the bag. Ana carries the bag away.",
    ],
    targets=[
        'The key travels along.',
        'The key stays behind.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'distractor_location': 'touching_side', 'queried_object': 'key', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'container': 'closed bag', 'objects': ['key', 'ring']}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'touching_side', 'bottom_solid': True, 'distractor_location': 'inside', 'queried_object': 'key', 'queried_outcome': 'moves', 'entities': {'agent': 'Ana', 'container': 'closed bag', 'objects': ['key', 'ring']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='C07b',
    review_note='18w / 18w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `C07b`, holding `key` fixed and flipping its outcome.',
)
add_case(
    pair_id='C08a', family='containment_transport', skill_id='containment_cue_dissociation', rule='inversion_retention_rule',
    contexts=[
        'A deep sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
        'A shallow open jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
    ],
    targets=[
        'The marbles stay inside.',
        'The marbles fall out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'container_depth': 'deep', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'container_depth': 'shallow', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Aligned half of matched 1-jar competing-cue pair (`deep` agrees with `sealed` / retention).',
)
add_case(
    pair_id='C08b', family='containment_transport', skill_id='containment_cue_dissociation', rule='inversion_retention_rule',
    contexts=[
        'A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
        'A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
    ],
    targets=[
        'The marbles stay inside.',
        'The marbles fall out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'container_depth': 'shallow', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'container_depth': 'deep', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Conflicting twin of `C08a`: flips only `deep` ↔ `shallow` (`shallow sealed` retains; `deep open` spills); paired with `C08d` and `C08e`.',
)
add_case(
    pair_id='C08c', family='containment_transport', skill_id='containment_cue_dissociation', rule='inversion_retention_rule',
    contexts=[
        'Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.',
        'Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.',
    ],
    targets=[
        'Nuts spill from the olive tin.',
        'Nuts spill from the gold tin.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'container_depth': 'deep', 'distractor_sealed': True, 'distractor_depth': 'shallow', 'queried_object': 'olive tin', 'queried_outcome': 'spills', 'entities': {'agent': 'Dan', 'content': 'nuts', 'containers': ['olive tin', 'gold tin']}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'container_depth': 'deep', 'distractor_sealed': False, 'distractor_depth': 'shallow', 'queried_object': 'olive tin', 'queried_outcome': 'spills', 'entities': {'agent': 'Dan', 'content': 'nuts', 'containers': ['olive tin', 'gold tin']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 17w; 6w / 6w. Exact context word-bag swap (`olive` ↔ `gold`) crossing container depth against lid closure; paired with `C08f` and `C08g`.',
)
add_case(
    pair_id='C08d', family='containment_transport', skill_id='containment_cue_dissociation', rule='inversion_retention_rule',
    contexts=[
        'A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
        'A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
    ],
    targets=[
        'The marbles do not fall out.',
        'The marbles fall out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'container_depth': 'shallow', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'container_depth': 'deep', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='negated_outcome', polarity_id='negated',
    review_note='16w / 16w; 6w / 4w. Matched `target_negation` twin of `C08b` (`do not fall out` vs. `stay inside`), holding contexts fixed.',
)
add_case(
    pair_id='C08e', family='containment_transport', skill_id='containment_cue_dissociation', rule='inversion_retention_rule',
    contexts=[
        'A shallow sealed jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
        'A deep open jar holds unattached marbles. Eva lifts the jar and turns it upside down.',
    ],
    targets=[
        'The marbles remain inside.',
        'The marbles spill out.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'container_depth': 'shallow', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'container_depth': 'deep', 'queried_outcome': 'stays', 'entities': {'agent': 'Eva', 'content': 'marbles', 'container': 'jar', 'closure': 'lid'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='16w / 16w; 4w / 4w. Matched `target_synonym` twin of `C08b` (`remain inside` / `spill out` vs. `stay inside` / `fall out`), holding contexts fixed.',
)
add_case(
    pair_id='C08f', family='containment_transport', skill_id='containment_cue_dissociation', rule='inversion_retention_rule',
    contexts=[
        'Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.',
        'Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.',
    ],
    targets=[
        'Nuts stay in the gold tin.',
        'Nuts stay in the olive tin.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'container_depth': 'shallow', 'distractor_sealed': False, 'distractor_depth': 'deep', 'queried_object': 'gold tin', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'content': 'nuts', 'containers': ['olive tin', 'gold tin']}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'container_depth': 'shallow', 'distractor_sealed': True, 'distractor_depth': 'deep', 'queried_object': 'gold tin', 'queried_outcome': 'stays', 'entities': {'agent': 'Dan', 'content': 'nuts', 'containers': ['olive tin', 'gold tin']}},
    ],
    context_diff='variable swap', target_diff='variable swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='swapped',
    target_template_id='entity_selection', polarity_id='affirmative',
    review_note='17w / 17w; 6w / 6w. Matched `target_polarity` twin of `C08c`, querying which tin retains nuts on identical contexts.',
)
add_case(
    pair_id='C08g', family='containment_transport', skill_id='containment_cue_dissociation', rule='inversion_retention_rule',
    contexts=[
        'Dan flips two nut tins upside down: the deep olive tin open, the shallow gold tin sealed.',
        'Dan flips two nut tins upside down: the deep gold tin open, the shallow olive tin sealed.',
    ],
    targets=[
        'Nuts spill from the olive tin.',
        'Nuts stay in the olive tin.',
    ],
    evidence=[
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': False, 'container_depth': 'deep', 'distractor_sealed': True, 'distractor_depth': 'shallow', 'queried_object': 'olive tin', 'queried_outcome': 'spills', 'entities': {'agent': 'Dan', 'content': 'nuts', 'containers': ['olive tin', 'gold tin']}},
        {'unattached': True, 'held_upside_down': True, 'lid_sealed': True, 'container_depth': 'deep', 'distractor_sealed': False, 'distractor_depth': 'shallow', 'queried_object': 'olive tin', 'queried_outcome': 'spills', 'entities': {'agent': 'Dan', 'content': 'nuts', 'containers': ['olive tin', 'gold tin']}},
    ],
    context_diff='variable swap', target_diff='concept swap', context_manipulation='role_swap',
    inference_direction='forward', context_entity_order='swapped', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    source_pair_id='C08c',
    review_note='17w / 17w; 6w / 6w. Matched `(ctx_wb, tgt_concept)` twin of `C08c`, holding `olive tin` fixed and flipping its outcome.',
)
add_case(
    pair_id='C09a', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_rule',
    contexts=[
        'A ball sits inside a big solid-bottom bin on the floor. Leo lifts the bin straight up.',
        'A ball sits inside a small bottomless bin on the floor. Leo lifts the bin straight up.',
    ],
    targets=[
        'The ball rises too.',
        'The ball stays down.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'container_size': 'big', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'content': 'ball', 'container': 'bin', 'surface': 'floor'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': False, 'container_size': 'small', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'content': 'ball', 'container': 'bin', 'surface': 'floor'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Aligned half of matched 1-bin competing-cue pair (`big` agrees with `solid-bottom` / carrying).',
)
add_case(
    pair_id='C09b', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_rule',
    contexts=[
        'A ball sits inside a small solid-bottom bin on the floor. Leo lifts the bin straight up.',
        'A ball sits inside a big bottomless bin on the floor. Leo lifts the bin straight up.',
    ],
    targets=[
        'The ball rises too.',
        'The ball stays down.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'container_size': 'small', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'content': 'ball', 'container': 'bin', 'surface': 'floor'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': False, 'container_size': 'big', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'content': 'ball', 'container': 'bin', 'surface': 'floor'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Conflicting twin of `C09a`: flips only `big` ↔ `small` (`small solid-bottom` carries; `big bottomless` leaves behind); paired with `C09d`.',
)
add_case(
    pair_id='C09c', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_rule',
    contexts=[
        'An apple sits inside a small closed-bottom bowl on a desk. Mia lifts the bowl straight up.',
        'An apple sits inside a big box missing its bottom on a desk. Mia lifts the box straight up.',
    ],
    targets=[
        'The apple rises too.',
        'The apple remains on the desk.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'container_size': 'small', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'containers': ['small closed-bottom bowl', 'large open-bottom box'], 'surface': 'desk'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': False, 'container_size': 'large', 'queried_outcome': 'moves', 'entities': {'agent': 'Mia', 'content': 'apple', 'containers': ['small closed-bottom bowl', 'large open-bottom box'], 'surface': 'desk'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 19w; 4w / 6w. Clean 1-object conflicting contrast in an office scene: the small closed-bottom bowl lifts the apple while the big box missing its bottom leaves it behind.',
)
add_case(
    pair_id='C09d', family='containment_transport', skill_id='containment_cue_dissociation', rule='enclosure_transport_rule',
    contexts=[
        'A ball sits inside a small solid-bottom bin on the floor. Leo raises the bin straight up.',
        'A ball sits inside a big open-bottom bin on the floor. Leo raises the bin straight up.',
    ],
    targets=[
        'The ball rises too.',
        'The ball stays down.',
    ],
    evidence=[
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': True, 'container_size': 'small', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'content': 'ball', 'container': 'bin', 'surface': 'floor'}},
        {'unattached': True, 'container_lifted': True, 'content_location': 'inside', 'bottom_solid': False, 'container_size': 'big', 'queried_outcome': 'moves', 'entities': {'agent': 'Leo', 'content': 'ball', 'container': 'bin', 'surface': 'floor'}},
    ],
    context_diff='antonym', target_diff='concept swap', context_manipulation='state_swap',
    inference_direction='forward', context_entity_order='not_applicable', target_entity_order='not_applicable',
    target_template_id='outcome_antonym', polarity_id='affirmative',
    review_note='17w / 17w; 4w / 4w. Matched `context_synonym` twin of `C09b` (`raises` / `open-bottom` vs. `lifts` / `bottomless`), holding targets fixed.',
)


def scene_for_pair(pair_id):
    matches = [scene for scene, (_, ids) in SCENES.items() if pair_id in ids]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one scene assignment for {pair_id}")
    return matches[0]


def subscenario_for_scene(scene):
    return SCENE_SUBSCENARIOS.get(scene)


def word_count(text):
    return len(text.split())


def normalized_word_bag(text):
    tokens = [tok.strip(".,!?;:\"'").lower() for tok in text.split()]
    return Counter(tok for tok in tokens if tok)


def _monotone_rel(*rels):
    valid = ("less", "equal", "greater")
    assert all(r in valid for r in rels), f"Invalid relation in {rels}"
    if all(r == "equal" for r in rels):
        return "equal"
    if all(r in ("greater", "equal") for r in rels):
        return "greater"
    if all(r in ("less", "equal") for r in rels):
        return "less"
    raise AssertionError(f"Undetermined monotone combination: {rels}")


def contrast_design(item):
    """Separate semantic contrast designs from their equivalent linguistic renderings."""
    design = item["context_manipulation"] + "__" + item["TargetDiff"].replace(" ", "_")
    if item.get("target_template_id") == "exact_target_swap":
        design += "__exact"
    ev = item["evidence"][0] if "evidence" in item else item["gold1"]["evidence"]
    # Separate aligned vs. conflicting cue conditions on cue-alignment scenes.
    if "supporter_weight" in ev and "distractor_weight" in ev:
        aligned = ev["supporter_weight"] == "heavy"
        design += "__aligned" if aligned else "__conflicting"
    elif "linked_proximity" in ev and "unlinked_proximity" in ev:
        aligned = ev["linked_proximity"] == "near"
        design += "__aligned" if aligned else "__conflicting"
    elif "left_size_rel" in ev and "left_mass_rel" in ev:
        aligned = ev["left_size_rel"] == ev["left_mass_rel"]
        design += "__aligned" if aligned else "__conflicting"
    elif ev.get("mass_profile") == "uniform" and ev.get("material_weight") in ("heavy", "light"):
        aligned = (ev["portion_on_support"] == "past_edge") == (ev["material_weight"] == "heavy")
        design += "__aligned" if aligned else "__conflicting"
    elif "container_depth" in ev and "distractor_depth" not in ev:
        aligned = (ev["lid_sealed"] is True) == (ev["container_depth"] == "deep")
        design += "__aligned" if aligned else "__conflicting"
    elif "container_size" in ev and ev["container_size"] in ("big", "small"):
        # Only on bin_size_vs_bottom_lift where aligned (big solid) contrasts with conflicting (small solid).
        pid = item["pair_id"]
        if pid.startswith("C09") and pid != "C09c":
            aligned = (ev["bottom_solid"] is True) == (ev["container_size"] == "big")
            design += "__aligned" if aligned else "__conflicting"
    return design


def supports_first(rule, e):
    """Evaluate a deterministic 1-step physical rule on structured pair evidence."""
    assert isinstance(e.get("entities"), dict) and e["entities"], f"Missing structured entities in {rule}"

    # -------------------- Family 1: gravity_support --------------------
    if rule == "bottom_up_lift_coupling":
        assert e["unattached"] is True and e["lifted_level"] is True
        assert e["moved_object"] in (e["top_object"], e["bottom_object"])
        top_moves = e["moved_object"] == e["bottom_object"]
        assert e["queried_outcome"] in ("moves", "stays")
        return top_moves if e["queried_outcome"] == "moves" else (not top_moves)

    if rule == "bottom_up_lift_reverse":
        assert e["unattached"] is True and e["lifted_level"] is True
        objs = e["objects"]
        assert len(objs) == 2 and e["moved_object"] in objs
        other = objs[1] if e["moved_object"] == objs[0] else objs[0]
        # Lifting bottom level moves top; lifting top leaves bottom down.
        top_obj = other if e["other_moved"] else e["moved_object"]
        bottom_obj = e["moved_object"] if e["other_moved"] else other
        assert e["queried_relation"] in ("top", "bottom")
        return (top_obj if e["queried_relation"] == "top" else bottom_obj) == e["queried_object"]

    if rule == "tilt_asymmetry":
        assert e["flat_rimless_trays"] is True
        assert e["unattached"] is True and e["smooth_surfaces"] is True
        assert e["tilted_object"] in (e["top_object"], e["bottom_object"])
        return e["tilted_object"] == e["bottom_object"]

    if rule == "tilt_asymmetry_reverse":
        assert e["flat_rimless_trays"] is True
        assert e["unattached"] is True and e["smooth_surfaces"] is True
        objs = e["objects"]
        assert len(objs) == 2 and e["tilted_object"] in objs
        other = objs[1] if e["tilted_object"] == objs[0] else objs[0]
        top_obj = other if e["other_slid"] else e["tilted_object"]
        bottom_obj = e["tilted_object"] if e["other_slid"] else other
        assert e["queried_relation"] in ("top", "bottom")
        return (top_obj if e["queried_relation"] == "top" else bottom_obj) == e["queried_object"]

    if rule == "support_geometry_release":
        assert e["unattached"] is True
        # Deliberately ignores side_contact_distractor, underneath_air_gap_object,
        # supporter_weight, and distractor_weight.
        valid_support = e["support_type"] in ("underneath_contact", "leaning_prop", "wedged_prop", "bridge_end")
        stays_supported = valid_support and (not e["support_removed"])
        assert e["queried_outcome"] in ("stays", "drops")
        return stays_supported if e["queried_outcome"] == "stays" else (not stays_supported)

    if rule == "support_geometry_pair_swap":
        assert e["unattached"] is True
        assert e["supported_object"] != e["unsupported_object"]
        return e["supported_object"] == e["queried_supported"]

    if rule == "support_geometry_reverse":
        assert e["unattached"] is True
        cands = e["candidates"]
        assert len(cands) == 2
        if "known_supporter" in e:
            supporter = e["known_supporter"]
            distractor = cands[1] if supporter == cands[0] else cands[0]
            removed = supporter if e["target_dropped"] else distractor
            left_behind = distractor if removed == supporter else supporter
            assert e["queried_role"] in ("removed", "left_behind")
            return (removed if e["queried_role"] == "removed" else left_behind) == e["queried_object"]
        removed = e["removed_object"]
        assert removed in cands
        other = cands[1] if removed == cands[0] else cands[0]
        supporter = removed if e["target_dropped"] else other
        assert e["queried_role"] == "supporter"
        return supporter == e["queried_object"]

    if rule == "bridge_end_drop":
        assert e["uniform_plank"] is True
        assert e["removed_support"] in (e["left_support"], e["right_support"])
        dropped_end = "left" if e["removed_support"] == e["left_support"] else "right"
        assert e["queried_end"] in ("left", "right")
        assert e["queried_state"] in ("drops", "supported")
        return (dropped_end == e["queried_end"]) if e["queried_state"] == "drops" else (dropped_end != e["queried_end"])

    # -------------------- Family 2: attachment_and_contact --------------------
    if rule == "attached_motion_coupling":
        assert e["driver_moved"] is True
        # Deliberately ignores touching_only_objects, distance_gap, linked_proximity, unlinked_proximity.
        moves = e["queried_object"] in e["attached_objects"]
        assert e["queried_outcome"] in ("moves", "stays")
        return moves if e["queried_outcome"] == "moves" else (not moves)

    if rule == "attached_motion_reverse":
        assert e["driver_moved"] is True
        if "followed_object" in e:
            assert e["followed_object"] != e["stayed_object"]
            return e["followed_object"] == e["queried_attached"]
        assert e["queried_state"] in ("attached", "unattached")
        return e["object_followed"] if e["queried_state"] == "attached" else (not e["object_followed"])

    if rule == "attachment_against_gravity":
        assert e["gravity_unopposed"] is True
        stays = e["queried_object"] in e["fastened_objects"]
        assert e["queried_outcome"] in ("stays", "falls")
        return stays if e["queried_outcome"] == "stays" else (not stays)

    if rule == "attachment_against_gravity_reverse":
        assert e["gravity_unopposed"] is True
        assert e["stayed_object"] != e["dropped_object"]
        return e["stayed_object"] == e["queried_fastened"]

    # -------------------- Family 3: stability_and_balance --------------------
    if rule == "overhang_stability":
        prof = e["mass_profile"]
        if prof == "uniform":
            # Deliberately ignores material_weight.
            if "portion_on_support" in e:
                assert e["portion_on_support"] in ("most", "past_edge")
                stays = e["portion_on_support"] == "most"
            else:
                assert e["remaining_support"] in ("center_and_one_end", "center_only", "one_end_only")
                stays = e["remaining_support"] in ("center_and_one_end", "center_only")
        elif prof == "weighted_plank":
            # Deliberately ignores distractor_light_load.
            assert e["load_end"] in ("supported_end", "overhanging_end")
            stays = e["load_end"] == "supported_end"
        elif prof == "heavy_end_loaded":
            # Deliberately ignores longer_visual_end_position.
            assert e["heavy_end_position"] in ("on_support", "past_edge")
            stays = e["heavy_end_position"] == "on_support"
        else:
            raise AssertionError(f"Unknown mass_profile: {prof}")
        assert e["queried_outcome"] in ("stays", "falls")
        return stays if e["queried_outcome"] == "stays" else (not stays)

    if rule == "overhang_stability_reverse":
        prof = e["mass_profile"]
        fell = e["fell"]
        assert isinstance(fell, bool)
        if prof == "uniform":
            assert e["queried_state"] in ("most_on_support", "most_past_edge")
            return (not fell) if e["queried_state"] == "most_on_support" else fell
        if prof == "weighted_plank":
            assert e["queried_state"] in ("load_on_supported_end", "load_on_overhanging_end")
            return (not fell) if e["queried_state"] == "load_on_supported_end" else fell
        if prof == "heavy_end_loaded":
            # Deliberately ignores visual_overhang.
            assert e["queried_state"] in ("heavy_end_on_support", "heavy_end_past_edge")
            return (not fell) if e["queried_state"] == "heavy_end_on_support" else fell
        raise AssertionError(f"Unknown mass_profile: {prof}")

    if rule == "seesaw_torque_balance":
        assert e["centered_fulcrum"] is True
        # Deliberately ignores left_size_rel.
        torque_rel = _monotone_rel(e["left_mass_rel"], e["left_dist_rel"])
        assert torque_rel in ("greater", "less")
        dropped_side = "left" if torque_rel == "greater" else "right"
        assert e["queried_side"] in ("left", "right")
        assert e["queried_outcome"] in ("drops", "rises")
        return (dropped_side == e["queried_side"]) if e["queried_outcome"] == "drops" else (dropped_side != e["queried_side"])

    if rule == "seesaw_torque_reverse":
        assert e["centered_fulcrum"] is True
        assert e["dropped_side"] in ("left", "right")
        assert e["equal_factor"] in ("distance", "mass")
        # Deliberately ignores left_size_rel.
        greater_side = e["dropped_side"]
        assert e["queried_side"] in ("left", "right")
        if e["queried_relation"] in ("heavier", "farther"):
            return greater_side == e["queried_side"]
        if e["queried_relation"] in ("lighter", "closer"):
            return greater_side != e["queried_side"]
        raise AssertionError(f"Unknown queried_relation: {e['queried_relation']}")

    if rule == "pedestal_center_load":
        assert e["rests_freely"] is True
        assert e["narrow_center_pedestal"] is True and e["light_top"] is True and e["heavy_load"] is True
        assert e["load_position"] in ("center", "edge")
        stays = e["load_position"] == "center"
        assert e["queried_outcome"] in ("stays", "tips")
        return stays if e["queried_outcome"] == "stays" else (not stays)

    if rule == "pedestal_center_load_reverse":
        assert e["narrow_center_pedestal"] is True and e["light_top"] is True and e["heavy_load"] is True
        assert isinstance(e["tipped"], bool)
        assert e["queried_position"] in ("center", "edge")
        return (not e["tipped"]) if e["queried_position"] == "center" else e["tipped"]

    if rule == "comparative_stability_rule":
        assert e["identical_objects"] is True
        # Wider base increases stability; higher COM decreases stability.
        com_inv = {"less": "greater", "equal": "equal", "greater": "less"}[e["subject_com_height_rel"]]
        stability_rel = _monotone_rel(e["subject_base_width_rel"], com_inv)
        assert stability_rel in ("greater", "less")
        if e["queried_property"] == "harder_to_tip":
            return stability_rel == "greater"
        if e["queried_property"] in ("easier_to_tip", "tips_first"):
            return stability_rel == "less"
        raise AssertionError(f"Unknown queried_property: {e['queried_property']}")

    # -------------------- Family 4: containment_transport --------------------
    if rule == "enclosure_transport_rule":
        assert e["unattached"] is True and e["container_lifted"] is True
        # Deliberately ignores container_size and distractor_location.
        moves = (e["content_location"] == "inside") and (e["bottom_solid"] is True)
        assert e["queried_outcome"] in ("moves", "stays")
        return moves if e["queried_outcome"] == "moves" else (not moves)

    if rule == "enclosure_transport_reverse":
        assert e["unattached"] is True and e["container_lifted"] is True
        assert isinstance(e["content_moved"], bool)
        assert e["queried_state"] in ("inside", "solid_bottom")
        return e["content_moved"]

    if rule == "enclosure_transport_pair_swap":
        assert e["unattached"] is True and e["container_lifted"] is True
        riser = e.get("solid_bottom_content") or e.get("enclosed_object")
        non_riser = e.get("open_tube_content") or e.get("outside_object")
        assert riser and non_riser and riser != non_riser
        return riser == e["queried_riser"]

    if rule == "inverted_enclosure_motion":
        assert e["inverted_over_object"] is True and e["resting_on_surface"] is True and e["unattached"] is True
        assert e["motion_type"] in ("lateral_slide", "vertical_lift")
        moves = e["motion_type"] == "lateral_slide"
        assert e["queried_outcome"] in ("moves", "stays")
        return moves if e["queried_outcome"] == "moves" else (not moves)

    if rule == "inverted_enclosure_motion_reverse":
        assert e["inverted_over_object"] is True and e["resting_on_surface"] is True and e["unattached"] is True
        assert isinstance(e["content_moved"], bool)
        assert e["queried_motion"] in ("lateral_slide", "vertical_lift")
        return e["content_moved"] if e["queried_motion"] == "lateral_slide" else (not e["content_moved"])

    if rule == "inversion_retention_rule":
        assert e["unattached"] is True and e["held_upside_down"] is True
        # Deliberately ignores container_depth and distractor_depth.
        stays = e["lid_sealed"] is True
        assert e["queried_outcome"] in ("stays", "spills")
        return stays if e["queried_outcome"] == "stays" else (not stays)

    if rule == "inversion_retention_reverse":
        assert e["unattached"] is True and e["held_upside_down"] is True
        assert isinstance(e["spilled"], bool)
        assert e["queried_state"] in ("sealed", "open")
        return (not e["spilled"]) if e["queried_state"] == "sealed" else e["spilled"]

    if rule == "intact_wall_bottom_retention":
        assert e["unattached"] is True
        stays = e["support_boundary_intact"] is True
        assert e["queried_outcome"] in ("stays", "drops_out")
        return stays if e["queried_outcome"] == "stays" else (not stays)

    if rule == "container_content_asymmetry":
        assert e["unattached"] is True and e["content_inside"] is True and e["bottom_solid"] is True
        assert e["moved_entity"] in ("container", "content")
        both_move = e["moved_entity"] == "container"
        assert e["queried_outcome"] in ("both_move", "container_stays")
        return both_move if e["queried_outcome"] == "both_move" else (not both_move)

    if rule == "container_content_asymmetry_reverse":
        assert e["unattached"] is True and e["content_inside"] is True and e["bottom_solid"] is True
        assert isinstance(e["other_rose"], bool)
        assert e["queried_moved"] in ("container", "content")
        return e["other_rose"] if e["queried_moved"] == "container" else (not e["other_rose"])

    raise ValueError(f"Unknown rule: {rule}")


def lexicon_inventory(rows):
    """Summarize tracked agents, physical objects/entities, and control coverage per family."""
    agents_all = set()
    objects_all = set()
    by_family = {}
    for fam in VALID_FAMILIES:
        fam_rows = [r for r in rows if r["family"] == fam]
        fam_agents = set()
        fam_objects = set()
        for r in fam_rows:
            ents = r["gold1"]["evidence"].get("entities", {})
            if ents.get("agent"):
                fam_agents.add(ents["agent"])
                agents_all.add(ents["agent"])
            for k, v in ents.items():
                if k == "agent":
                    continue
                if isinstance(v, list):
                    for item in v:
                        fam_objects.add(item)
                        objects_all.add(item)
                elif isinstance(v, str):
                    fam_objects.add(v)
                    objects_all.add(v)
        by_family[fam] = dict(
            pairs=len(fam_rows),
            scenes=len({r["scenario_group_id"] for r in fam_rows}),
            unique_agents=len(fam_agents),
            unique_entities=len(fam_objects),
            agents=sorted(fam_agents),
            entities=sorted(fam_objects),
        )
    return dict(
        unique_agents_total=len(agents_all),
        unique_entities_total=len(objects_all),
        agents=sorted(agents_all),
        by_family=by_family,
    )


# These targets assert two simultaneous facts, each with an explicit subject.
# Keep this list reviewed rather than transforming every occurrence of "while".
CLAUSE_SOURCES = (
    "G03f", "G05c", "G06e",
    "A01f", "A02e", "A02f", "A02g", "A05g", "A11c",
    "B04a", "B04e", "B07a", "B07b", "B07e", "B07g",
    "C02f", "C04h", "C07a", "C07d",
)


def reverse_outcomes(text):
    first, second = text.removesuffix(".").split(" while ")
    # Leave possessive names such as Eli's and Cora's capitalized.
    if first.startswith("The "):
        first = "the " + first[4:]
    return second[0].upper() + second[1:] + " while " + first + "."


def _add_target_controls():
    originals = {case["pair_id"]: case for case in CASES}
    twins = {pid: pid + "_rev" for pid in CLAUSE_SOURCES}
    for pid, twin in twins.items():
        case = originals[pid]
        scene = scene_for_pair(pid)
        skill, ids = SCENES[scene]
        SCENES[scene] = (skill, (*ids, twin))
        CASES.append(dict(case, pair_id=twin, source_pair_id=pid,
                          targets=[reverse_outcomes(t) for t in case["targets"]],
                          review_note=f"Same outcomes as {pid}, with the second clause first in both targets."))
        ANNOTATIONS[twin] = ANNOTATIONS[pid].copy()
        # Preserve the existing tense, context order and cue comparisons in both orders.
        controls = CONTROLS.get(pid, {}).copy()
        links = controls.pop("matched_pair_ids", [])
        if "matched_pair_id" in controls:
            links = [controls.pop("matched_pair_id")]
        CONTROLS[pid] = dict(controls, target_clause_order="original", matched_pair_ids=[*links, twin])
        CONTROLS[twin] = dict(controls, target_clause_order="reversed",
                              matched_pair_ids=[*(twins[x] for x in links), pid])


_add_target_controls()


def validate(rows):
    if not rows:
        raise ValueError("Expected non-empty rows")
    seen_ids = set()
    seen_tuples = set()
    by_id = {}
    for row in rows:
        pid = row["pair_id"]
        if pid in seen_ids:
            raise ValueError(f"Duplicate pair_id: {pid}")
        seen_ids.add(pid)
        by_id[pid] = row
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
        if row.get("reasoning_type") not in VALID_REASONING_TYPES:
            raise ValueError(f"Unknown reasoning_type in {pid}: {row.get('reasoning_type')}")
        if row.get("inference_status") not in VALID_INFERENCE_STATUSES:
            raise ValueError(f"Unknown inference_status in {pid}: {row.get('inference_status')}")
        if row.get("cue_design") not in VALID_CUE_DESIGNS:
            raise ValueError(f"Unknown cue_design in {pid}: {row.get('cue_design')}")
        if [row["correct_target_for_context1"], row["correct_target_for_context2"]] != ["Target1", "Target2"]:
            raise ValueError(f"Expected C1/T1 and C2/T2 alignment in {pid}")

        c1, c2 = row["Context1"], row["Context2"]
        t1, t2 = row["Target1"], row["Target2"]
        if c1 == c2 or t1 == t2:
            raise ValueError(f"Identical contexts or targets in {pid}")
        if any(ch.isdigit() for ch in (c1 + c2 + t1 + t2)):
            raise ValueError(f"Digits are disallowed in qualitative support_and_coupling suite ({pid})")
        if re.search(r"\bloose\b", " ".join((c1, c2, t1, t2)), re.I):
            raise ValueError(f"Ambiguous bare 'loose' disallowed in {pid}")

        c1_w, c2_w = word_count(c1), word_count(c2)
        t1_w, t2_w = word_count(t1), word_count(t2)
        if row["context1_words"] != c1_w or row["context2_words"] != c2_w:
            raise ValueError(f"Recorded context word counts mismatch in {pid}")
        if row["target1_words"] != t1_w or row["target2_words"] != t2_w:
            raise ValueError(f"Recorded target word counts mismatch in {pid}")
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
        if row["ContextDiff"] == "negation":
            if not any(re.search(r"\bnot\b", s, re.I) for s in (c1, c2)):
                raise ValueError(f"Context negation must contain explicit 'not' in {pid}")
        if row["target_template_id"] == "exact_target_swap":
            if row["TargetDiff"] != "variable swap":
                raise ValueError(f"exact_target_swap requires TargetDiff='variable swap' in {pid}")
            if normalized_word_bag(t1) != normalized_word_bag(t2):
                raise ValueError(f"exact_target_swap must preserve target word bag in {pid}: {t1!r} vs {t2!r}")
        if row["target_template_id"] == "negated_outcome":
            if not any(re.search(r"\bnot\b", s, re.I) for s in (t1, t2)):
                raise ValueError(f"negated_outcome target must contain explicit 'not' in {pid}")

        if not supports_first(row["rule"], row["gold1"]["evidence"]):
            raise ValueError(f"gold1 does not support Target1 in {pid}")
        if supports_first(row["rule"], row["gold2"]["evidence"]):
            raise ValueError(f"gold2 unexpectedly supports Target1 in {pid}")

        key = (c1, c2, t1, t2)
        if key in seen_tuples:
            raise ValueError(f"Duplicate pair tuple in {pid}")
        seen_tuples.add(key)

    for pid in CLAUSE_SOURCES:
        twin = by_id.get(pid + "_rev")
        if twin is None:
            continue
        parent = by_id.get(pid)
        if parent is None or twin.get("source_pair_id") != pid:
            raise ValueError(f"Missing target clause source for {pid}")
        for key in ("Context1", "Context2", "contrast_design_id", "gold1", "gold2"):
            if twin[key] != parent[key]:
                raise ValueError(f"Target clause control changed {key} for {pid}")
        for key in ("Target1", "Target2"):
            if twin[key] != reverse_outcomes(parent[key]):
                raise ValueError(f"Incorrect target clause order in {pid} control")

    # Check matched control symmetry across the full dataset
    if len(rows) == len(CASES):
        for row in rows:
            pid = row["pair_id"]
            refs = []
            if "matched_pair_id" in row:
                refs = [row["matched_pair_id"]]
            elif "matched_pair_ids" in row:
                refs = list(row["matched_pair_ids"])
            for other in refs:
                if other not in by_id:
                    raise ValueError(f"Unknown matched_pair_id {other} in {pid}")
                o_row = by_id[other]
                o_refs = [o_row["matched_pair_id"]] if "matched_pair_id" in o_row else list(o_row.get("matched_pair_ids", []))
                if pid not in o_refs:
                    raise ValueError(f"Asymmetric matched_pair reference between {pid} and {other}")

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
        assert judgments == [True, False], f"Expected [True, False] gold order for {c['pair_id']}, got {judgments}"
        c1, c2 = c["contexts"][0], c["contexts"][1]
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
            gold1=dict(evidence=c["evidence"][0], correct_target="Target1"),
            gold2=dict(evidence=c["evidence"][1], correct_target="Target2"),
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
        f"# Physical relations — support and coupling ({len(rows)} minimal pairs)",
        "",
        "Tests 1-step fundamental **gravity support, mechanical attachment, stability/balance, and containment/transport** "
        "plus crossed-cue property dissociation without multi-hop chains, digits, or ambiguous bare `loose`.",
        "",
        f"Implements **{len(families)} principles (`family`)**, **{len({r['skill_id'] for r in rows})} skills**, "
        f"**{len({r['subscenario_id'] for r in rows})} sub-scenarios**, "
        f"and **{scenarios} scenes (`scenario_group_id`)**, "
        f"with {min(variant_counts.values())}–{max(variant_counts.values())} wording/contrast variants per scenario.",
        f"Constraints: contexts <= {MAX_CONTEXT_WORDS} words (|C1-C2| <= {MAX_CONTEXT_WORD_DIFF}), "
        f"targets <= {MAX_TARGET_WORDS} words (|T1-T2| <= {MAX_TARGET_WORD_DIFF}), qualitative only (no digits).",
        "",
        "Context1 supports Target1; Context2 supports Target2. Human wording review is pending.",
        "See the [annotation guide](../../ANNOTATIONS.md) for the diagnostic reasoning, support and cue labels.",
        "",
        f"## Active principles ({len(families)})",
        "",
        "| Principle (`family`) | What it tests | Sub-scenarios | Scenarios | Pairs |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for family, family_rows in families.items():
        fam_subs = sorted({r["subscenario_id"] for r in family_rows})
        fam_scenarios = sorted({r["scenario_group_id"] for r in family_rows})
        lines.append(
            f"| `{family}` | {FAMILY_DESCRIPTIONS[family]} | {len(fam_subs)} | {len(fam_scenarios)} | {len(family_rows)} |"
        )
    lines += [
        "",
        "## Skill weighting",
        "",
        "Equal family weights (1/4 each), then equal skills within each family, then equal sub-scenarios within each skill, "
        "then equal everyday scenes within each sub-scenario, then equal contrast designs within each scene, "
        "then equal paired variants within each design. Both directional judgments receive equal weight; ties are incorrect.",
        "",
        "| Family | Skill | What it tests | Sub-scenarios | Scenes | Pairs | Share of score |",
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
            meta = (
                f"skill=`{row['skill_id']}` | "
                f"sub=`{row['subscenario_id']}` | `{row['scenario_group_id']}` | "
                f"design=`{row['contrast_design_id']}` | "
                f"ContextDiff=`{row['ContextDiff']}` | "
                f"TargetDiff=`{row['TargetDiff']}` | "
                f"manip=`{row['context_manipulation']}` | "
                f"dir=`{row['inference_direction']}` | "
                f"words=C:{row['context1_words']}/{row['context2_words']}, T:{row['target1_words']}/{row['target2_words']}"
            )
            matched_fields = [k for k in CONTROL_FIELDS if k in row]
            if "matched_pair_id" in row:
                if matched_fields:
                    meta += " | " + " | ".join(f"{k}=`{row[k]}`" for k in matched_fields)
                meta += f" | matched=`{row['matched_pair_id']}`"
            elif "matched_pair_ids" in row:
                if matched_fields:
                    meta += " | " + " | ".join(f"{k}=`{row[k]}`" for k in matched_fields)
                meta += f" | matched=`{', '.join(row['matched_pair_ids'])}`"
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
            "Equal families (1/4 each) -> skills within family -> sub-scenarios within skill -> "
            "scenes within sub-scenario -> contrast designs within scene -> paired variants within design"
        ),
        contrast_designs=dict(Counter(r["contrast_design_id"] for r in rows)),
        context_diffs=dict(Counter(r["ContextDiff"] for r in rows)),
        target_diffs=dict(Counter(r["TargetDiff"] for r in rows)),
        target_templates=dict(Counter(r["target_template_id"] for r in rows)),
        inference_directions=dict(Counter(r["inference_direction"] for r in rows)),
        diagnostic_counts={
            field: dict(Counter(r[field] for r in rows if field in r))
            for field in ("reasoning_type", "inference_status", "cue_design", "action_order", *CONTROL_FIELDS)
        },
        lexicon_inventory=lexicon_inventory(rows),
        distinct_context_texts=len({r[f"Context{c}"] for r in rows for c in (1, 2)}),
        max_context_words=max(max(r["context1_words"], r["context2_words"]) for r in rows),
        max_target_words=max(max(r["target1_words"], r["target2_words"]) for r in rows),
        status="v0_5_tile_tray_wording",
        source="New custom cases; official EWoK physical-relations items were not consulted.",
        pairs_sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported {len(rows)} support_and_coupling pairs across "
        f"{manifest['subscenarios']} sub-scenarios, {manifest['scenarios']} scenarios, "
        f"and {len(manifest['families'])} families."
    )


if __name__ == "__main__":
    main()
