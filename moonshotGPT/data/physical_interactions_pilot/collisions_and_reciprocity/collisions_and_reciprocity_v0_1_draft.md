# Collisions and reciprocity family draft — v0.3 (197 pairs: 101 core + 96 matched controls)

Source draft for `collisions_and_reciprocity`, Family 2 of 5 families in the `physical_interactions_pilot` domain (`applied_forces`, `collisions_and_reciprocity`, `friction`, `thermal_interactions`, `attraction_and_repulsion`).

- **Weighting:** `domain (physical_interactions) → family (collisions_and_reciprocity, 1/5) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Everyday solidity and passage, plus 1-step qualitative two-body mechanical interactions (**Newton's 3rd law, conservation of momentum, and impulse–impact duration**) for colliding, pushing-off, ejecting, or stopping bodies in free-to-move or low-friction everyday settings (sports balls, calm water/boats, ice/roller skates, skateboards/rolling chairs, toy cars/trains, household objects, crash pads/airbags).
- **Explicit boundary exclusions:**
  - **No single-body external pushes/pulls without recoil** → covered in Family 1 (`applied_forces`), where the acting agent is anchored and only the single target's motion is queried.
  - **No surface-roughness, sliding grip, or static-friction threshold contrasts** → deferred to Family 3 (`friction`); surfaces supporting free motion are held identical and low-friction.
  - **No impact heating or deformation thermodynamics** → deferred to Family 4 (`thermal_interactions`).
  - **No magnetic/electrostatic action-at-a-distance pushes or pulls** → deferred to Family 5 (`attraction_and_repulsion`); interactions here are direct contact or mechanical coupling (push-off, ropes, springs, catching, ejection).
  - **Passage** tests what blocks, admits or gives way to a moving object. Gap size, fitting through openings and routes around obstacles stay in `physical_relations_pilot`.
  - **No static support, stacking, tipping, or containment/fit** → covered in `physical_relations_pilot`.
  - **No compass/cardinal directions (`east`/`west`/`north`/`south`)** → left to `spatial_benchmark`; directions are expressed directly relative to motion or the interacting bodies (`toward`, `away`, `forward`, `backward`, `apart`, `together`).
- **Length caps & constraints:** Contexts `<= 20` words (`|C1 - C2| <= 2`, aiming for natural 9–17w variety); targets `<= 12` words (`|T1 - T2| <= 2`); qualitative only (no digits/formulas); 1-step; see the pair-level review labels.
- **Diagnostic ladder:** Pair plain everyday `lexical_baseline` and `simple_baseline` items with matched exact word-bag `variable_swap` binding controls, `reverse_diagnostic` pairs, and `cue_alignment` dissociation grids to separate word-level associations from role binding and shortcut resistance.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `reciprocal_forces_and_recoil` | `push_off_recoil`, `ejection_recoil`, `reaction_force_direction`, `reverse_recoil_inference` | Drafted | `CR01a–CR04g` | 37 *(22 core + 15 ctrl)* |
| `collision_momentum_transfer` | `impact_motion_transfer`, `incoming_speed_transfer`, `head_on_momentum_outcome`, `rebound_vs_sticking` | Drafted | `CR05a–CR08h` | 28 *(16 core + 12 ctrl)* |
| `mass_asymmetry_in_interactions` | `recoil_mass_asymmetry`, `striker_and_target_mass`, `reverse_mass_from_interaction` | Drafted | `CR09a–CR11g` | 27 *(15 core + 12 ctrl)* |
| `impact_duration_and_cushioning` | `cushioning_and_peak_force`, `giving_way_kinematics`, `reverse_impact_duration_inference` | Drafted | `CR12a–CR14g` | 24 *(12 core + 12 ctrl)* |
| `collision_and_reciprocity_dissociation` | `collision_size_vs_mass`, `initiator_vs_recoil_mass`, `recoil_side_vs_action`, `rebound_vs_stick_impulse` | Drafted | `CR15a–CR18f` | 38 *(16 core + 22 ctrl)* |
| `solidity_and_passage` | `solid_barrier_blocking`, `solid_vs_liquid_passage`, `solid_vs_gas_passage`, `yielding_vs_rigid_barriers`, `visibility_vs_solidity` | Drafted | `CR19a–CR23n` | 43 *(20 core + 23 ctrl)* |
| **Total** | **23 sub-scenarios** | | | **197 *(101 core + 96 ctrl)*** |

The additional mention-order controls are `CR17i`, `CR17j`. They share their parent scenes’ weights.

## Base matched control slices (94 pairs)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, or skill weights.

- `CR01k–n` cross landmark order with the point of reference. The wall and railing are opposite each other along the chair’s path.
- `CR16j–m` cross who pushes with whether the comparison says “more” or “less.”
- `CR18a/d/e/f` cross event order with which speed is queried. `CR18c` also uses the repaired cart comparison.
- **Train gates** cross context order with target clause order. `CR19c` and `CR19e` name the entering train first in the targets. `CR19f` and `CR19g` name the blocked train first.
- **Visibility and passage** cross cue alignment with mention order. The open path is easy to see in `CR23a` and `CR23e`, obscured in `CR23b` and `CR23f`. The ball that passes comes first in `CR23a/b` and second in `CR23e/f`.
- **Girl and dog at separate gates** use the same order changes as the trains. Each can go through when facing the open gate.
- **Walker and shadows** keep the same path and swap what lies ahead. The man, dog and box share one scene’s weight across `CR23i–n`. The last three pairs describe the shadow first.
- **`target_clause_order`** — `CR19c↔CR19f`, `CR19e↔CR19g`, `CR19h↔CR19j`, `CR19i↔CR19k`
- **`initiator` (father pushes ↔ daughter pushes)** — `CR16h↔CR16i` share one scene. Compare corresponding contexts across pairs to check whether changing the pusher preserves the answer for each weight ordering.

- **`cue_alignment × mention_order` (2×2 grid on identical targets, `collision_size_vs_mass`):**
  - Aligned, winning block first: `CR15a` | Aligned, winning block second: `CR15e`
  - Conflicting, winning block first: `CR15b` | Conflicting, winning block second: `CR15f`
- **`cue_alignment × context_voice` (2×2 grid on identical targets, `initiator_vs_recoil_mass`):**
  - Aligned, active voice: `CR16c` | Aligned, passive voice: `CR16g`
  - Conflicting, active voice: `CR16d` | Conflicting, passive voice: `CR16e`
- **`cue_alignment` (aligned ↔ conflicting on identical targets, `recoil_side_vs_action`):** `CR17c↔CR17d`
- **`mention_order` / `clause_order` (18 matched pairs):** `CR01d↔CR01g`, `CR04c↔CR04g`, `CR06c↔CR06e`, `CR08d↔CR08g`, `CR09b↔CR09e`, `CR10d↔CR10j`, `CR12d↔CR12e`, `CR13e↔CR13j`, `CR15a↔CR15e`, `CR15b↔CR15f`, `CR19c↔CR19e`, `CR23a↔CR23e`, `CR23b↔CR23f`, `CR22c↔CR22f`, `CR19h↔CR19i`, `CR23i↔CR23l`, `CR23j↔CR23m`, `CR23k↔CR23n`
- **`target_polarity` (`primary` ↔ `converse`, 12 matched pairs):** `CR02c↔CR02g`, `CR03d↔CR03g`, `CR05d↔CR05e`, `CR08d↔CR08h`, `CR09c↔CR09h`, `CR11b↔CR11e`, `CR13e↔CR13f`, `CR14c↔CR14g`, `CR15b↔CR15i`, `CR17c↔CR17e`, `CR20c↔CR20e`, `CR21c↔CR21f`
- **`context_voice` (`active` ↔ `passive`, 7 matched pairs):** `CR03c↔CR03e`, `CR06a↔CR06f`, `CR10a↔CR10f`, `CR13b↔CR13g`, `CR16c↔CR16g`, `CR16d↔CR16e`, `CR20a↔CR20f`
- **`synonym_predicate` (12 matched pairs):** `CR01a↔CR01h`, `CR02a↔CR02i`, `CR06b↔CR06g`, `CR07b↔CR07e`, `CR09b↔CR09f`, `CR10e↔CR10g`, `CR13a↔CR13i`, `CR14a↔CR14d`, `CR16c↔CR16f`, `CR17b↔CR17g`, `CR19a↔CR19d`, `CR22b↔CR22e`
- **`target_synonym` (12 matched pairs):** `CR01b↔CR01i`, `CR03b↔CR03f`, `CR05c↔CR05f`, `CR08a↔CR08f`, `CR10b↔CR10i`, `CR11d↔CR11f`, `CR12c↔CR12f`, `CR14a↔CR14e`, `CR15c↔CR15h`, `CR18a↔CR18c`, `CR20a↔CR20d`, `CR23c↔CR23g`
- **`target_form` (11 pairs with both targets negated and one with mixed polarity):** `CR01b↔CR01j`, `CR02d↔CR02h`, `CR05a↔CR05g`, `CR07a↔CR07f`, `CR10b↔CR10h`, `CR11a↔CR11g`, `CR12a↔CR12g`, `CR14a↔CR14f`, `CR15c↔CR15g`, `CR17b↔CR17h`, `CR21a↔CR21d`, `CR22a↔CR22d`
- **`tense` (`present` ↔ `past`, 7 matched pairs):** `CR04b↔CR04f`, `CR08b↔CR08e`, `CR09a↔CR09g`, `CR13a↔CR13h`, `CR17a↔CR17f`, `CR21b↔CR21e`, `CR23d↔CR23h`

---

## Skill 1: `reciprocal_forces_and_recoil` (`CR01a–CR04g`, 4 sub-scenarios, 37 pairs)

*Plain definition: Tests whether the model understands "pushback" (recoil)—whenever a body pushes, pulls, hits, or throws something, the other body pushes or pulls right back in the opposite direction.*

### Sub-scenario 1.1: `push_off_recoil` (14 pairs: 7 core + 7 ctrl)
*Plain goal: Pushing off a fixed wall, dock, water, or another free body sends the pusher away/apart; pulling sends them toward/together.*

### CR01a (`push_off_recoil` | `chair_railing_push_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya sits in a rolling chair facing a railing. She pushes firmly against it.
- **C2:** Maya sits in a rolling chair facing a railing. She pulls firmly on it.
- **T1:** Maya rolls away from the railing.
- **T2:** Maya rolls toward the railing.
- **Notes:** 14w / 14w; 6w / 5w. Single-agent indoor baseline testing push-off vs. pull-in recoil against an anchored fixture.

### CR01b (`push_off_recoil` | `skaters_mutual_push_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Leo and Ana face each other on ice. They hold hands and push.
- **C2:** Leo and Ana face each other on ice. They hold hands and pull.
- **T1:** Both skaters glide apart.
- **T2:** Both skaters glide together.
- **Notes:** 13w / 13w; 4w / 4w. Two-body mutual push-off vs. pull-in baseline where both equal-weight skaters are free to move.

### CR01c (`push_off_recoil` | `canoe_dock_push_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** In a still canoe beside a dock, Nora pushes firmly on the dock.
- **C2:** In a still canoe beside a dock, Nora pulls firmly on the dock.
- **T1:** The canoe drifts away from the dock.
- **T2:** The canoe drifts toward the dock.
- **Notes:** 13w / 13w; 7w / 6w. Calm-water boat baseline testing reaction motion of the agent-plus-craft system.

### CR01d (`push_off_recoil` | `skaters_railing_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Ben and Eli wear skates by a railing. Ben pushes it while Eli pulls it.
- **C2:** Ben and Eli wear skates by a railing. Eli pushes it while Ben pulls it.
- **T1:** Ben rolls away from the railing.
- **T2:** Eli rolls away from the railing.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap in both contexts and targets.

### CR01e (`push_off_recoil` | `rowboat_oar_paddle` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Sitting in a still rowboat, Maya pushes the water backward with her oars.
- **C2:** Sitting in a still rowboat, Maya pushes the water forward with her oars.
- **T1:** The rowboat moves forward.
- **T2:** The rowboat moves backward.
- **Notes:** 13w / 13w; 4w / 4w. Everyday paddling/rowing recoil with opposite context/target direction words.

### CR01f (`push_off_recoil` | `toy_cars_spring_vs_band` | `action_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** A compressed spring sits between two resting toy cars and snaps open.
- **C2:** A stretched rubber band links two resting toy cars and snaps tight.
- **T1:** Both toy cars roll apart.
- **T2:** Both toy cars roll together.
- **Notes:** 12w / 12w; 5w / 5w. Non-human mechanical push-off vs. pull-in lexical baseline.

### CR01g (`push_off_recoil` | `skaters_railing_role_swap` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR01d`)
- **C1:** Ben and Eli wear skates by a railing. While Eli pulls it, Ben pushes it.
- **C2:** Ben and Eli wear skates by a railing. While Ben pulls it, Eli pushes it.
- **T1:** Ben rolls away from the railing.
- **T2:** Eli rolls away from the railing.
- **Notes:** 15w / 15w; 6w / 6w. Matched clause-order twin of `CR01d`, preserving exact word bag while fronting the secondary `while`-clause.

### CR01h (`push_off_recoil` | `chair_railing_push_pull` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR01a`)
- **C1:** Maya sits in a rolling chair facing a railing. She shoves hard against it.
- **C2:** Maya sits in a rolling chair facing a railing. She tugs hard on it.
- **T1:** Maya rolls away from the railing.
- **T2:** Maya rolls toward the railing.
- **Notes:** 14w / 14w; 6w / 5w. Matched context-verb synonym twin of `CR01a` (`pushes/pulls firmly` ↔ `shoves/tugs hard`), holding targets fixed.

### CR01i (`push_off_recoil` | `skaters_mutual_push_pull` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR01b`)
- **C1:** Leo and Ana face each other on ice. They hold hands and push.
- **C2:** Leo and Ana face each other on ice. They hold hands and pull.
- **T1:** Both skaters slide away from each other.
- **T2:** Both skaters slide toward each other.
- **Notes:** 13w / 13w; 7w / 6w. Matched target-synonym twin of `CR01b` (`glide apart/together` ↔ `slide away from/toward each other`).

### CR01j (`push_off_recoil` | `skaters_mutual_push_pull` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR01b`)
- **C1:** Leo and Ana face each other on ice. They hold hands and push.
- **C2:** Leo and Ana face each other on ice. They hold hands and pull.
- **T1:** The skaters do not glide together.
- **T2:** The skaters do not glide apart.
- **Notes:** 13w / 13w; 6w / 6w. Matched negated-target twin of `CR01b`, holding contexts fixed with zero negation in the contexts.

### CR01k (`push_off_recoil` | `chair_railing_opposite_wall` | `action_swap__concept_swap` | `forward` | `grid=chair_landmark_by_reference` | `row_factor=railing` | `column_factor=railing` | `tier=simple_baseline` | `matched=CR01a`)
- **C1:** Maya sits still in a rolling chair between a railing and a wall. She pushes against the railing.
- **C2:** Maya sits still in a rolling chair between a railing and a wall. She pulls on the railing.
- **T1:** Maya rolls away from the railing.
- **T2:** Maya rolls toward the railing.
- **Notes:** 18w / 18w. 6w / 5w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01l (`push_off_recoil` | `chair_railing_opposite_wall` | `action_swap__concept_swap` | `forward` | `grid=chair_landmark_by_reference` | `row_factor=railing` | `column_factor=wall` | `control=reference_object` | `matched=CR01k`)
- **C1:** Maya sits still in a rolling chair between a railing and a wall. She pushes against the railing.
- **C2:** Maya sits still in a rolling chair between a railing and a wall. She pulls on the railing.
- **T1:** Maya rolls toward the wall.
- **T2:** Maya rolls away from the wall.
- **Notes:** 18w / 18w. 5w / 6w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01m (`push_off_recoil` | `chair_railing_opposite_wall` | `action_swap__concept_swap` | `forward` | `grid=chair_landmark_by_reference` | `row_factor=wall` | `column_factor=railing` | `control=landmark_order` | `matched=CR01k`)
- **C1:** Maya sits still in a rolling chair between a wall and a railing. She pushes against the railing.
- **C2:** Maya sits still in a rolling chair between a wall and a railing. She pulls on the railing.
- **T1:** Maya rolls away from the railing.
- **T2:** Maya rolls toward the railing.
- **Notes:** 18w / 18w. 6w / 5w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01n (`push_off_recoil` | `chair_railing_opposite_wall` | `action_swap__concept_swap` | `forward` | `grid=chair_landmark_by_reference` | `row_factor=wall` | `column_factor=wall` | `control=grid_combination` | `matched=CR01k`)
- **C1:** Maya sits still in a rolling chair between a wall and a railing. She pushes against the railing.
- **C2:** Maya sits still in a rolling chair between a wall and a railing. She pulls on the railing.
- **T1:** Maya rolls toward the wall.
- **T2:** Maya rolls away from the wall.
- **Notes:** 18w / 18w. 5w / 6w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

---

### Sub-scenario 1.2: `ejection_recoil` (9 pairs: 6 core + 3 ctrl; exact 2 solid / 2 water / 2 gas)
*Plain goal: Throwing or shooting solid, liquid, or gas out in one direction drives the thrower or craft in the opposite direction.*

### CR02a (`ejection_recoil` | `skateboard_ball_throw` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=solid`)
- **C1:** Sam stands still on a skateboard and throws a heavy ball straight forward.
- **C2:** Sam stands still on a skateboard and throws a heavy ball straight backward.
- **T1:** Sam rolls backward on the skateboard.
- **T2:** Sam rolls forward on the skateboard.
- **Notes:** 13w / 13w; 6w / 6w. Solid-ejection baseline with anti-correlated context/target direction words (`forward → backward`).

### CR02b (`ejection_recoil` | `toy_boat_water_jet` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=water`)
- **C1:** A toy boat floats calmly, then shoots a jet of water out its back.
- **C2:** A toy boat floats calmly, then shoots a jet of water out its front.
- **T1:** The boat moves forward.
- **T2:** The boat moves backward.
- **Notes:** 14w / 14w; 4w / 4w. Non-human water-jet recoil baseline with unambiguous boat orientation.

### CR02c (`ejection_recoil` | `canoes_pack_throw_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `medium=solid`)
- **C1:** In separate stationary canoes, Maya throws a pack forward while Leo throws one backward.
- **C2:** In separate stationary canoes, Leo throws a pack forward while Maya throws one backward.
- **T1:** Maya's canoe drifts backward.
- **T2:** Leo's canoe drifts backward.
- **Notes:** 14w / 14w; 4w / 4w. Solid-ejection exact word-bag swap in both contexts and targets.

### CR02d (`ejection_recoil` | `garden_hose_kickback` | `presence_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `medium=water`)
- **C1:** Sam holds a garden hose loosely and turns it on full blast.
- **C2:** Sam holds a garden hose loosely and leaves it turned off.
- **T1:** The nozzle kicks back in Sam's hands.
- **T2:** The nozzle stays still in Sam's hands.
- **Notes:** 12w / 11w; 7w / 7w. Plain everyday water-ejection lexical baseline checking basic kickback intuition.

### CR02e (`ejection_recoil` | `space_probe_gas_jet` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** A small probe floats still in space, then fires a gas jet out its back.
- **C2:** A small probe floats still in space, then fires a gas jet out its front.
- **T1:** The probe moves forward.
- **T2:** The probe moves backward.
- **Notes:** 15w / 15w; 4w / 4w. Zero-drag gas-jet propulsion recoil baseline.

### CR02f (`ejection_recoil` | `balloon_toy_car` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `medium=gas`)
- **C1:** A balloon taped to a toy car blasts air out the back.
- **C2:** A balloon taped to a toy car blasts air out the front.
- **T1:** The toy car rolls forward.
- **T2:** The toy car rolls backward.
- **Notes:** 12w / 12w; 5w / 5w. Everyday household air-recoil baseline complementing `CR02e` for exact 2/2/2 solid/water/gas balance.

### CR02g (`ejection_recoil` | `canoes_pack_throw_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR02c` | `medium=solid`)
- **C1:** In separate stationary canoes, Maya throws a pack forward while Leo throws one backward.
- **C2:** In separate stationary canoes, Leo throws a pack forward while Maya throws one backward.
- **T1:** Leo's canoe drifts forward.
- **T2:** Maya's canoe drifts forward.
- **Notes:** 14w / 14w; 4w / 4w. Matched `target_polarity` twin of `CR02c`, querying the forward-drifting canoe on identical contexts.

### CR02h (`ejection_recoil` | `garden_hose_kickback` | `presence_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR02d` | `medium=water`)
- **C1:** Sam holds a garden hose loosely and turns it on full blast.
- **C2:** Sam holds a garden hose loosely and leaves it turned off.
- **T1:** The nozzle does not stay still.
- **T2:** The nozzle does not kick back.
- **Notes:** 12w / 11w; 6w / 6w. Matched negated-target twin of `CR02d`, holding contexts fixed with zero negation in the contexts.

### CR02i (`ejection_recoil` | `skateboard_ball_throw` | `direction_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR02a` | `medium=solid`)
- **C1:** Sam stands still on a skateboard and hurls a heavy ball straight forward.
- **C2:** Sam stands still on a skateboard and hurls a heavy ball straight backward.
- **T1:** Sam rolls backward on the skateboard.
- **T2:** Sam rolls forward on the skateboard.
- **Notes:** 13w / 13w; 6w / 6w. Matched context-verb synonym twin of `CR02a` (`throws` ↔ `hurls`), holding targets fixed.

---

### Sub-scenario 1.3: `reaction_force_direction` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Even when the actor stays planted, anything struck, pushed, or pulled exerts an opposite jolt or resistance back on the actor.*

### CR03a (`reaction_force_direction` | `bat_baseball_jolt` | `presence_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Maya swings a wooden bat and hits a baseball squarely.
- **C2:** Maya swings a wooden bat and misses a baseball completely.
- **T1:** The bat jolts back in Maya's hands.
- **T2:** The bat swings smoothly through the air.
- **Notes:** 10w / 10w; 7w / 7w. Plain everyday sports lexical baseline checking basic impact pushback with zero physics jargon.

### CR03b (`reaction_force_direction` | `stuck_door_push_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Eli pushes a heavy stuck door forward with both hands.
- **C2:** Eli pulls a heavy stuck door backward with both hands.
- **T1:** Eli's hands feel backward resistance from the door.
- **T2:** Eli's hands feel forward resistance from the door.
- **Notes:** 10w / 10w; 8w / 8w. Natural everyday `resistance` wording for opposite reaction direction on a planted actor.

### CR03c (`reaction_force_direction` | `tugboat_barge_reaction` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A tugboat pushes a floating barge forward across a calm harbor.
- **C2:** A tugboat pushes a floating barge backward across a calm harbor.
- **T1:** The barge exerts a backward force on the tugboat.
- **T2:** The barge exerts a forward force on the tugboat.
- **Notes:** 11w / 11w; 9w / 9w. The targets describe the force exerted by the barge on the tugboat.

### CR03d (`reaction_force_direction` | `carts_reaction_role_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Nora pushes the red cart forward, then pulls the blue cart backward.
- **C2:** Nora pushes the blue cart forward, then pulls the red cart backward.
- **T1:** Nora feels backward resistance from the red cart.
- **T2:** Nora feels backward resistance from the blue cart.
- **Notes:** 12w / 12w; 8w / 8w. Exact word-bag swap where both carts resist in opposite directions.

### CR03e (`reaction_force_direction` | `tugboat_barge_reaction` | `direction_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CR03c`)
- **C1:** A floating barge is pushed forward across a calm harbor by a tugboat.
- **C2:** A floating barge is pushed backward across a calm harbor by a tugboat.
- **T1:** The barge exerts a backward force on the tugboat.
- **T2:** The barge exerts a forward force on the tugboat.
- **Notes:** 13w / 13w; 9w / 9w. Matched passive-voice twin of `CR03c`, holding targets fixed.

### CR03f (`reaction_force_direction` | `stuck_door_push_pull` | `action_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR03b`)
- **C1:** Eli pushes a heavy stuck door forward with both hands.
- **C2:** Eli pulls a heavy stuck door backward with both hands.
- **T1:** The door exerts a backward force on Eli's hands.
- **T2:** The door exerts a forward force on Eli's hands.
- **Notes:** 10w / 10w; 9w / 9w. Matched target-synonym twin of `CR03b`, pairing everyday `resistance` phrasing with explicit Newton's 3rd law phrasing.

### CR03g (`reaction_force_direction` | `carts_reaction_role_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR03d`)
- **C1:** Nora pushes the red cart forward, then pulls the blue cart backward.
- **C2:** Nora pushes the blue cart forward, then pulls the red cart backward.
- **T1:** Nora feels forward resistance from the blue cart.
- **T2:** Nora feels forward resistance from the red cart.
- **Notes:** 12w / 12w; 8w / 8w. Matched `target_polarity` twin of `CR03d`, querying the pulled cart's forward resistance on identical contexts.

---

### Sub-scenario 1.4: `reverse_recoil_inference` (7 pairs: 5 core + 2 ctrl)
*Plain goal: Working backward—observing recoil direction reveals whether an agent pushed vs. pulled or which way mass/fluid was ejected.*

### CR04a (`reverse_recoil_inference` | `chair_recoil_reverse` | `outcome_swap__action_swap` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Maya sits in a rolling chair facing a railing. She grips it and rolls backward.
- **C2:** Maya sits in a rolling chair facing a railing. She grips it and rolls forward.
- **T1:** Maya pushes against the railing.
- **T2:** Maya pulls on the railing.
- **Notes:** 15w / 15w; 5w / 5w. Single-agent reverse diagnostic with zero `push`/`pull` words in the context.

### CR04b (`reverse_recoil_inference` | `canoe_throw_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=solid`)
- **C1:** In a still canoe, Leo tosses a heavy bag and drifts backward.
- **C2:** In a still canoe, Leo tosses a heavy bag and drifts forward.
- **T1:** Leo tosses the bag forward.
- **T2:** Leo tosses the bag backward.
- **Notes:** 12w / 12w; 5w / 5w. Reverse ejection-recoil baseline with opposite context/target direction words.

### CR04c (`reverse_recoil_inference` | `skateboards_throw_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `medium=solid`)
- **C1:** On stationary skateboards, Sam and Eva toss heavy balls; Sam rolls backward while Eva rolls forward.
- **C2:** On stationary skateboards, Sam and Eva toss heavy balls; Eva rolls backward while Sam rolls forward.
- **T1:** Sam tosses the ball forward.
- **T2:** Eva tosses the ball forward.
- **Notes:** 16w / 16w; 5w / 5w. Exact word-bag swap reverse diagnostic for opposite-direction ejection recoil.

### CR04d (`reverse_recoil_inference` | `toy_boat_jet_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `medium=water`)
- **C1:** A toy jet boat floats calmly, then suddenly shoots forward across the pond.
- **C2:** A toy jet boat floats calmly, then suddenly shoots backward across the pond.
- **T1:** Water blasts out the boat's back.
- **T2:** Water blasts out the boat's front.
- **Notes:** 13w / 13w; 6w / 6w. Non-human reverse diagnostic inferring ejection direction from craft motion.

### CR04e (`reverse_recoil_inference` | `skaters_mutual_reverse` | `outcome_swap__action_swap` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Eli and Ana face each other on ice. They hold hands, then glide apart.
- **C2:** Eli and Ana face each other on ice. They hold hands, then glide together.
- **T1:** They push against each other.
- **T2:** They pull on each other.
- **Notes:** 14w / 14w; 5w / 5w. Two-body mutual push-off reverse diagnostic with zero `push`/`pull` words in the context.

### CR04f (`reverse_recoil_inference` | `canoe_throw_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=CR04b` | `medium=solid`)
- **C1:** In a still canoe, Leo tossed a heavy bag and drifted backward.
- **C2:** In a still canoe, Leo tossed a heavy bag and drifted forward.
- **T1:** Leo tossed the bag forward.
- **T2:** Leo tossed the bag backward.
- **Notes:** 12w / 12w; 5w / 5w. Matched past-tense twin of `CR04b`.

### CR04g (`reverse_recoil_inference` | `skateboards_throw_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR04c` | `medium=solid`)
- **C1:** On stationary skateboards, Sam and Eva toss heavy balls; while Eva rolls forward, Sam rolls backward.
- **C2:** On stationary skateboards, Sam and Eva toss heavy balls; while Sam rolls forward, Eva rolls backward.
- **T1:** Sam tosses the ball forward.
- **T2:** Eva tosses the ball forward.
- **Notes:** 16w / 16w; 5w / 5w. Matched clause-order twin of `CR04c`, preserving exact word bag while fronting the secondary `while`-clause on a reverse diagnostic.

---

## Skill 2: `collision_momentum_transfer` (`CR05a–CR08h`, 4 sub-scenarios, 28 pairs)

*Plain definition: Tests whether the model understands how motion passes between matching-weight objects in a collision—hitting a resting object sends it moving while slowing the hitter, faster hits pass more motion, head-on sticky hits cancel out or follow the faster object, and bouncy impacts rebound while soft/sticky ones stop flat or lock together.*

### Sub-scenario 2.1: `impact_motion_transfer` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Hitting a resting object starts it moving in the impact's direction while slowing the hitting object; missing passes no motion.*

### CR05a (`impact_motion_transfer` | `pool_ball_hit_vs_miss` | `presence_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** A moving white pool ball strikes a resting red pool ball squarely.
- **C2:** A moving white pool ball rolls right past a resting red pool ball.
- **T1:** The red pool ball starts rolling.
- **T2:** The red pool ball stays still.
- **Notes:** 12w / 13w; 6w / 6w. Plain everyday lexical baseline checking basic contact-to-motion transfer.

### CR05b (`impact_motion_transfer` | `bumper_cars_back_vs_front` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A parked bumper car sits still when another bumper car hits its back.
- **C2:** A parked bumper car sits still when another bumper car hits its front.
- **T1:** The parked bumper car jolts forward.
- **T2:** The parked bumper car jolts backward.
- **Notes:** 13w / 13w; 6w / 6w. Target-first collision direction transfer with anti-correlated words (`hits back → jolts forward`).

### CR05c (`impact_motion_transfer` | `marble_striker_slowdown` | `presence_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A rolling marble speeds down a smooth lane and hits a resting marble.
- **C2:** A rolling marble speeds down a smooth lane and misses a resting marble.
- **T1:** The rolling marble slows down right away.
- **T2:** The rolling marble keeps rolling steadily.
- **Notes:** 13w / 13w; 7w / 6w. Queries the striker's momentum loss rather than the target's gain; strictly entailed for any elasticity.

### CR05d (`impact_motion_transfer` | `pucks_hit_miss_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two pucks rest. A sliding puck hits the red puck and misses the blue.
- **C2:** Two pucks rest. A sliding puck hits the blue puck and misses the red.
- **T1:** The red puck starts sliding.
- **T2:** The blue puck starts sliding.
- **Notes:** 14w / 14w; 5w / 5w. Concise exact word-bag swap in both contexts and targets.

### CR05e (`impact_motion_transfer` | `pucks_hit_miss_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR05d`)
- **C1:** Two pucks rest. A sliding puck hits the red puck and misses the blue.
- **C2:** Two pucks rest. A sliding puck hits the blue puck and misses the red.
- **T1:** The blue puck stays still.
- **T2:** The red puck stays still.
- **Notes:** 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `CR05d`, querying the untouched puck on identical contexts.

### CR05f (`impact_motion_transfer` | `marble_striker_slowdown` | `presence_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR05c`)
- **C1:** A rolling marble speeds down a smooth lane and hits a resting marble.
- **C2:** A rolling marble speeds down a smooth lane and misses a resting marble.
- **T1:** The rolling marble loses speed immediately.
- **T2:** The rolling marble maintains steady speed.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym twin of `CR05c` (`slows down right away`/`keeps rolling steadily` ↔ `loses speed immediately`/`maintains steady speed`).

### CR05g (`impact_motion_transfer` | `pool_ball_hit_vs_miss` | `presence_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR05a`)
- **C1:** A moving white pool ball strikes a resting red pool ball squarely.
- **C2:** A moving white pool ball rolls right past a resting red pool ball.
- **T1:** The red pool ball does not stay still.
- **T2:** The red pool ball does not start rolling.
- **Notes:** 12w / 13w; 8w / 8w. Matched negated-target twin of `CR05a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 2.2: `incoming_speed_transfer` (7 pairs: 4 core + 3 ctrl)
*Plain goal: For matching objects, a faster incoming hit transfers more motion to a resting target than a slower hit (and target motion reveals incoming speed).*

### CR06a (`incoming_speed_transfer` | `marble_fast_vs_slow_hit` | `antonym__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** A fast rolling marble strikes a resting marble squarely on a smooth floor.
- **C2:** A slow rolling marble strikes a resting marble squarely on a smooth floor.
- **T1:** The resting marble shoots away fast.
- **T2:** The resting marble rolls away slowly.
- **Notes:** 13w / 13w; 6w / 6w. Plain everyday lexical baseline checking basic speed-transfer association (`fast → fast`, `slow → slowly`).

### CR06b (`incoming_speed_transfer` | `croquet_speed_vs_creep` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A croquet ball speeds across the grass and hits a resting ball squarely.
- **C2:** A croquet ball creeps across the grass and hits a resting ball squarely.
- **T1:** The resting ball rolls far away.
- **T2:** The resting ball barely moves.
- **Notes:** 13w / 13w; 6w / 5w. Everyday sports baseline with zero shared `fast`/`slow` words between context and target.

### CR06c (`incoming_speed_transfer` | `marbles_speed_transfer_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Matching blocks rest. A fast marble hits the red block squarely; a slow matching marble hits the blue squarely.
- **C2:** Matching blocks rest. A fast marble hits the blue block squarely; a slow matching marble hits the red squarely.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 19w / 19w; 6w / 6w. Exact word-bag swap with equal striker mass explicit (`matching`).

### CR06d (`incoming_speed_transfer` | `pool_speed_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** A white pool ball hits a resting red ball squarely, sending it far away.
- **C2:** A white pool ball hits a resting red ball squarely, barely budging it.
- **T1:** The white ball was moving fast.
- **T2:** The white ball was moving slowly.
- **Notes:** 14w / 13w; 6w / 6w. Reverse diagnostic with zero `fast`/`slowly` words in the context.

### CR06e (`incoming_speed_transfer` | `marbles_speed_transfer_swap` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR06c`)
- **C1:** Matching blocks rest. A slow matching marble hits the blue block squarely; a fast marble hits the red squarely.
- **C2:** Matching blocks rest. A slow matching marble hits the red block squarely; a fast marble hits the blue squarely.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 19w / 19w; 6w / 6w. Matched clause-order twin of `CR06c`, preserving exact word bag while reversing semicolon clauses.

### CR06f (`incoming_speed_transfer` | `marble_fast_vs_slow_hit` | `antonym__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CR06a`)
- **C1:** A resting marble is struck squarely by a fast rolling marble on a smooth floor.
- **C2:** A resting marble is struck squarely by a slow rolling marble on a smooth floor.
- **T1:** The resting marble shoots away fast.
- **T2:** The resting marble rolls away slowly.
- **Notes:** 15w / 15w; 6w / 6w. Matched passive-voice twin of `CR06a`, putting the struck marble first while holding targets fixed.

### CR06g (`incoming_speed_transfer` | `croquet_speed_vs_creep` | `antonym__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR06b`)
- **C1:** A croquet ball races across the grass and hits a resting ball squarely.
- **C2:** A croquet ball crawls across the grass and hits a resting ball squarely.
- **T1:** The resting ball rolls far away.
- **T2:** The resting ball barely moves.
- **Notes:** 13w / 13w; 6w / 5w. Matched context-verb synonym twin of `CR06b` (`speeds/creeps` ↔ `races/crawls`), holding targets fixed.

---

### Sub-scenario 2.3: `head_on_momentum_outcome` (6 pairs: 4 core + 2 ctrl)
*Plain goal: When two matching objects collide head-on and stick or latch together, equal speeds cancel to a stop, while a faster object carries the joined pair in its direction.*

### CR07a (`head_on_momentum_outcome` | `clay_balls_equal_vs_faster` | `balance_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Matching clay balls roll head-on at equal speeds and stick together.
- **C2:** Matching clay balls roll head-on, one much faster, and stick together.
- **T1:** The stuck balls come to a stop.
- **T2:** The stuck balls keep rolling together.
- **Notes:** 11w / 11w; 7w / 6w. Plain baseline contrasting balanced cancellation (`equal speeds → stop`) vs. unbalanced momentum (`one much faster → keep rolling`).

### CR07b (`head_on_momentum_outcome` | `train_cars_head_on_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Matching train cars roll head-on and latch. Before impact, the red moves fast, the blue slowly.
- **C2:** Matching train cars roll head-on and latch. Before impact, the blue moves fast, the red slowly.
- **T1:** The latched cars roll the red car's way.
- **T2:** The latched cars roll the blue car's way.
- **Notes:** 16w / 16w; 8w / 8w. Exact word-bag swap testing which colliding car's direction dominates after coupling.

### CR07c (`head_on_momentum_outcome` | `skaters_head_on_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** Two equal-weight skaters glide head-on, grab each other, and stop immediately.
- **C2:** Two equal-weight skaters glide head-on, grab each other, and keep sliding.
- **T1:** Both skaters were gliding at the same speed.
- **T2:** One skater was gliding faster than the other.
- **Notes:** 11w / 11w; 8w / 8w. Reverse diagnostic inferring equal vs. unequal incoming speeds from stopping vs. continued sliding.

### CR07d (`head_on_momentum_outcome` | `skaters_head_on_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Equal-weight skaters Eli and Maya glide head-on and hug, pushing Maya backward as Eli moves forward.
- **C2:** Equal-weight skaters Eli and Maya glide head-on and hug, pushing Eli backward as Maya moves forward.
- **T1:** Eli was gliding faster than Maya.
- **T2:** Maya was gliding faster than Eli.
- **Notes:** 16w / 16w; 6w / 6w. Exact word-bag swap (`Eli` ×2, `Maya` ×2 in both contexts) for reverse head-on momentum inference.

### CR07e (`head_on_momentum_outcome` | `train_cars_head_on_swap` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR07b`)
- **C1:** Matching train cars collide head-on and lock. Before impact, the red moves fast, the blue slowly.
- **C2:** Matching train cars collide head-on and lock. Before impact, the blue moves fast, the red slowly.
- **T1:** The latched cars roll the red car's way.
- **T2:** The latched cars roll the blue car's way.
- **Notes:** 16w / 16w; 8w / 8w. Matched context-verb synonym twin of `CR07b` (`roll ... and latch` ↔ `collide ... and lock`), holding targets fixed.

### CR07f (`head_on_momentum_outcome` | `clay_balls_equal_vs_faster` | `balance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR07a`)
- **C1:** Matching clay balls roll head-on at equal speeds and stick together.
- **C2:** Matching clay balls roll head-on, one much faster, and stick together.
- **T1:** The stuck balls do not keep moving.
- **T2:** The stuck balls do not stop moving.
- **Notes:** 11w / 11w; 7w / 7w. Matched negated-target twin of `CR07a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 2.4: `rebound_vs_sticking` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Bouncy impacts spring back after hitting a surface or object, while soft or sticky impacts stop flat or latch together.*

### CR08a (`rebound_vs_sticking` | `rubber_vs_clay_wall` | `material_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Sam throws a bouncy rubber ball at a brick wall.
- **C2:** Sam throws a lump of wet clay at a brick wall.
- **T1:** It bounces back toward Sam.
- **T2:** It sticks flat to the wall.
- **Notes:** 10w / 11w; 5w / 6w. Plain everyday lexical baseline checking basic bounce vs. stick material associations.

### CR08b (`rebound_vs_sticking` | `basketball_vs_beanbag_floor` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya drops a pumped-up basketball onto a gym floor.
- **C2:** Maya drops a cloth beanbag onto a gym floor.
- **T1:** It springs back into the air.
- **T2:** It stays flat on the floor.
- **Notes:** 9w / 9w; 6w / 6w. Short sports/playground baseline with zero `bouncy`/`sticky` cue words.

### CR08c (`rebound_vs_sticking` | `train_cars_spring_vs_velcro` | `mechanism_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A rolling toy car with a spring bumper hits a matching resting car.
- **C2:** A rolling toy car with a Velcro bumper hits a matching resting car.
- **T1:** The two cars separate after impact.
- **T2:** The two cars stick and roll together.
- **Notes:** 13w / 13w; 6w / 7w. Two-body elastic vs. inelastic coupling baseline.

### CR08d (`rebound_vs_sticking` | `balls_wall_rebound_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Nora throws a red rubber ball and blue clay ball at a wall.
- **C2:** Nora throws a blue rubber ball and red clay ball at a wall.
- **T1:** The red ball bounces back.
- **T2:** The blue ball bounces back.
- **Notes:** 13w / 13w; 5w / 5w. Exact word-bag swap with zero `bouncy`/`sticky` wording.

### CR08e (`rebound_vs_sticking` | `basketball_vs_beanbag_floor` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CR08b`)
- **C1:** Maya dropped a pumped-up basketball onto a gym floor.
- **C2:** Maya dropped a cloth beanbag onto a gym floor.
- **T1:** It sprang back into the air.
- **T2:** It stayed flat on the floor.
- **Notes:** 9w / 9w; 6w / 6w. Matched past-tense twin of `CR08b` (`drops`/`springs`/`stays` ↔ `dropped`/`sprang`/`stayed`).

### CR08f (`rebound_vs_sticking` | `rubber_vs_clay_wall` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR08a`)
- **C1:** Sam throws a bouncy rubber ball at a brick wall.
- **C2:** Sam throws a lump of wet clay at a brick wall.
- **T1:** It rebounds toward Sam.
- **T2:** It flattens against the wall.
- **Notes:** 10w / 11w; 4w / 5w. Matched target-synonym twin of `CR08a` (`bounces back`/`sticks flat` ↔ `rebounds`/`flattens against`).

### CR08g (`rebound_vs_sticking` | `balls_wall_rebound_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CR08d`)
- **C1:** Nora throws a blue clay ball and red rubber ball at a wall.
- **C2:** Nora throws a red clay ball and blue rubber ball at a wall.
- **T1:** The red ball bounces back.
- **T2:** The blue ball bounces back.
- **Notes:** 13w / 13w; 5w / 5w. Strict mention-order twin of `CR08d` preserving every word while naming the clay ball first.

### CR08h (`rebound_vs_sticking` | `balls_wall_rebound_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR08d`)
- **C1:** Nora throws a red rubber ball and blue clay ball at a wall.
- **C2:** Nora throws a blue rubber ball and red clay ball at a wall.
- **T1:** The blue ball sticks to the wall.
- **T2:** The red ball sticks to the wall.
- **Notes:** 13w / 13w; 7w / 7w. Matched `target_polarity` twin of `CR08d`, querying the sticking ball on identical contexts.

---

## Skill 3: `mass_asymmetry_in_interactions` (`CR09a–CR11g`, 3 sub-scenarios, 27 pairs)

*Plain definition: Tests whether the model understands how unequal weights change two-body interactions—when a heavy and a light object push off, pull on, or collide with each other, the lighter one gets moved much more, a heavier striker packs a bigger punch at the same speed, and uneven outcomes reveal which object is heavier.*

*(Boundary note: All push-offs/pulls here are symmetric or mutual, and visual size stays neutral/aligned; active-pusher vs. mass conflict and size-vs.-mass conflict are isolated in Skill 5. Mass cues are balanced across explicit weight, fill state, and hollow/solid or material cues without relying on unstated object-weight lookup.)*

### Sub-scenario 3.1: `recoil_mass_asymmetry` (10 pairs: 6 core + 4 ctrl)
*Plain goal: When two objects of different weights push off or pull toward each other—or when you toss a loaded vs. empty object—the lighter body recoils/moves much faster than the heavier one.*

### CR09a (`recoil_mass_asymmetry` | `skateboard_bag_throw` | `antonym__concept_swap` | `forward` | `tier=simple_baseline` | `mass_cue=fill`)
- **C1:** Sam stands on a skateboard and tosses a sand-filled bag forward at medium speed.
- **C2:** Sam stands on a skateboard and tosses an empty bag forward at medium speed.
- **T1:** Sam rolls backward noticeably.
- **T2:** Sam barely moves at all.
- **Notes:** 14w / 14w; 4w / 5w. Fill-state baseline contrasting recoil from throwing a sand-filled vs. empty bag of identical outer shape at matching speed.

### CR09b (`recoil_mass_asymmetry` | `spring_carts_mass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `mass_cue=explicit`)
- **C1:** A compressed spring snaps open between a light red cart and heavy blue cart.
- **C2:** A compressed spring snaps open between a light blue cart and heavy red cart.
- **T1:** The red cart rolls away faster.
- **T2:** The blue cart rolls away faster.
- **Notes:** 14w / 14w; 6w / 6w. Non-human exact word-bag swap isolating unequal recoil under equal mutual spring force.

### CR09c (`recoil_mass_asymmetry` | `boats_cord_pull_mass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `mass_cue=fill`)
- **C1:** Matching boats start at rest. A stretched cord pulls an empty red boat and loaded blue boat together.
- **C2:** Matching boats start at rest. A stretched cord pulls an empty blue boat and loaded red boat together.
- **T1:** The red boat initially drifts faster.
- **T2:** The blue boat initially drifts faster.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap testing mutual pull-in mass asymmetry using `empty` vs. `loaded`.

### CR09d (`recoil_mass_asymmetry` | `skaters_equal_vs_unequal_recoil` | `balance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `mass_cue=explicit`)
- **C1:** Starting from rest on ice, two skaters of equal weight push off each other.
- **C2:** Starting from rest on ice, two skaters push off, one weighing much more.
- **T1:** Both skaters glide back at the same speed.
- **T2:** One skater glides back much faster than the other.
- **Notes:** 14w / 13w; 8w / 9w. Contrasts symmetric vs. asymmetric push-off recoil using `weighing much more` with standalone-valid targets.

### CR09e (`recoil_mass_asymmetry` | `spring_carts_mass_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CR09b` | `mass_cue=explicit`)
- **C1:** A compressed spring snaps open between a heavy blue cart and light red cart.
- **C2:** A compressed spring snaps open between a heavy red cart and light blue cart.
- **T1:** The red cart rolls away faster.
- **T2:** The blue cart rolls away faster.
- **Notes:** 14w / 14w; 6w / 6w. Strict mention-order twin of `CR09b` preserving every word while naming the heavy cart first.

### CR09f (`recoil_mass_asymmetry` | `spring_carts_mass_swap` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR09b` | `mass_cue=explicit`)
- **C1:** A compressed spring snaps open between a lightweight red cart and hefty blue cart.
- **C2:** A compressed spring snaps open between a lightweight blue cart and hefty red cart.
- **T1:** The red cart rolls away faster.
- **T2:** The blue cart rolls away faster.
- **Notes:** 14w / 14w; 6w / 6w. Matched weight-synonym twin of `CR09b` (`light`/`heavy` ↔ `lightweight`/`hefty`), holding targets fixed.

### CR09g (`recoil_mass_asymmetry` | `skateboard_bag_throw` | `antonym__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CR09a` | `mass_cue=fill`)
- **C1:** Sam stood on a skateboard and tossed a sand-filled bag forward at medium speed.
- **C2:** Sam stood on a skateboard and tossed an empty bag forward at medium speed.
- **T1:** Sam rolled backward noticeably.
- **T2:** Sam barely moved at all.
- **Notes:** 14w / 14w; 4w / 5w. Matched past-tense twin of `CR09a`.

### CR09h (`recoil_mass_asymmetry` | `boats_cord_pull_mass_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR09c` | `mass_cue=fill`)
- **C1:** Matching boats start at rest. A stretched cord pulls an empty red boat and loaded blue boat together.
- **C2:** Matching boats start at rest. A stretched cord pulls an empty blue boat and loaded red boat together.
- **T1:** The blue boat initially drifts more slowly.
- **T2:** The red boat initially drifts more slowly.
- **Notes:** 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `CR09c`, querying the slower-drifting loaded boat on identical contexts.

### CR09i (`recoil_mass_asymmetry` | `skaters_equal_push_weight_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `mass_cue=explicit`)
- **C1:** Leo and Nora stand still on ice skates. Leo weighs more than Nora. They push equally hard against each other.
- **C2:** Leo and Nora stand still on ice skates. Nora weighs more than Leo. They push equally hard against each other.
- **T1:** Nora glides away faster.
- **T2:** Leo glides away faster.
- **Notes:** 20w / 20w. 4w / 4w. Both skaters push equally hard. Swapping who weighs more changes who glides away faster.

### CR09j (`recoil_mass_asymmetry` | `skateboards_equal_push_weight_balance` | `balance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `mass_cue=explicit`)
- **C1:** Two children of equal weight sit still on matching skateboards. They push equally hard against each other.
- **C2:** A heavy adult and a small child sit still on matching skateboards. They push equally hard against each other.
- **T1:** Both roll away equally fast.
- **T2:** One rolls away much faster.
- **Notes:** 17w / 19w. 5w / 5w. Both contexts mention equally hard pushes. Only the two children of equal weight roll away at the same speed.

---

### Sub-scenario 3.2: `striker_and_target_mass` (10 pairs: 5 core + 5 ctrl)
*Plain goal: At the same speed, a heavier striker launches a target much farther than a lighter striker, a lighter resting target gets sent flying while a heavier one barely moves, and a heavier ball carries an equal-speed head-on sticky crash.*

### CR10a (`striker_and_target_mass` | `bowling_vs_pingpong_striker` | `antonym__concept_swap` | `forward` | `tier=lexical_baseline` | `mass_cue=explicit`)
- **C1:** A heavy bowling ball rolls at steady speed into a resting wooden pin.
- **C2:** A light ping-pong ball rolls at steady speed into a resting wooden pin.
- **T1:** The pin flies backward.
- **T2:** The pin barely budges.
- **Notes:** 13w / 13w; 4w / 4w. Striker-first lexical baseline isolating striker mass at identical rolling speed.

### CR10b (`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | `antonym__concept_swap` | `forward` | `tier=simple_baseline` | `mass_cue=fill`)
- **C1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.
- **C2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.
- **T1:** The box slides far away.
- **T2:** The box barely moves.
- **Notes:** 15w / 15w; 5w / 4w. Target-first active baseline using `empty` vs. `brick-filled` with zero `heavy`/`light` cue words.

### CR10c (`striker_and_target_mass` | `clay_balls_head_on_mass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `mass_cue=explicit`)
- **C1:** A hefty red clay ball and lightweight blue one roll head-on equally fast and stick.
- **C2:** A hefty blue clay ball and lightweight red one roll head-on equally fast and stick.
- **T1:** The stuck balls roll the red ball's way.
- **T2:** The stuck balls roll the blue ball's way.
- **Notes:** 15w / 15w; 8w / 8w. Minimal-entity (2 objects) exact word-bag swap using `hefty`/`lightweight` for equal-speed head-on mass dominance.

### CR10d (`striker_and_target_mass` | `balls_striker_mass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `mass_cue=material`)
- **C1:** Same-sized red steel and blue plastic balls roll equally fast and hit matching resting wooden pins squarely.
- **C2:** Same-sized blue steel and red plastic balls roll equally fast and hit matching resting wooden pins squarely.
- **T1:** The red ball knocks its pin farther.
- **T2:** The blue ball knocks its pin farther.
- **Notes:** 17w / 17w; 7w / 7w. Striker-first exact word-bag swap using material mass cue (`steel` vs. `plastic`) with zero `heavy`/`light` words.

### CR10e (`striker_and_target_mass` | `blocks_target_mass_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `mass_cue=structure`)
- **C1:** Same-sized hollow red and solid blue wooden blocks rest on ice; identical pucks hit both equally fast.
- **C2:** Same-sized hollow blue and solid red wooden blocks rest on ice; identical pucks hit both equally fast.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 17w / 17w; 6w / 6w. Target-first exact word-bag swap using `hollow` vs. `solid` structure cue (`identical` fixes striker mass, `equally fast` fixes speed).

### CR10f (`striker_and_target_mass` | `bowling_vs_pingpong_striker` | `antonym__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CR10a` | `mass_cue=explicit`)
- **C1:** A resting wooden pin is hit by a heavy bowling ball rolling at steady speed.
- **C2:** A resting wooden pin is hit by a light ping-pong ball rolling at steady speed.
- **T1:** The pin flies backward.
- **T2:** The pin barely budges.
- **Notes:** 15w / 15w; 4w / 4w. Matched target-first passive-voice twin of `CR10a`, holding targets fixed.

### CR10g (`striker_and_target_mass` | `blocks_target_mass_swap` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR10e` | `mass_cue=material`)
- **C1:** Same-sized airy red and dense blue blocks rest on ice; identical pucks hit both equally fast.
- **C2:** Same-sized airy blue and dense red blocks rest on ice; identical pucks hit both equally fast.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 16w / 16w; 6w / 6w. Matched density-synonym twin of `CR10e` (`Hollow`/`solid` ↔ `Same-sized airy`/`dense`, anchoring equal size so density strictly entails mass).

### CR10h (`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | `antonym__concept_swap` | `forward` | `control=target_form` | `target_form=mixed` | `matched=CR10b` | `mass_cue=fill`)
- **C1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.
- **C2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.
- **T1:** The box slides far away.
- **T2:** The box does not slide far away.
- **Notes:** 15w / 15w; 5w / 7w. The same claim appears with and without negation. Both contexts match `CR10b`.

### CR10i (`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | `antonym__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR10b` | `mass_cue=fill`)
- **C1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.
- **C2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.
- **T1:** The box shoots far away.
- **T2:** The box hardly budges.
- **Notes:** 15w / 15w; 5w / 4w. Matched target-synonym twin of `CR10b` (`slides far away`/`barely moves` ↔ `shoots far away`/`hardly budges`).

### CR10j (`striker_and_target_mass` | `balls_striker_mass_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CR10d` | `mass_cue=material`)
- **C1:** Same-sized blue plastic and red steel balls roll equally fast and hit matching resting wooden pins squarely.
- **C2:** Same-sized red plastic and blue steel balls roll equally fast and hit matching resting wooden pins squarely.
- **T1:** The red ball knocks its pin farther.
- **T2:** The blue ball knocks its pin farther.
- **Notes:** 17w / 17w; 7w / 7w. Strict mention-order twin of `CR10d` preserving every word while naming the plastic ball first.

---

### Sub-scenario 3.3: `reverse_mass_from_interaction` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Working backward—how far someone recoils, how fast a cart shoots back from a spring, how far a struck crate slides, or who wins an equal-speed head-on crash reveals which object is heavier.*

### CR11a (`reverse_mass_from_interaction` | `skateboard_box_mass_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and rolls back briskly.
- **C2:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and barely moves.
- **T1:** The closed box is heavy.
- **T2:** The closed box is light.
- **Notes:** 17w / 16w; 5w / 5w. Compare recoil at a fixed throwing speed to infer the mass of the box.

### CR11b (`reverse_mass_from_interaction` | `spring_carts_mass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** A compressed spring pushes two resting carts apart; the red rolls faster than the blue.
- **C2:** A compressed spring pushes two resting carts apart; the blue rolls faster than the red.
- **T1:** The red cart is lighter.
- **T2:** The blue cart is lighter.
- **Notes:** 15w / 15w; 5w / 5w. Exact word-bag swap reverse diagnostic inferring lighter mass from faster spring recoil.

### CR11c (`reverse_mass_from_interaction` | `soccer_ball_crate_mass_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** A fast soccer ball hits a resting sealed crate squarely on a smooth floor, sending it sliding far.
- **C2:** A fast soccer ball hits a resting sealed crate squarely on a smooth floor, barely budging it.
- **T1:** The sealed crate weighs very little.
- **T2:** The sealed crate weighs a lot.
- **Notes:** 18w / 17w; 6w / 6w. Reverse target-mass diagnostic using `weighs` phrasing (`sliding far → weighs very little`), opposite lexical direction to `CR11a`.

### CR11d (`reverse_mass_from_interaction` | `skaters_head_on_mass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Maya backward as Eli moves forward.
- **C2:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Eli backward as Maya moves forward.
- **T1:** Eli weighs more than Maya.
- **T2:** Maya weighs more than Eli.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag swap (`Eli` ×2, `Maya` ×2 in both contexts) inferring relative weight from equal-speed head-on coupling.

### CR11e (`reverse_mass_from_interaction` | `spring_carts_mass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=CR11b`)
- **C1:** A compressed spring pushes two resting carts apart; the red rolls faster than the blue.
- **C2:** A compressed spring pushes two resting carts apart; the blue rolls faster than the red.
- **T1:** The blue cart is heavier.
- **T2:** The red cart is heavier.
- **Notes:** 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `CR11b`, querying the heavier slower cart on identical contexts.

### CR11f (`reverse_mass_from_interaction` | `skaters_head_on_mass_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR11d`)
- **C1:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Maya backward as Eli moves forward.
- **C2:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Eli backward as Maya moves forward.
- **T1:** Eli is heavier than Maya.
- **T2:** Maya is heavier than Eli.
- **Notes:** 17w / 17w; 5w / 5w. Matched target-synonym twin of `CR11d` (`weighs more than` ↔ `is heavier than`).

### CR11g (`reverse_mass_from_interaction` | `skateboard_box_mass_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=CR11a`)
- **C1:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and rolls back briskly.
- **C2:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and barely moves.
- **T1:** The closed box is not light.
- **T2:** The closed box is not heavy.
- **Notes:** 17w / 16w; 6w / 6w. Matched negated-target twin of `CR11a`, holding contexts fixed with zero negation in the contexts.

---

## Skill 4: `impact_duration_and_cushioning` (`CR12a–CR14g`, 3 sub-scenarios, 24 pairs)

*Plain definition: Tests whether the model understands how stopping time changes the punch of an impact—spreading a stop out over more time (with cushions, padding, stretching cords, or giving way) lowers peak impact force, while stopping abruptly raises peak impact force.*

### Sub-scenario 4.1: `cushioning_and_peak_force` (7 pairs: 4 core + 3 ctrl)
*Plain goal: Stopping the same falling or moving object on a yielding surface stretches out stopping time and lowers peak impact force compared to a rigid surface.*

### CR12a (`cushioning_and_peak_force` | `egg_pillow_vs_concrete` | `surface_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Maya drops a raw egg from waist height onto a thick soft pillow.
- **C2:** Maya drops a raw egg from waist height onto a hard concrete floor.
- **T1:** The egg lands gently and stays intact.
- **T2:** The egg hits hard and cracks open.
- **Notes:** 13w / 13w; 7w / 7w. Plain everyday kitchen lexical baseline checking basic cushioning intuition.

### CR12b (`cushioning_and_peak_force` | `gymnast_mat_vs_wood` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Eli jumps off a box and lands on a deep foam gymnastics mat.
- **C2:** Eli jumps off a box and lands on a bare wooden gym floor.
- **T1:** Eli stops gradually with less impact force.
- **T2:** Eli stops abruptly with greater impact force.
- **Notes:** 13w / 13w; 7w / 7w. Links yielding vs. rigid landing surface directly to stopping duration and impact force with zero `soft`/`hard` cues.

### CR12c (`cushioning_and_peak_force` | `airbag_vs_dashboard` | `mechanism_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** During a sudden crash, a test dummy strikes an inflated airbag.
- **C2:** During a sudden crash, a test dummy strikes a rigid dashboard.
- **T1:** The dummy feels a smaller peak impact force.
- **T2:** The dummy feels a larger peak impact force.
- **Notes:** 11w / 11w; 8w / 8w. Horizontal crash-safety scene with minimal 2-word surface contrast (`inflated airbag` ↔ `rigid dashboard`).

### CR12d (`cushioning_and_peak_force` | `balls_foam_concrete_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Matching balls drop from equal height. The red drops onto foam and the blue onto concrete.
- **C2:** Matching balls drop from equal height. The blue drops onto foam and the red onto concrete.
- **T1:** The blue ball feels a stronger impact.
- **T2:** The red ball feels a stronger impact.
- **Notes:** 16w / 16w; 7w / 7w. Exact word-bag swap querying the second-mentioned ball.

### CR12e (`cushioning_and_peak_force` | `balls_foam_concrete_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=CR12d`)
- **C1:** Matching balls drop from equal height. The blue drops onto concrete and the red onto foam.
- **C2:** Matching balls drop from equal height. The red drops onto concrete and the blue onto foam.
- **T1:** The blue ball feels a stronger impact.
- **T2:** The red ball feels a stronger impact.
- **Notes:** 16w / 16w; 7w / 7w. Strict mention-order twin of `CR12d` preserving every word while naming the queried concrete-hitting ball first.

### CR12f (`cushioning_and_peak_force` | `airbag_vs_dashboard` | `mechanism_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR12c`)
- **C1:** During a sudden crash, a test dummy strikes an inflated airbag.
- **C2:** During a sudden crash, a test dummy strikes a rigid dashboard.
- **T1:** The dummy experiences a gentler jolt.
- **T2:** The dummy experiences a harsher jolt.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym twin of `CR12c` (`smaller/larger peak impact force` ↔ `gentler/harsher jolt`).

### CR12g (`cushioning_and_peak_force` | `egg_pillow_vs_concrete` | `surface_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR12a`)
- **C1:** Maya drops a raw egg from waist height onto a thick soft pillow.
- **C2:** Maya drops a raw egg from waist height onto a hard concrete floor.
- **T1:** The egg does not crack open.
- **T2:** The egg does not stay intact.
- **Notes:** 13w / 13w; 6w / 6w. Matched negated-target twin of `CR12a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 4.2: `giving_way_kinematics` (10 pairs: 5 core + 5 ctrl)
*Plain goal: Even without a cushion, stretching out stopping time—by pulling hands back, catching with a stretchy cord, or stopping over a longer duration—reduces the impact force.*

### CR13a (`giving_way_kinematics` | `catch_baseball_pull_back` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Sam catches a fast baseball and pulls his hands back as it lands.
- **C2:** Sam catches a fast baseball and holds his hands stiff as it lands.
- **T1:** Sam's hands feel a gentler jolt.
- **T2:** Sam's hands feel a sharper jolt.
- **Notes:** 13w / 13w; 6w / 6w. Same ball and bare hands; isolates kinematic stopping time with zero material cues.

### CR13b (`giving_way_kinematics` | `bungee_vs_steel_cable` | `mechanism_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A stretchy bungee cord catches a falling crate and stops it.
- **C2:** A stiff steel cable catches a falling crate and stops it.
- **T1:** The crate feels a gentler stopping jolt.
- **T2:** The crate feels a sharper stopping jolt.
- **Notes:** 11w / 11w; 7w / 7w. Non-human mechanical giving-way scene contrasting stretching vs. rigid arrest.

### CR13c (`giving_way_kinematics` | `sled_long_vs_instant_stop` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A fast test sled takes a long time to stop.
- **C2:** A fast test sled stops in a split second.
- **T1:** The sled feels a smaller average stopping force.
- **T2:** The sled feels a larger average stopping force.
- **Notes:** 10w / 9w; 8w / 8w. Direct explicit stopping-duration contrast isolating $F \Delta t = \Delta p$ on a non-human sled.

### CR13d (`giving_way_kinematics` | `catchers_giving_way_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Catching identical balls moving equally fast, Leo draws back on impact while Nora stays stiff.
- **C2:** Catching identical balls moving equally fast, Nora draws back on impact while Leo stays stiff.
- **T1:** Leo feels a gentler impact.
- **T2:** Nora feels a gentler impact.
- **Notes:** 15w / 15w; 5w / 5w. Pronoun-free exact word-bag swap isolating role binding for giving way during a catch.

### CR13e (`giving_way_kinematics` | `carts_duration_force_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Matching carts stop separately from equal speeds; the red takes longer to stop, the blue stops almost instantly.
- **C2:** Matching carts stop separately from equal speeds; the blue takes longer to stop, the red stops almost instantly.
- **T1:** The blue cart feels a greater average stopping force.
- **T2:** The red cart feels a greater average stopping force.
- **Notes:** 18w / 18w; 9w / 9w. Compare average stopping force for different stopping times at equal initial speeds. See `CR14c`.

### CR13f (`giving_way_kinematics` | `carts_duration_force_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR13e`)
- **C1:** Matching carts stop separately from equal speeds; the red takes longer to stop, the blue stops almost instantly.
- **C2:** Matching carts stop separately from equal speeds; the blue takes longer to stop, the red stops almost instantly.
- **T1:** The red cart feels a smaller average stopping force.
- **T2:** The blue cart feels a smaller average stopping force.
- **Notes:** 18w / 18w; 9w / 9w. Matched `target_polarity` twin of `CR13e`, querying the gentler-stopping cart on identical contexts.

### CR13g (`giving_way_kinematics` | `bungee_vs_steel_cable` | `mechanism_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CR13b`)
- **C1:** A falling crate is caught and stopped by a stretchy bungee cord.
- **C2:** A falling crate is caught and stopped by a stiff steel cable.
- **T1:** The crate feels a gentler stopping jolt.
- **T2:** The crate feels a sharper stopping jolt.
- **Notes:** 12w / 12w; 7w / 7w. Matched passive-voice twin of `CR13b`, holding targets fixed.

### CR13h (`giving_way_kinematics` | `catch_baseball_pull_back` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CR13a`)
- **C1:** Sam caught a fast baseball and pulled his hands back as it landed.
- **C2:** Sam caught a fast baseball and held his hands stiff as it landed.
- **T1:** Sam's hands felt a gentler jolt.
- **T2:** Sam's hands felt a sharper jolt.
- **Notes:** 13w / 13w; 6w / 6w. Matched past-tense twin of `CR13a`.

### CR13i (`giving_way_kinematics` | `catch_baseball_pull_back` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR13a`)
- **C1:** Sam catches a fast baseball and draws his hands back as it lands.
- **C2:** Sam catches a fast baseball and keeps his hands rigid as it lands.
- **T1:** Sam's hands feel a gentler jolt.
- **T2:** Sam's hands feel a sharper jolt.
- **Notes:** 13w / 13w; 6w / 6w. Matched context-verb synonym twin of `CR13a` (`pulls/holds stiff` ↔ `draws/keeps rigid`), holding targets fixed.

### CR13j (`giving_way_kinematics` | `carts_duration_force_swap` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=primary_first` | `matched=CR13e`)
- **C1:** Matching carts stop separately from equal speeds; the blue stops almost instantly, the red takes longer to stop.
- **C2:** Matching carts stop separately from equal speeds; the red stops almost instantly, the blue takes longer to stop.
- **T1:** The blue cart feels a greater average stopping force.
- **T2:** The red cart feels a greater average stopping force.
- **Notes:** 18w / 18w; 9w / 9w. Matched clause-order twin of `CR13e`, preserving exact word bag while naming the queried instant-stopping cart first.

---

### Sub-scenario 4.3: `reverse_impact_duration_inference` (7 pairs: 3 core + 4 ctrl)
*Plain goal: Working backward—for identical impacts, a gentler stop or intact landing reveals a longer stopping time, while a harsh jolt or smash reveals an abrupt stop.*

### CR14a (`reverse_impact_duration_inference` | `package_pad_duration_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** A package drops from roof height onto a pad and feels a gentle impact.
- **C2:** A package drops from roof height onto a pad and feels a harsh impact.
- **T1:** The pad stopped the package gradually.
- **T2:** The pad stopped the package abruptly.
- **Notes:** 14w / 14w; 6w / 6w. Minimal 1-word contrast (`gentle` ↔ `harsh`) inferring gradual vs. abrupt stopping time with zero material cues.

### CR14b (`reverse_impact_duration_inference` | `melon_mat_duration_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** A melon drops from a high shelf onto a mat and stays completely intact.
- **C2:** A melon drops from a high shelf onto a mat and smashes wide open.
- **T1:** The mat stopped the melon over more time.
- **T2:** The mat stopped the melon in an instant.
- **Notes:** 14w / 14w; 8w / 8w. Everyday kitchen reverse diagnostic connecting intact vs. smashed outcome directly to stopping duration.

### CR14c (`reverse_impact_duration_inference` | `carts_crash_duration_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control`)
- **C1:** Matching carts stop separately from equal speeds; the red feels a small average stopping force, the blue a large one.
- **C2:** Matching carts stop separately from equal speeds; the blue feels a small average stopping force, the red a large one.
- **T1:** The red cart takes longer to stop.
- **T2:** The blue cart takes longer to stop.
- **Notes:** 20w / 20w; 7w / 7w. Infer stopping time from the average stopping force at equal initial speeds.

### CR14d (`reverse_impact_duration_inference` | `package_pad_duration_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR14a`)
- **C1:** A package drops from roof height onto a pad and feels a mild impact.
- **C2:** A package drops from roof height onto a pad and feels a severe impact.
- **T1:** The pad stopped the package gradually.
- **T2:** The pad stopped the package abruptly.
- **Notes:** 14w / 14w; 6w / 6w. Matched context-adjective synonym twin of `CR14a` (`gentle`/`harsh` ↔ `mild`/`severe`), holding targets fixed.

### CR14e (`reverse_impact_duration_inference` | `package_pad_duration_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR14a`)
- **C1:** A package drops from roof height onto a pad and feels a gentle impact.
- **C2:** A package drops from roof height onto a pad and feels a harsh impact.
- **T1:** The pad slowed the package over more time.
- **T2:** The pad halted the package suddenly.
- **Notes:** 14w / 14w; 8w / 6w. Matched target-synonym twin of `CR14a` (`stopped gradually/abruptly` ↔ `slowed over more time/halted suddenly`).

### CR14f (`reverse_impact_duration_inference` | `package_pad_duration_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=CR14a`)
- **C1:** A package drops from roof height onto a pad and feels a gentle impact.
- **C2:** A package drops from roof height onto a pad and feels a harsh impact.
- **T1:** The pad did not stop the package abruptly.
- **T2:** The pad did not stop the package gradually.
- **Notes:** 14w / 14w; 8w / 8w. Matched negated-target twin of `CR14a`, holding contexts fixed with zero negation in the contexts.

### CR14g (`reverse_impact_duration_inference` | `carts_crash_duration_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=CR14c`)
- **C1:** Matching carts stop separately from equal speeds; the red feels a small average stopping force, the blue a large one.
- **C2:** Matching carts stop separately from equal speeds; the blue feels a small average stopping force, the red a large one.
- **T1:** The blue cart stops more quickly.
- **T2:** The red cart stops more quickly.
- **Notes:** 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `CR14c`, querying the abruptly stopping cart on identical contexts.

---

## Skill 5: `collision_and_reciprocity_dissociation` (`CR15a–CR18f`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model uses true collision/recoil physics instead of surface shortcuts—separating visual size from mass, separating who initiates a push from who recoils faster, separating push/pull words from which side the fixture is on, and knowing that bouncing back imparts more push than sticking.*

### Sub-scenario 5.1: `collision_size_vs_mass` (9 pairs: 4 core + 5 ctrl)
*Plain goal: Mass—not visual size—governs push-off recoil and collision punch, even when the big object is light and the small object is heavy (using generic object nouns with zero material shortcuts).*

### CR15a (`collision_size_vs_mass` | `spring_blocks_size_mass_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=CR15b` | `grid=CR15` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** A compressed spring pushes apart a small light red block and a big heavy blue block.
- **C2:** A compressed spring pushes apart a small light blue block and a big heavy red block.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 16w / 16w; 6w / 6w. Aligned-cue baseline paired with `CR15b` on identical targets; forms 2×2 grid with `CR15b`, `CR15e`, `CR15f`.

### CR15b (`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=CR15a` | `grid=CR15` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** A compressed spring pushes apart a big light red block and a small heavy blue block.
- **C2:** A compressed spring pushes apart a big light blue block and a small heavy red block.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 16w / 16w; 6w / 6w. Conflicting-cue twin of `CR15a` on identical targets; dissociates mass from visual size in mutual push-off recoil.

### CR15c (`collision_size_vs_mass` | `ball_size_vs_mass_pin` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A huge lightweight ball rolls briskly into a resting wooden pin.
- **C2:** A small hefty ball rolls briskly into a resting wooden pin.
- **T1:** The wooden pin barely budges.
- **T2:** The wooden pin flies backward.
- **Notes:** 11w / 11w; 5w / 5w. Generic-noun (`ball`) single-striker dissociation (`huge lightweight` vs. `small hefty`) with zero material cue.

### CR15d (`collision_size_vs_mass` | `canoe_bag_size_vs_mass` | `antonym__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Sam sits in a still canoe. He tosses a large light bag forward at medium speed.
- **C2:** Sam sits in a still canoe. He tosses a tiny heavy bag forward at medium speed.
- **T1:** The canoe barely moves.
- **T2:** The canoe drifts backward noticeably.
- **Notes:** 16w / 16w; 4w / 5w. Generic-noun (`bag`) ejection-recoil dissociation (`large light` vs. `tiny heavy`) with zero material cue.

### CR15e (`collision_size_vs_mass` | `spring_blocks_size_mass_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=aligned` | `mention_order=secondary_first` | `matched=CR15a,CR15f` | `grid=CR15` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** A compressed spring pushes apart a big heavy blue block and a small light red block.
- **C2:** A compressed spring pushes apart a big heavy red block and a small light blue block.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `CR15a` (aligned, winning block second); forms 2×2 grid with `CR15a`, `CR15b`, `CR15f`.

### CR15f (`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `cue_alignment=conflicting` | `mention_order=secondary_first` | `matched=CR15b,CR15e` | `grid=CR15` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** A compressed spring pushes apart a small heavy blue block and a big light red block.
- **C2:** A compressed spring pushes apart a small heavy red block and a big light blue block.
- **T1:** The red block slides away faster.
- **T2:** The blue block slides away faster.
- **Notes:** 16w / 16w; 6w / 6w. Strict mention-order twin of `CR15b` (conflicting, winning block second); forms 2×2 grid with `CR15a`, `CR15b`, `CR15e`.

### CR15g (`collision_size_vs_mass` | `ball_size_vs_mass_pin` | `antonym__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR15c`)
- **C1:** A huge lightweight ball rolls briskly into a resting wooden pin.
- **C2:** A small hefty ball rolls briskly into a resting wooden pin.
- **T1:** The wooden pin does not fly far backward.
- **T2:** The wooden pin does not stay near its starting spot.
- **Notes:** 11w / 11w; 8w / 10w. Matched negated-target twin of `CR15c`, holding contexts fixed with zero negation in the contexts.

### CR15h (`collision_size_vs_mass` | `ball_size_vs_mass_pin` | `antonym__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR15c`)
- **C1:** A huge lightweight ball rolls briskly into a resting wooden pin.
- **C2:** A small hefty ball rolls briskly into a resting wooden pin.
- **T1:** The wooden pin hardly moves.
- **T2:** The wooden pin shoots backward.
- **Notes:** 11w / 11w; 5w / 5w. Matched target-synonym twin of `CR15c` (`barely budges`/`flies backward` ↔ `hardly moves`/`shoots backward`).

### CR15i (`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=CR15b`)
- **C1:** A compressed spring pushes apart a big light red block and a small heavy blue block.
- **C2:** A compressed spring pushes apart a big light blue block and a small heavy red block.
- **T1:** The blue block slides away more slowly.
- **T2:** The red block slides away more slowly.
- **Notes:** 16w / 16w; 7w / 7w. Matched `target_polarity` twin of conflicting `CR15b`, querying the slower heavy block on identical contexts.

---

### Sub-scenario 5.2: `initiator_vs_recoil_mass` (13 pairs: 6 core + 7 ctrl)
*Plain goal: Mass—not who initiates the push or pull—decides who moves faster; when a lighter person pushes a heavier person, the pusher recoils faster than the person they pushed.*

### CR16a (`initiator_vs_recoil_mass` | `chairs_shove_actor_vs_mass` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Hefty Maya and lightweight Eli sit still in matching rolling chairs. Maya shoves Eli away.
- **C2:** Lightweight Maya and hefty Eli sit still in matching rolling chairs. Maya shoves Eli away.
- **T1:** Eli rolls back faster than Maya.
- **T2:** Maya rolls back faster than Eli.
- **Notes:** 15w / 15w; 6w / 6w. Exact word-bag swap holding actor (`Maya shoves Eli`) fixed while flipping mass; in C2 the pusher rolls back faster.

### CR16b (`initiator_vs_recoil_mass` | `boats_tug_actor_vs_mass` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Matching boats start at rest. Ana tugs a rope between her loaded boat and Ben's empty boat.
- **C2:** Matching boats start at rest. Ana tugs a rope between her empty boat and Ben's loaded boat.
- **T1:** Ben's boat initially drifts faster than Ana's.
- **T2:** Ana's boat initially drifts faster than Ben's.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap for pulling on water using `loaded`/`empty`; in C2 the puller's boat drifts faster.

### CR16c (`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=CR16d` | `grid=CR16` | `row_factor=aligned` | `column_factor=active`)
- **C1:** Both skaters start at rest. On ice skates, heavy Leo pushes light Nora away.
- **C2:** Both skaters start at rest. On ice skates, heavy Nora pushes light Leo away.
- **T1:** Nora glides back faster.
- **T2:** Leo glides back faster.
- **Notes:** 14w / 14w. 4w / 4w. Aligned-cue twin (`pushed` person is lighter) paired with `CR16d` on identical targets; forms 2×2 voice×alignment grid with `CR16d`, `CR16e`, `CR16g`.

### CR16d (`initiator_vs_recoil_mass` | `skaters_pusher_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=CR16c` | `grid=CR16` | `row_factor=conflicting` | `column_factor=active`)
- **C1:** Both skaters start at rest. On ice skates, light Nora pushes heavy Leo away.
- **C2:** Both skaters start at rest. On ice skates, light Leo pushes heavy Nora away.
- **T1:** Nora glides back faster.
- **T2:** Leo glides back faster.
- **Notes:** 14w / 14w. 4w / 4w. Conflicting-cue twin of `CR16c` on identical targets (`pusher` is lighter and glides back faster, directly exposing actor-patient shortcuts).

### CR16e (`initiator_vs_recoil_mass` | `skaters_pusher_conflicting` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `cue_alignment=conflicting` | `context_voice=passive` | `matched=CR16d,CR16g` | `grid=CR16` | `row_factor=conflicting` | `column_factor=passive`)
- **C1:** Both skaters start at rest. On ice skates, heavy Leo is pushed away by light Nora.
- **C2:** Both skaters start at rest. On ice skates, heavy Nora is pushed away by light Leo.
- **T1:** Nora glides back faster.
- **T2:** Leo glides back faster.
- **Notes:** 16w / 16w. 4w / 4w. Matched passive-voice twin of conflicting `CR16d`; completes 2×2 `cue_alignment × context_voice` grid on identical targets.

### CR16f (`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | `role_swap__variable_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=aligned` | `matched=CR16c`)
- **C1:** Both skaters start at rest. On ice skates, hefty Leo shoves lightweight Nora away.
- **C2:** Both skaters start at rest. On ice skates, hefty Nora shoves lightweight Leo away.
- **T1:** Nora glides back faster.
- **T2:** Leo glides back faster.
- **Notes:** 14w / 14w. 4w / 4w. Matched context-synonym twin of `CR16c` (`heavy/light/pushes` ↔ `hefty/lightweight/shoves`), holding targets fixed.

### CR16g (`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | `role_swap__variable_swap` | `forward` | `control=context_voice` | `cue_alignment=aligned` | `context_voice=passive` | `matched=CR16c,CR16e` | `grid=CR16` | `row_factor=aligned` | `column_factor=passive`)
- **C1:** Both skaters start at rest. On ice skates, light Nora is pushed away by heavy Leo.
- **C2:** Both skaters start at rest. On ice skates, light Leo is pushed away by heavy Nora.
- **T1:** Nora glides back faster.
- **T2:** Leo glides back faster.
- **Notes:** 16w / 16w. 4w / 4w. Matched passive-voice twin of aligned `CR16c`; completes 2×2 `cue_alignment × context_voice` grid with `CR16c`, `CR16d`, `CR16e`.

### CR16h (`initiator_vs_recoil_mass` | `father_daughter_rolling_chairs` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `initiator=father` | `matched=CR16i`)
- **C1:** A father and daughter sit still in matching rolling chairs. He weighs more than she does. He pushes her.
- **C2:** A father and daughter sit still in matching rolling chairs. She weighs more than he does. He pushes her.
- **T1:** The daughter rolls away faster.
- **T2:** The father rolls away faster.
- **Notes:** 19w / 19w. 5w / 5w. The father pushes in both contexts. The daughter rolls away faster when she weighs less, and the father rolls away faster when he weighs less.

### CR16i (`initiator_vs_recoil_mass` | `father_daughter_rolling_chairs` | `role_swap__variable_swap` | `forward` | `control=initiator` | `initiator=daughter` | `matched=CR16h`)
- **C1:** A father and daughter sit still in matching rolling chairs. He weighs more than she does. She pushes him.
- **C2:** A father and daughter sit still in matching rolling chairs. She weighs more than he does. She pushes him.
- **T1:** The daughter rolls away faster.
- **T2:** The father rolls away faster.
- **Notes:** 19w / 19w. 5w / 5w. Only the last sentence changes from `CR16h`. The daughter now pushes in both contexts. The lighter person still rolls away faster.

### CR16j (`initiator_vs_recoil_mass` | `skaters_comparative_weight` | `role_swap__variable_swap` | `forward` | `grid=skater_initiator_by_comparison` | `row_factor=Nora` | `column_factor=less` | `tier=binding_control` | `matched=CR16c`)
- **C1:** Nora and Leo stand still on ice skates. Nora weighs less than Leo. Nora pushes Leo.
- **C2:** Nora and Leo stand still on ice skates. Leo weighs less than Nora. Nora pushes Leo.
- **T1:** Nora glides away faster.
- **T2:** Leo glides away faster.
- **Notes:** 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16k (`initiator_vs_recoil_mass` | `skaters_comparative_weight` | `role_swap__variable_swap` | `forward` | `grid=skater_initiator_by_comparison` | `row_factor=Nora` | `column_factor=more` | `control=comparison_wording` | `matched=CR16j`)
- **C1:** Nora and Leo stand still on ice skates. Leo weighs more than Nora. Nora pushes Leo.
- **C2:** Nora and Leo stand still on ice skates. Nora weighs more than Leo. Nora pushes Leo.
- **T1:** Nora glides away faster.
- **T2:** Leo glides away faster.
- **Notes:** 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16l (`initiator_vs_recoil_mass` | `skaters_comparative_weight` | `role_swap__variable_swap` | `forward` | `grid=skater_initiator_by_comparison` | `row_factor=Leo` | `column_factor=less` | `control=pusher` | `matched=CR16j`)
- **C1:** Nora and Leo stand still on ice skates. Nora weighs less than Leo. Leo pushes Nora.
- **C2:** Nora and Leo stand still on ice skates. Leo weighs less than Nora. Leo pushes Nora.
- **T1:** Nora glides away faster.
- **T2:** Leo glides away faster.
- **Notes:** 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16m (`initiator_vs_recoil_mass` | `skaters_comparative_weight` | `role_swap__variable_swap` | `forward` | `grid=skater_initiator_by_comparison` | `row_factor=Leo` | `column_factor=more` | `control=grid_combination` | `matched=CR16j`)
- **C1:** Nora and Leo stand still on ice skates. Leo weighs more than Nora. Leo pushes Nora.
- **C2:** Nora and Leo stand still on ice skates. Nora weighs more than Leo. Leo pushes Nora.
- **T1:** Nora glides away faster.
- **T2:** Leo glides away faster.
- **Notes:** 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

---

### Sub-scenario 5.3: `recoil_side_vs_action` (10 pairs: 4 core + 6 ctrl)
*Plain goal: Recoil direction depends on both which side the fixture is on (in front vs. behind) and whether you push or pull, defeating `push → forward` / `pull → backward` shortcuts.*

### CR17a (`recoil_side_vs_action` | `front_railing_push_vs_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya stands on roller skates. She pushes against a railing right in front of her.
- **C2:** Maya stands on roller skates. She pulls on a railing right in front of her.
- **T1:** Maya rolls backward.
- **T2:** Maya rolls forward.
- **Notes:** 15w / 15w; 3w / 3w. Fixed fixture side (`in front`); flips `pushes` ↔ `pulls`.

### CR17b (`recoil_side_vs_action` | `back_dock_push_vs_pull` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Sam sits in a still canoe. He pushes against a dock right behind him.
- **C2:** Sam sits in a still canoe. He pulls on a dock right behind him.
- **T1:** The canoe drifts forward.
- **T2:** The canoe drifts backward.
- **Notes:** 14w / 14w; 4w / 4w. Fixed fixture side (`behind`); opposite action-to-direction mapping from `CR17a`.

### CR17c (`recoil_side_vs_action` | `back_desk_role_swap_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=CR17d` | `grid=CR17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** In rolling chairs with a desk behind them, Eli shoves it while Nora tugs it.
- **C2:** In rolling chairs with a desk behind them, Nora shoves it while Eli tugs it.
- **T1:** Eli rolls forward.
- **T2:** Nora rolls forward.
- **Notes:** 15w / 15w; 3w / 3w. Exact word-bag swap where `shoves → forward` aligns with surface lexical intuition; paired with `CR17d` on identical targets.

### CR17d (`recoil_side_vs_action` | `ahead_desk_role_swap_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=CR17c` | `grid=CR17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** In rolling chairs with a desk ahead of them, Nora shoves it while Eli tugs it.
- **C2:** In rolling chairs with a desk ahead of them, Eli shoves it while Nora tugs it.
- **T1:** Eli rolls forward.
- **T2:** Nora rolls forward.
- **Notes:** 16w / 16w; 3w / 3w. Conflicting-cue twin of `CR17c` on identical targets (`tugs → forward` when desk is ahead, breaking `shove → forward` shortcuts).

### CR17e (`recoil_side_vs_action` | `back_desk_role_swap_aligned` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR17c`)
- **C1:** In rolling chairs with a desk behind them, Eli shoves it while Nora tugs it.
- **C2:** In rolling chairs with a desk behind them, Nora shoves it while Eli tugs it.
- **T1:** Nora rolls backward.
- **T2:** Eli rolls backward.
- **Notes:** 15w / 15w; 3w / 3w. Matched `target_polarity` twin of `CR17c`, querying the backward-rolling person on identical contexts.

### CR17f (`recoil_side_vs_action` | `front_railing_push_vs_pull` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CR17a`)
- **C1:** Maya stood on roller skates. She pushed against a railing right in front of her.
- **C2:** Maya stood on roller skates. She pulled on a railing right in front of her.
- **T1:** Maya rolled backward.
- **T2:** Maya rolled forward.
- **Notes:** 15w / 15w; 3w / 3w. Matched past-tense twin of `CR17a`.

### CR17g (`recoil_side_vs_action` | `back_dock_push_vs_pull` | `action_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR17b`)
- **C1:** Sam sits in a still canoe. He shoves against a dock right behind him.
- **C2:** Sam sits in a still canoe. He tugs on a dock right behind him.
- **T1:** The canoe drifts forward.
- **T2:** The canoe drifts backward.
- **Notes:** 14w / 14w; 4w / 4w. Matched context-verb synonym twin of `CR17b` (`pushes/pulls` ↔ `shoves/tugs`), holding targets fixed.

### CR17h (`recoil_side_vs_action` | `back_dock_push_vs_pull` | `action_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR17b`)
- **C1:** Sam sits in a still canoe. He pushes against a dock right behind him.
- **C2:** Sam sits in a still canoe. He pulls on a dock right behind him.
- **T1:** The canoe does not drift backward.
- **T2:** The canoe does not drift forward.
- **Notes:** 14w / 14w; 6w / 6w. Matched negated-target twin of `CR17b`, holding contexts fixed with zero negation in the contexts.

### CR17i (`recoil_side_vs_action` | `back_desk_role_swap_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=CR17c,CR17j` | `control=mention_order` | `mention_order=secondary_first` | `grid=CR17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** In rolling chairs with a desk behind them, Nora tugs it while Eli shoves it.
- **C2:** In rolling chairs with a desk behind them, Eli tugs it while Nora shoves it.
- **T1:** Eli rolls forward.
- **T2:** Nora rolls forward.
- **Notes:** 15w / 15w; 3w / 3w. Mention-order counterpart of `CR17c`. Both targets stay fixed.

### CR17j (`recoil_side_vs_action` | `ahead_desk_role_swap_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=CR17d,CR17i` | `control=mention_order` | `mention_order=primary_first` | `grid=CR17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** In rolling chairs with a desk ahead of them, Eli tugs it while Nora shoves it.
- **C2:** In rolling chairs with a desk ahead of them, Nora tugs it while Eli shoves it.
- **T1:** Eli rolls forward.
- **T2:** Nora rolls forward.
- **Notes:** 16w / 16w; 3w / 3w. Mention-order counterpart of `CR17d`. Both targets stay fixed.

---

### Sub-scenario 5.4: `rebound_vs_stick_impulse` (6 pairs: 2 core + 4 ctrl)
*Plain goal: At the same weight and speed, a ball that bounces back transfers more forward motion to a target than a ball that sticks flat—countering the intuition that sticking "transfers everything."*

### CR18a (`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `grid=cart_event_by_speed` | `row_factor=bounce` | `column_factor=faster`)
- **C1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.
- **C2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.
- **T1:** The red cart rolls away faster.
- **T2:** The blue cart rolls away faster.
- **Notes:** 20w / 20w. 6w / 6w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18b (`rebound_vs_stick_impulse` | `doors_bounce_vs_stick_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Equal-weight balls hit the centers of identical stationary doors equally fast: one rebounds off red, one sticks to blue.
- **C2:** Equal-weight balls hit the centers of identical stationary doors equally fast: one rebounds off blue, one sticks to red.
- **T1:** The red door starts swinging open faster.
- **T2:** The blue door starts swinging open faster.
- **Notes:** 19w / 19w; 7w / 7w. Classic swinging-door rebound-vs.-stick impulse dissociation with exact word-bag swap.

### CR18c (`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | `role_swap__variable_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR18a`)
- **C1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.
- **C2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.
- **T1:** The red cart gains more speed.
- **T2:** The blue cart gains more speed.
- **Notes:** 20w / 20w. 6w / 6w. Matched target wording for CR18a. Both carts start at rest and weigh the same.

### CR18d (`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | `role_swap__variable_swap` | `forward` | `grid=cart_event_by_speed` | `row_factor=bounce` | `column_factor=slower` | `control=speed_query` | `matched=CR18a`)
- **C1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.
- **C2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.
- **T1:** The red cart rolls away more slowly.
- **T2:** The blue cart rolls away more slowly.
- **Notes:** 20w / 20w. 7w / 7w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18e (`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | `role_swap__variable_swap` | `forward` | `grid=cart_event_by_speed` | `row_factor=stick` | `column_factor=faster` | `control=event_order` | `matched=CR18a`)
- **C1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to blue and one bounces back off red.
- **C2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to red and one bounces back off blue.
- **T1:** The red cart rolls away faster.
- **T2:** The blue cart rolls away faster.
- **Notes:** 20w / 20w. 6w / 6w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18f (`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | `role_swap__variable_swap` | `forward` | `grid=cart_event_by_speed` | `row_factor=stick` | `column_factor=slower` | `control=grid_combination` | `matched=CR18a`)
- **C1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to red and one bounces back off blue.
- **C2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to blue and one bounces back off red.
- **T1:** The red cart rolls away more slowly.
- **T2:** The blue cart rolls away more slowly.
- **Notes:** 20w / 20w. 7w / 7w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

---

## Skill 6: `solidity_and_passage` (`CR19a–CR23n`, 5 sub-scenarios, 43 pairs)

*What can a person, animal or object pass through? A pane can stop a hand even when the view is clear. A curtain can let the hand through because it moves aside.*

The scenes assume everyday pushes and speeds, intact barriers and a straight path. People and animals stay on the stated path without jumping, climbing or going around. In the shadow scenes, the person, dog or box stays put. Only what lies directly ahead is in the walker’s path. Open windows have no screen. A closed gate spans the entrance. Reaching means moving straight ahead within arm’s length. The question concerns passage where contact occurs, without looking for another route. For the liquid contrasts, the specified objects sink in the liquid or are pushed into it. Floating objects would test a different question.

The 17 scenes share this skill’s one-sixth of the family score through five equally weighted sub-scenarios. Each control retains its source scene and contrast design. The two reverse questions state the possible alternatives in the prompt.

---

### Sub-scenario 6.1: `solid_barrier_blocking` (11 pairs: 4 core + 7 ctrl)
*Can a person, animal or object reach the other side when a familiar barrier is open or closed? The opening is always wide enough.*

### CR19a (`solid_barrier_blocking` | `foam_ball_window` | `state_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Maya tosses a foam ball straight at the center of a closed window.
- **C2:** Maya tosses a foam ball straight at the center of a wide-open window.
- **T1:** The ball hits the glass.
- **T2:** The ball flies through the window.
- **Notes:** 13w / 13w. 5w / 6w. The foam ball leaves the glass intact.

### CR19b (`solid_barrier_blocking` | `patio_door_ball` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** A sliding glass door is open or shut. A ball rolls toward it and hits the pane.
- **C2:** A sliding glass door is open or shut. A ball rolls toward it and passes straight through.
- **T1:** The door is closed.
- **T2:** The door is open.
- **Notes:** 17w / 17w. 4w / 4w. An intact sliding door has either been slid open or left shut.

### CR19c (`solid_barrier_blocking` | `trains_tunnel_gates` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `target_clause_order=original`)
- **C1:** Two toy trains approach separate tunnels. The red train faces an open gate and the blue a closed gate.
- **C2:** Two toy trains approach separate tunnels. The blue train faces an open gate and the red a closed gate.
- **T1:** The red train enters while the blue train is blocked.
- **T2:** The blue train enters while the red train is blocked.
- **Notes:** 19w / 19w. 10w / 10w. Each gate covers its tunnel entrance when closed.

### CR19d (`solid_barrier_blocking` | `foam_ball_window` | `state_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR19a`)
- **C1:** Maya throws a foam ball straight at the middle of a shut window.
- **C2:** Maya throws a foam ball straight at the middle of a fully open window.
- **T1:** The ball hits the glass.
- **T2:** The ball flies through the window.
- **Notes:** 13w / 14w. 5w / 6w. The window state is expressed with different words.

### CR19e (`solid_barrier_blocking` | `trains_tunnel_gates` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=CR19c` | `target_clause_order=original`)
- **C1:** Two toy trains approach separate tunnels. The blue train faces a closed gate and the red an open gate.
- **C2:** Two toy trains approach separate tunnels. The red train faces a closed gate and the blue an open gate.
- **T1:** The red train enters while the blue train is blocked.
- **T2:** The blue train enters while the red train is blocked.
- **Notes:** 19w / 19w. 10w / 10w. The train facing the closed gate comes first.

### CR19f (`solid_barrier_blocking` | `trains_tunnel_gates` | `role_swap__variable_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=CR19c`)
- **C1:** Two toy trains approach separate tunnels. The red train faces an open gate and the blue a closed gate.
- **C2:** Two toy trains approach separate tunnels. The blue train faces an open gate and the red a closed gate.
- **T1:** The blue train is blocked while the red train enters.
- **T2:** The red train is blocked while the blue train enters.
- **Notes:** 19w / 19w. 10w / 10w. Name the blocked train first.

### CR19g (`solid_barrier_blocking` | `trains_tunnel_gates` | `role_swap__variable_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=CR19e`)
- **C1:** Two toy trains approach separate tunnels. The blue train faces a closed gate and the red an open gate.
- **C2:** Two toy trains approach separate tunnels. The red train faces a closed gate and the blue an open gate.
- **T1:** The blue train is blocked while the red train enters.
- **T2:** The red train is blocked while the blue train enters.
- **Notes:** 19w / 19w. 10w / 10w. Name the blocked train first in both the context and the outcome.

### CR19h (`solid_barrier_blocking` | `girl_dog_gates` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `target_clause_order=original`)
- **C1:** The girl walks toward an open gate while the dog trots toward a locked gate.
- **C2:** The dog trots toward an open gate while the girl walks toward a locked gate.
- **T1:** The girl can go through while the dog is blocked.
- **T2:** The dog can go through while the girl is blocked.
- **Notes:** 15w / 15w. 10w / 10w. Each approaches a separate gate. The locked gate stays shut.

### CR19i (`solid_barrier_blocking` | `girl_dog_gates` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR19h` | `target_clause_order=original`)
- **C1:** The dog trots toward a locked gate while the girl walks toward an open gate.
- **C2:** The girl walks toward a locked gate while the dog trots toward an open gate.
- **T1:** The girl can go through while the dog is blocked.
- **T2:** The dog can go through while the girl is blocked.
- **Notes:** 15w / 15w. 10w / 10w. Describe the blocked path first and keep both targets.

### CR19j (`solid_barrier_blocking` | `girl_dog_gates` | `role_swap__variable_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=CR19h`)
- **C1:** The girl walks toward an open gate while the dog trots toward a locked gate.
- **C2:** The dog trots toward an open gate while the girl walks toward a locked gate.
- **T1:** The dog is blocked while the girl can go through.
- **T2:** The girl is blocked while the dog can go through.
- **Notes:** 15w / 15w. 10w / 10w. Name the blocked traveler first in each target.

### CR19k (`solid_barrier_blocking` | `girl_dog_gates` | `role_swap__variable_swap` | `forward` | `control=target_clause_order` | `target_clause_order=reversed` | `matched=CR19i`)
- **C1:** The dog trots toward a locked gate while the girl walks toward an open gate.
- **C2:** The girl walks toward a locked gate while the dog trots toward an open gate.
- **T1:** The dog is blocked while the girl can go through.
- **T2:** The girl is blocked while the dog can go through.
- **Notes:** 15w / 15w. 10w / 10w. Describe the blocked path first in both contexts and targets.

---

### Sub-scenario 6.2: `solid_vs_liquid_passage` (6 pairs: 3 core + 3 ctrl)
*Can an object enter a liquid where the same substance frozen solid would block it?*

### CR20a (`solid_vs_liquid_passage` | `steel_marble_bowl` | `state_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** A bowl holds water frozen solid. Maya gently places a steel marble on the surface.
- **C2:** A bowl holds cold liquid water. Maya gently places a steel marble on the surface.
- **T1:** The marble stays on the surface.
- **T2:** The marble sinks to the bottom.
- **Notes:** 15w / 15w. 6w / 6w. Both bowls contain water. The steel marble sinks in liquid water.

### CR20b (`solid_vs_liquid_passage` | `spoon_juice` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `tier=simple_baseline`)
- **C1:** A cup of juice is liquid or frozen solid. A spoon slides easily below the surface.
- **C2:** A cup of juice is liquid or frozen solid. A spoon stops against the hard surface.
- **T1:** The juice is liquid.
- **T2:** The juice is frozen solid.
- **Notes:** 16w / 16w. 4w / 5w. Only the two stated conditions are possible.

### CR20c (`solid_vs_liquid_passage` | `coins_trays` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Leo drops a coin into each tray. The red tray holds solid ice and the blue holds liquid water.
- **C2:** Leo drops a coin into each tray. The blue tray holds solid ice and the red holds liquid water.
- **T1:** The coin in the blue tray sinks.
- **T2:** The coin in the red tray sinks.
- **Notes:** 19w / 19w. 7w / 7w. Each metal coin lands on the material in its own tray.

### CR20d (`solid_vs_liquid_passage` | `steel_marble_bowl` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR20a`)
- **C1:** A bowl holds water frozen solid. Maya gently places a steel marble on the surface.
- **C2:** A bowl holds cold liquid water. Maya gently places a steel marble on the surface.
- **T1:** The marble rests on top.
- **T2:** The marble rests at the bottom.
- **Notes:** 15w / 15w. 5w / 6w. Describe the final location.

### CR20e (`solid_vs_liquid_passage` | `coins_trays` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR20c`)
- **C1:** Leo drops a coin into each tray. The red tray holds solid ice and the blue holds liquid water.
- **C2:** Leo drops a coin into each tray. The blue tray holds solid ice and the red holds liquid water.
- **T1:** The coin in the red tray stays on top.
- **T2:** The coin in the blue tray stays on top.
- **Notes:** 19w / 19w. 9w / 9w. Ask which coin stays on top.

### CR20f (`solid_vs_liquid_passage` | `steel_marble_bowl` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=CR20a`)
- **C1:** A bowl holds water frozen solid. A steel marble is gently placed on the surface by Maya.
- **C2:** A bowl holds cold liquid water. A steel marble is gently placed on the surface by Maya.
- **T1:** The marble stays on the surface.
- **T2:** The marble sinks to the bottom.
- **Notes:** 17w / 17w. 6w / 6w. The placement is in the passive voice.

---

### Sub-scenario 6.3: `solid_vs_gas_passage` (6 pairs: 3 core + 3 ctrl)
*Does the object meet a hard stop or move through the air? Mist and fog are everyday examples of tiny droplets suspended in air.*

### CR21a (`solid_vs_gas_passage` | `hand_air_panel` | `material_swap__concept_swap` | `forward` | `tier=lexical_baseline`)
- **C1:** Eli moves his hand straight toward a stream of warm air.
- **C2:** Eli moves his hand straight toward a fixed wooden panel.
- **T1:** His hand moves right through.
- **T2:** His hand meets a hard stop.
- **Notes:** 11w / 10w. 5w / 6w. Moving air can be felt without acting like a rigid panel.

### CR21b (`solid_vs_gas_passage` | `falling_acorn` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** An acorn falls straight toward a thick wooden roof.
- **C2:** An acorn falls straight toward a layer of mist.
- **T1:** The acorn hits a solid surface.
- **T2:** The acorn falls right through.
- **Notes:** 9w / 9w. 6w / 5w. The question concerns the first thing the acorn encounters.

### CR21c (`solid_vs_gas_passage` | `pucks_air_jets` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Two pucks glide forward. The green puck faces a wooden wall and the yellow puck a gentle breeze.
- **C2:** Two pucks glide forward. The yellow puck faces a wooden wall and the green puck a gentle breeze.
- **T1:** The green puck is blocked.
- **T2:** The yellow puck is blocked.
- **Notes:** 18w / 18w. 5w / 5w. Compare a rigid obstacle with a weak current of air.

### CR21d (`solid_vs_gas_passage` | `hand_air_panel` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR21a`)
- **C1:** Eli moves his hand straight toward a stream of warm air.
- **C2:** Eli moves his hand straight toward a fixed wooden panel.
- **T1:** His hand does not hit a barrier.
- **T2:** His hand does not go through.
- **Notes:** 11w / 10w. 7w / 6w. Negate the opposite outcome.

### CR21e (`solid_vs_gas_passage` | `falling_acorn` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CR21b`)
- **C1:** An acorn fell straight toward a thick wooden roof.
- **C2:** An acorn fell straight toward a layer of mist.
- **T1:** The acorn hit a solid surface.
- **T2:** The acorn fell right through.
- **Notes:** 9w / 9w. 6w / 5w. Use past tense throughout.

### CR21f (`solid_vs_gas_passage` | `pucks_air_jets` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=CR21c`)
- **C1:** Two pucks glide forward. The green puck faces a wooden wall and the yellow puck a gentle breeze.
- **C2:** Two pucks glide forward. The yellow puck faces a wooden wall and the green puck a gentle breeze.
- **T1:** The yellow puck glides through.
- **T2:** The green puck glides through.
- **Notes:** 18w / 18w. 5w / 5w. Ask which puck continues past the obstacle.

---

### Sub-scenario 6.4: `yielding_vs_rigid_barriers` (6 pairs: 3 core + 3 ctrl)
*Can the barrier move aside? A hand can part hanging strips or swing a flap open while the material itself stays intact.*

### CR22a (`yielding_vs_rigid_barriers` | `wooden_beads_panel` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Hanging strands of wooden beads cover a doorway. Ana pushes forward with both hands.
- **C2:** A fixed wooden panel covers a doorway. Ana pushes forward with both hands.
- **T1:** Her hands reach the other side.
- **T2:** Her hands stay on this side.
- **Notes:** 14w / 13w. 6w / 6w. The wood is solid in both scenes. Individual strands can swing aside.

### CR22b (`yielding_vs_rigid_barriers` | `pet_flap` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A cat nudges a locked pet flap with its nose.
- **C2:** A cat nudges a freely swinging pet flap with its nose.
- **T1:** The flap stays in place.
- **T2:** The flap swings out of the way.
- **Notes:** 10w / 11w. 5w / 7w. The same solid flap can block the cat or swing aside.

### CR22c (`yielding_vs_rigid_barriers` | `ribbons_and_board` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Maya pushes against hanging ribbons while Ben pushes against a fixed board.
- **C2:** Ben pushes against hanging ribbons while Maya pushes against a fixed board.
- **T1:** Maya can push through.
- **T2:** Ben can push through.
- **Notes:** 12w / 12w. 4w / 4w. The ribbons can part under a push.

### CR22d (`yielding_vs_rigid_barriers` | `wooden_beads_panel` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=CR22a`)
- **C1:** Hanging strands of wooden beads cover a doorway. Ana pushes forward with both hands.
- **C2:** A fixed wooden panel covers a doorway. Ana pushes forward with both hands.
- **T1:** Nothing stops her hands from reaching the other side.
- **T2:** Her hands cannot reach the other side.
- **Notes:** 14w / 13w. 9w / 7w. Negate the opposite location.

### CR22e (`yielding_vs_rigid_barriers` | `pet_flap` | `state_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=CR22b`)
- **C1:** A cat pushes a latched pet flap with its nose.
- **C2:** A cat pushes a freely swinging pet flap with its nose.
- **T1:** The flap stays in place.
- **T2:** The flap swings out of the way.
- **Notes:** 10w / 11w. 5w / 7w. Keep the same flap conditions.

### CR22f (`yielding_vs_rigid_barriers` | `ribbons_and_board` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR22c`)
- **C1:** Ben pushes against a fixed board while Maya pushes against hanging ribbons.
- **C2:** Maya pushes against a fixed board while Ben pushes against hanging ribbons.
- **T1:** Maya can push through.
- **T2:** Ben can push through.
- **Notes:** 12w / 12w. 4w / 4w. The person facing the board comes first.

---

### Sub-scenario 6.5: `visibility_vs_solidity` (14 pairs: 7 core + 7 ctrl)
*Can you reach something you can see? Can you reach something hidden from view? The same scene can give different answers for sight and touch. Does walking through a shadow mean bumping into whoever casts it?*

### CR23a (`visibility_vs_solidity` | `balls_lanes_visibility` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=aligned` | `matched=CR23b` | `grid=CR23` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two balls roll downhill. The red ball faces clear air and the blue ball faces opaque glass.
- **C2:** Two balls roll downhill. The blue ball faces clear air and the red ball faces opaque glass.
- **T1:** The red ball passes through.
- **T2:** The blue ball passes through.
- **Notes:** 17w / 17w. 5w / 5w. The see-through path is open.

### CR23b (`visibility_vs_solidity` | `balls_lanes_visibility` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `matched=CR23a` | `grid=CR23` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two balls roll downhill. The red ball faces dense fog and the blue ball faces clear glass.
- **C2:** Two balls roll downhill. The blue ball faces dense fog and the red ball faces clear glass.
- **T1:** The red ball passes through.
- **T2:** The blue ball passes through.
- **Notes:** 17w / 17w. 5w / 5w. The see-through path is blocked. The ball can travel through fog.

### CR23c (`visibility_vs_solidity` | `toy_glass_mist` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** Maya reaches straight toward a nearby toy behind a fixed pane of clear glass.
- **C2:** Maya reaches straight toward a nearby toy behind a thick cloud of mist.
- **T1:** Her hand is blocked.
- **T2:** Her hand passes through.
- **Notes:** 14w / 13w. 4w / 4w. The glass lets light through but stops a hand. The mist can obscure the toy without stopping her hand.

### CR23d (`visibility_vs_solidity` | `window_sight_touch` | `action_swap__concept_swap` | `forward` | `tier=simple_baseline`)
- **C1:** A clear glass pane separates Nora from a toy. She tries to see the toy through the pane.
- **C2:** A clear glass pane separates Nora from a toy. She tries to touch the toy through the pane.
- **T1:** She can do it.
- **T2:** She cannot do it.
- **Notes:** 18w / 18w. 4w / 4w. Only the action changes. The glass stays clear and intact.

### CR23e (`visibility_vs_solidity` | `balls_lanes_visibility` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=CR23a,CR23f` | `grid=CR23` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two balls roll downhill. The blue ball faces opaque glass and the red ball faces clear air.
- **C2:** Two balls roll downhill. The red ball faces opaque glass and the blue ball faces clear air.
- **T1:** The red ball passes through.
- **T2:** The blue ball passes through.
- **Notes:** 17w / 17w. 5w / 5w. Name the ball facing the glass first.

### CR23f (`visibility_vs_solidity` | `balls_lanes_visibility` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=CR23b,CR23e` | `grid=CR23` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two balls roll downhill. The blue ball faces clear glass and the red ball faces dense fog.
- **C2:** Two balls roll downhill. The red ball faces clear glass and the blue ball faces dense fog.
- **T1:** The red ball passes through.
- **T2:** The blue ball passes through.
- **Notes:** 17w / 17w. 5w / 5w. Name the ball facing the glass first.

### CR23g (`visibility_vs_solidity` | `toy_glass_mist` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=CR23c`)
- **C1:** Maya reaches straight toward a nearby toy behind a fixed pane of clear glass.
- **C2:** Maya reaches straight toward a nearby toy behind a thick cloud of mist.
- **T1:** Her hand stays on the near side.
- **T2:** Her hand reaches the far side.
- **Notes:** 14w / 13w. 7w / 6w. Use the location of the hand.

### CR23h (`visibility_vs_solidity` | `window_sight_touch` | `action_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=CR23d`)
- **C1:** A clear glass pane separated Nora from a toy. She tried to see the toy through the pane.
- **C2:** A clear glass pane separated Nora from a toy. She tried to touch the toy through the pane.
- **T1:** She could do it.
- **T2:** She could not do it.
- **Notes:** 18w / 18w. 4w / 5w. Keep the glass and change both sentences to past tense.

### CR23i (`visibility_vs_solidity` | `walker_shadow_path` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Maya keeps walking straight. A man stands still directly ahead. His shadow falls to her left.
- **C2:** Maya keeps walking straight. A man stands still to her left. His shadow falls directly ahead.
- **T1:** She bumps into the man.
- **T2:** She passes the man without touching him.
- **Notes:** 16w / 16w. 5w / 7w. Only the man can block Maya. Both contexts mention the shadow.

### CR23j (`visibility_vs_solidity` | `walker_shadow_path` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Maya keeps walking straight. A dog sits still directly ahead. Its shadow falls to her left.
- **C2:** Maya keeps walking straight. A dog sits still to her left. Its shadow falls directly ahead.
- **T1:** She bumps into the dog.
- **T2:** She passes the dog without touching it.
- **Notes:** 16w / 16w. 5w / 7w. Only the dog can block Maya. Both contexts mention the shadow.

### CR23k (`visibility_vs_solidity` | `walker_shadow_path` | `role_swap__variable_swap` | `forward` | `tier=binding_control`)
- **C1:** Maya keeps walking straight. A box sits directly ahead. Its shadow falls to her left.
- **C2:** Maya keeps walking straight. A box sits to her left. Its shadow falls directly ahead.
- **T1:** She bumps into the box.
- **T2:** She passes the box without touching it.
- **Notes:** 15w / 15w. 5w / 7w. Only the box can block Maya. Both contexts mention the shadow.

### CR23l (`visibility_vs_solidity` | `walker_shadow_path` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR23i`)
- **C1:** Maya keeps walking straight. A man’s shadow falls to her left. The man stands still directly ahead.
- **C2:** Maya keeps walking straight. A man’s shadow falls directly ahead. The man stands still to her left.
- **T1:** She bumps into the man.
- **T2:** She passes the man without touching him.
- **Notes:** 17w / 17w. 5w / 7w. Describe the shadow before the man and keep the same path.

### CR23m (`visibility_vs_solidity` | `walker_shadow_path` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR23j`)
- **C1:** Maya keeps walking straight. A dog’s shadow falls to her left. The dog sits still directly ahead.
- **C2:** Maya keeps walking straight. A dog’s shadow falls directly ahead. The dog sits still to her left.
- **T1:** She bumps into the dog.
- **T2:** She passes the dog without touching it.
- **Notes:** 17w / 17w. 5w / 7w. Describe the shadow before the dog and keep the same path.

### CR23n (`visibility_vs_solidity` | `walker_shadow_path` | `role_swap__variable_swap` | `forward` | `control=clause_order` | `clause_order=secondary_first` | `matched=CR23k`)
- **C1:** Maya keeps walking straight. A box’s shadow falls to her left. The box sits directly ahead.
- **C2:** Maya keeps walking straight. A box’s shadow falls directly ahead. The box sits to her left.
- **T1:** She bumps into the box.
- **T2:** She passes the box without touching it.
- **Notes:** 16w / 16w. 5w / 7w. Describe the shadow before the box and keep the same path.
