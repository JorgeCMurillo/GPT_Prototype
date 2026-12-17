# Physical Interactions — `collisions_and_reciprocity` (`physical_interactions_v0_3`)

Compiled release `physical_interactions_v0_3` containing **197 pairs** across **1 family**, **6 skills**, **23 sub-scenarios**, and **98 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `collisions_and_reciprocity` | `reciprocal_forces_and_recoil` | 4 | 22 | 37 (22 + 15) | 16.67% |
| `collisions_and_reciprocity` | `collision_momentum_transfer` | 4 | 16 | 28 (16 + 12) | 16.67% |
| `collisions_and_reciprocity` | `mass_asymmetry_in_interactions` | 3 | 15 | 27 (15 + 12) | 16.67% |
| `collisions_and_reciprocity` | `impact_duration_and_cushioning` | 3 | 12 | 24 (12 + 12) | 16.67% |
| `collisions_and_reciprocity` | `collision_and_reciprocity_dissociation` | 4 | 16 | 38 (16 + 22) | 16.67% |
| `collisions_and_reciprocity` | `solidity_and_passage` | 5 | 17 | 43 (20 + 23) | 16.67% |

## Family: `collisions_and_reciprocity` (98 scenes, 197 pairs)

### CR01a (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline`)

**Context1:** Maya sits in a rolling chair facing a railing. She pushes firmly against it.

**Context2:** Maya sits in a rolling chair facing a railing. She pulls firmly on it.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 14w / 14w; 6w / 5w. Single-agent indoor baseline testing push-off vs. pull-in recoil against an anchored fixture.

### CR01b (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_mutual_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Leo and Ana face each other on ice. They hold hands and push.

**Context2:** Leo and Ana face each other on ice. They hold hands and pull.

**Target1:** Both skaters glide apart.

**Target2:** Both skaters glide together.

Review: 13w / 13w; 4w / 4w. Two-body mutual push-off vs. pull-in baseline where both equal-weight skaters are free to move.

### CR01c (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `canoe_dock_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:7/6 | tier=`simple_baseline`)

**Context1:** In a still canoe beside a dock, Nora pushes firmly on the dock.

**Context2:** In a still canoe beside a dock, Nora pulls firmly on the dock.

**Target1:** The canoe drifts away from the dock.

**Target2:** The canoe drifts toward the dock.

Review: 13w / 13w; 7w / 6w. Calm-water boat baseline testing reaction motion of the agent-plus-craft system.

### CR01d (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_railing_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Ben and Eli wear skates by a railing. Ben pushes it while Eli pulls it.

**Context2:** Ben and Eli wear skates by a railing. Eli pushes it while Ben pulls it.

**Target1:** Ben rolls away from the railing.

**Target2:** Eli rolls away from the railing.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap in both contexts and targets.

### CR01e (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `rowboat_oar_paddle` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Sitting in a still rowboat, Maya pushes the water backward with her oars.

**Context2:** Sitting in a still rowboat, Maya pushes the water forward with her oars.

**Target1:** The rowboat moves forward.

**Target2:** The rowboat moves backward.

Review: 13w / 13w; 4w / 4w. Everyday paddling/rowing recoil with opposite context/target direction words.

### CR01f (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `toy_cars_spring_vs_band` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`lexical_baseline`)

**Context1:** A compressed spring sits between two resting toy cars and snaps open.

**Context2:** A stretched rubber band links two resting toy cars and snaps tight.

**Target1:** Both toy cars roll apart.

**Target2:** Both toy cars roll together.

Review: 12w / 12w; 5w / 5w. Non-human mechanical push-off vs. pull-in lexical baseline.

### CR01g (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_railing_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR01d` | parent=`CR01d`)

**Context1:** Ben and Eli wear skates by a railing. While Eli pulls it, Ben pushes it.

**Context2:** Ben and Eli wear skates by a railing. While Ben pulls it, Eli pushes it.

**Target1:** Ben rolls away from the railing.

**Target2:** Eli rolls away from the railing.

Review: 15w / 15w; 6w / 6w. Matched clause-order twin of `CR01d`, preserving exact word bag while fronting the secondary `while`-clause.

### CR01h (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR01a` | parent=`CR01a`)

**Context1:** Maya sits in a rolling chair facing a railing. She shoves hard against it.

**Context2:** Maya sits in a rolling chair facing a railing. She tugs hard on it.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 14w / 14w; 6w / 5w. Matched context-verb synonym twin of `CR01a` (`pushes/pulls firmly` ↔ `shoves/tugs hard`), holding targets fixed.

### CR01i (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_mutual_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR01b` | parent=`CR01b`)

**Context1:** Leo and Ana face each other on ice. They hold hands and push.

**Context2:** Leo and Ana face each other on ice. They hold hands and pull.

**Target1:** Both skaters slide away from each other.

**Target2:** Both skaters slide toward each other.

Review: 13w / 13w; 7w / 6w. Matched target-synonym twin of `CR01b` (`glide apart/together` ↔ `slide away from/toward each other`).

### CR01j (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `skaters_mutual_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR01b` | parent=`CR01b`)

**Context1:** Leo and Ana face each other on ice. They hold hands and push.

**Context2:** Leo and Ana face each other on ice. They hold hands and pull.

**Target1:** The skaters do not glide together.

**Target2:** The skaters do not glide apart.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `CR01b`, holding contexts fixed with zero negation in the contexts.

### CR01k (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/5 | tier=`simple_baseline` | grid=`chair_landmark_by_reference` | row_factor=`railing` | column_factor=`railing` | matched=`CR01a`)

**Context1:** Maya sits still in a rolling chair between a railing and a wall. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a railing and a wall. She pulls on the railing.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 18w / 18w. 6w / 5w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01l (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/6 | control=`reference_object` | grid=`chair_landmark_by_reference` | row_factor=`railing` | column_factor=`wall` | matched=`CR01k` | parent=`CR01k`)

**Context1:** Maya sits still in a rolling chair between a railing and a wall. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a railing and a wall. She pulls on the railing.

**Target1:** Maya rolls toward the wall.

**Target2:** Maya rolls away from the wall.

Review: 18w / 18w. 5w / 6w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01m (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/5 | control=`landmark_order` | grid=`chair_landmark_by_reference` | row_factor=`wall` | column_factor=`railing` | matched=`CR01k` | parent=`CR01k`)

**Context1:** Maya sits still in a rolling chair between a wall and a railing. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a wall and a railing. She pulls on the railing.

**Target1:** Maya rolls away from the railing.

**Target2:** Maya rolls toward the railing.

Review: 18w / 18w. 6w / 5w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR01n (skill=`reciprocal_forces_and_recoil` | sub=`push_off_recoil` | `chair_railing_opposite_wall` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/6 | control=`grid_combination` | grid=`chair_landmark_by_reference` | row_factor=`wall` | column_factor=`wall` | matched=`CR01k` | parent=`CR01k`)

**Context1:** Maya sits still in a rolling chair between a wall and a railing. She pushes against the railing.

**Context2:** Maya sits still in a rolling chair between a wall and a railing. She pulls on the railing.

**Target1:** Maya rolls toward the wall.

**Target2:** Maya rolls away from the wall.

Review: 18w / 18w. 5w / 6w. The fixed railing and wall are on opposite sides. Pushing moves the chair away from the railing and toward the wall.

### CR02a (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `skateboard_ball_throw` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | medium=`solid`)

**Context1:** Sam stands still on a skateboard and throws a heavy ball straight forward.

**Context2:** Sam stands still on a skateboard and throws a heavy ball straight backward.

**Target1:** Sam rolls backward on the skateboard.

**Target2:** Sam rolls forward on the skateboard.

Review: 13w / 13w; 6w / 6w. Solid-ejection baseline with anti-correlated context/target direction words (`forward → backward`).

### CR02b (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `toy_boat_water_jet` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline` | medium=`water`)

**Context1:** A toy boat floats calmly, then shoots a jet of water out its back.

**Context2:** A toy boat floats calmly, then shoots a jet of water out its front.

**Target1:** The boat moves forward.

**Target2:** The boat moves backward.

Review: 14w / 14w; 4w / 4w. Non-human water-jet recoil baseline with unambiguous boat orientation.

### CR02c (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `canoes_pack_throw_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`binding_control` | medium=`solid`)

**Context1:** In separate stationary canoes, Maya throws a pack forward while Leo throws one backward.

**Context2:** In separate stationary canoes, Leo throws a pack forward while Maya throws one backward.

**Target1:** Maya's canoe drifts backward.

**Target2:** Leo's canoe drifts backward.

Review: 14w / 14w; 4w / 4w. Solid-ejection exact word-bag swap in both contexts and targets.

### CR02d (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `garden_hose_kickback` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/11, T:7/7 | tier=`lexical_baseline` | medium=`water`)

**Context1:** Sam holds a garden hose loosely and turns it on full blast.

**Context2:** Sam holds a garden hose loosely and leaves it turned off.

**Target1:** The nozzle kicks back in Sam's hands.

**Target2:** The nozzle stays still in Sam's hands.

Review: 12w / 11w; 7w / 7w. Plain everyday water-ejection lexical baseline checking basic kickback intuition.

### CR02e (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `space_probe_gas_jet` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A small probe floats still in space, then fires a gas jet out its back.

**Context2:** A small probe floats still in space, then fires a gas jet out its front.

**Target1:** The probe moves forward.

**Target2:** The probe moves backward.

Review: 15w / 15w; 4w / 4w. Zero-drag gas-jet propulsion recoil baseline.

### CR02f (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `balloon_toy_car` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | medium=`gas`)

**Context1:** A balloon taped to a toy car blasts air out the back.

**Context2:** A balloon taped to a toy car blasts air out the front.

**Target1:** The toy car rolls forward.

**Target2:** The toy car rolls backward.

Review: 12w / 12w; 5w / 5w. Everyday household air-recoil baseline complementing `CR02e` for exact 2/2/2 solid/water/gas balance.

### CR02g (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `canoes_pack_throw_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | control=`target_polarity` | target_polarity=`converse` | medium=`solid` | matched=`CR02c` | parent=`CR02c`)

**Context1:** In separate stationary canoes, Maya throws a pack forward while Leo throws one backward.

**Context2:** In separate stationary canoes, Leo throws a pack forward while Maya throws one backward.

**Target1:** Leo's canoe drifts forward.

**Target2:** Maya's canoe drifts forward.

Review: 14w / 14w; 4w / 4w. Matched `target_polarity` twin of `CR02c`, querying the forward-drifting canoe on identical contexts.

### CR02h (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `garden_hose_kickback` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/11, T:6/6 | control=`target_form` | target_form=`negated` | medium=`water` | matched=`CR02d` | parent=`CR02d`)

**Context1:** Sam holds a garden hose loosely and turns it on full blast.

**Context2:** Sam holds a garden hose loosely and leaves it turned off.

**Target1:** The nozzle does not stay still.

**Target2:** The nozzle does not kick back.

Review: 12w / 11w; 6w / 6w. Matched negated-target twin of `CR02d`, holding contexts fixed with zero negation in the contexts.

### CR02i (skill=`reciprocal_forces_and_recoil` | sub=`ejection_recoil` | `skateboard_ball_throw` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | medium=`solid` | matched=`CR02a` | parent=`CR02a`)

**Context1:** Sam stands still on a skateboard and hurls a heavy ball straight forward.

**Context2:** Sam stands still on a skateboard and hurls a heavy ball straight backward.

**Target1:** Sam rolls backward on the skateboard.

**Target2:** Sam rolls forward on the skateboard.

Review: 13w / 13w; 6w / 6w. Matched context-verb synonym twin of `CR02a` (`throws` ↔ `hurls`), holding targets fixed.

### CR03a (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `bat_baseball_jolt` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/7 | tier=`lexical_baseline`)

**Context1:** Maya swings a wooden bat and hits a baseball squarely.

**Context2:** Maya swings a wooden bat and misses a baseball completely.

**Target1:** The bat jolts back in Maya's hands.

**Target2:** The bat swings smoothly through the air.

Review: 10w / 10w; 7w / 7w. Plain everyday sports lexical baseline checking basic impact pushback with zero physics jargon.

### CR03b (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `stuck_door_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:8/8 | tier=`simple_baseline`)

**Context1:** Eli pushes a heavy stuck door forward with both hands.

**Context2:** Eli pulls a heavy stuck door backward with both hands.

**Target1:** Eli's hands feel backward resistance from the door.

**Target2:** Eli's hands feel forward resistance from the door.

Review: 10w / 10w; 8w / 8w. Natural everyday `resistance` wording for opposite reaction direction on a planted actor.

### CR03c (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `tugboat_barge_reaction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:9/9 | tier=`simple_baseline`)

**Context1:** A tugboat pushes a floating barge forward across a calm harbor.

**Context2:** A tugboat pushes a floating barge backward across a calm harbor.

**Target1:** The barge exerts a backward force on the tugboat.

**Target2:** The barge exerts a forward force on the tugboat.

Review: 11w / 11w; 9w / 9w. The targets describe the force exerted by the barge on the tugboat.

### CR03d (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `carts_reaction_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:8/8 | tier=`binding_control`)

**Context1:** Nora pushes the red cart forward, then pulls the blue cart backward.

**Context2:** Nora pushes the blue cart forward, then pulls the red cart backward.

**Target1:** Nora feels backward resistance from the red cart.

**Target2:** Nora feels backward resistance from the blue cart.

Review: 12w / 12w; 8w / 8w. Exact word-bag swap where both carts resist in opposite directions.

### CR03e (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `tugboat_barge_reaction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:9/9 | control=`context_voice` | context_voice=`passive` | matched=`CR03c` | parent=`CR03c`)

**Context1:** A floating barge is pushed forward across a calm harbor by a tugboat.

**Context2:** A floating barge is pushed backward across a calm harbor by a tugboat.

**Target1:** The barge exerts a backward force on the tugboat.

**Target2:** The barge exerts a forward force on the tugboat.

Review: 13w / 13w; 9w / 9w. Matched passive-voice twin of `CR03c`, holding targets fixed.

### CR03f (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `stuck_door_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR03b` | parent=`CR03b`)

**Context1:** Eli pushes a heavy stuck door forward with both hands.

**Context2:** Eli pulls a heavy stuck door backward with both hands.

**Target1:** The door exerts a backward force on Eli's hands.

**Target2:** The door exerts a forward force on Eli's hands.

Review: 10w / 10w; 9w / 9w. Matched target-synonym twin of `CR03b`, pairing everyday `resistance` phrasing with explicit Newton's 3rd law phrasing.

### CR03g (skill=`reciprocal_forces_and_recoil` | sub=`reaction_force_direction` | `carts_reaction_role_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:8/8 | control=`target_polarity` | target_polarity=`converse` | matched=`CR03d` | parent=`CR03d`)

**Context1:** Nora pushes the red cart forward, then pulls the blue cart backward.

**Context2:** Nora pushes the blue cart forward, then pulls the red cart backward.

**Target1:** Nora feels forward resistance from the blue cart.

**Target2:** Nora feels forward resistance from the red cart.

Review: 12w / 12w; 8w / 8w. Matched `target_polarity` twin of `CR03d`, querying the pulled cart's forward resistance on identical contexts.

### CR04a (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `chair_recoil_reverse` | design=`outcome_swap__action_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`simple_baseline`)

**Context1:** Maya sits in a rolling chair facing a railing. She grips it and rolls backward.

**Context2:** Maya sits in a rolling chair facing a railing. She grips it and rolls forward.

**Target1:** Maya pushes against the railing.

**Target2:** Maya pulls on the railing.

Review: 15w / 15w; 5w / 5w. Single-agent reverse diagnostic with zero `push`/`pull` words in the context.

### CR04b (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `canoe_throw_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | medium=`solid`)

**Context1:** In a still canoe, Leo tosses a heavy bag and drifts backward.

**Context2:** In a still canoe, Leo tosses a heavy bag and drifts forward.

**Target1:** Leo tosses the bag forward.

**Target2:** Leo tosses the bag backward.

Review: 12w / 12w; 5w / 5w. Reverse ejection-recoil baseline with opposite context/target direction words.

### CR04c (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `skateboards_throw_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`binding_control` | medium=`solid`)

**Context1:** On stationary skateboards, Sam and Eva toss heavy balls; Sam rolls backward while Eva rolls forward.

**Context2:** On stationary skateboards, Sam and Eva toss heavy balls; Eva rolls backward while Sam rolls forward.

**Target1:** Sam tosses the ball forward.

**Target2:** Eva tosses the ball forward.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap reverse diagnostic for opposite-direction ejection recoil.

### CR04d (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `toy_boat_jet_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline` | medium=`water`)

**Context1:** A toy jet boat floats calmly, then suddenly shoots forward across the pond.

**Context2:** A toy jet boat floats calmly, then suddenly shoots backward across the pond.

**Target1:** Water blasts out the boat's back.

**Target2:** Water blasts out the boat's front.

Review: 13w / 13w; 6w / 6w. Non-human reverse diagnostic inferring ejection direction from craft motion.

### CR04e (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `skaters_mutual_reverse` | design=`outcome_swap__action_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline`)

**Context1:** Eli and Ana face each other on ice. They hold hands, then glide apart.

**Context2:** Eli and Ana face each other on ice. They hold hands, then glide together.

**Target1:** They push against each other.

**Target2:** They pull on each other.

Review: 14w / 14w; 5w / 5w. Two-body mutual push-off reverse diagnostic with zero `push`/`pull` words in the context.

### CR04f (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `canoe_throw_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:5/5 | control=`tense` | tense=`past` | medium=`solid` | matched=`CR04b` | parent=`CR04b`)

**Context1:** In a still canoe, Leo tossed a heavy bag and drifted backward.

**Context2:** In a still canoe, Leo tossed a heavy bag and drifted forward.

**Target1:** Leo tossed the bag forward.

**Target2:** Leo tossed the bag backward.

Review: 12w / 12w; 5w / 5w. Matched past-tense twin of `CR04b`.

### CR04g (skill=`reciprocal_forces_and_recoil` | sub=`reverse_recoil_inference` | `skateboards_throw_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | medium=`solid` | matched=`CR04c` | parent=`CR04c`)

**Context1:** On stationary skateboards, Sam and Eva toss heavy balls; while Eva rolls forward, Sam rolls backward.

**Context2:** On stationary skateboards, Sam and Eva toss heavy balls; while Sam rolls forward, Eva rolls backward.

**Target1:** Sam tosses the ball forward.

**Target2:** Eva tosses the ball forward.

Review: 16w / 16w; 5w / 5w. Matched clause-order twin of `CR04c`, preserving exact word bag while fronting the secondary `while`-clause on a reverse diagnostic.

### CR05a (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pool_ball_hit_vs_miss` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:6/6 | tier=`lexical_baseline`)

**Context1:** A moving white pool ball strikes a resting red pool ball squarely.

**Context2:** A moving white pool ball rolls right past a resting red pool ball.

**Target1:** The red pool ball starts rolling.

**Target2:** The red pool ball stays still.

Review: 12w / 13w; 6w / 6w. Plain everyday lexical baseline checking basic contact-to-motion transfer.

### CR05b (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `bumper_cars_back_vs_front` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline`)

**Context1:** A parked bumper car sits still when another bumper car hits its back.

**Context2:** A parked bumper car sits still when another bumper car hits its front.

**Target1:** The parked bumper car jolts forward.

**Target2:** The parked bumper car jolts backward.

Review: 13w / 13w; 6w / 6w. Target-first collision direction transfer with anti-correlated words (`hits back → jolts forward`).

### CR05c (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `marble_striker_slowdown` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/6 | tier=`simple_baseline`)

**Context1:** A rolling marble speeds down a smooth lane and hits a resting marble.

**Context2:** A rolling marble speeds down a smooth lane and misses a resting marble.

**Target1:** The rolling marble slows down right away.

**Target2:** The rolling marble keeps rolling steadily.

Review: 13w / 13w; 7w / 6w. Queries the striker's momentum loss rather than the target's gain; strictly entailed for any elasticity.

### CR05d (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pucks_hit_miss_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`binding_control`)

**Context1:** Two pucks rest. A sliding puck hits the red puck and misses the blue.

**Context2:** Two pucks rest. A sliding puck hits the blue puck and misses the red.

**Target1:** The red puck starts sliding.

**Target2:** The blue puck starts sliding.

Review: 14w / 14w; 5w / 5w. Concise exact word-bag swap in both contexts and targets.

### CR05e (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pucks_hit_miss_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`CR05d` | parent=`CR05d`)

**Context1:** Two pucks rest. A sliding puck hits the red puck and misses the blue.

**Context2:** Two pucks rest. A sliding puck hits the blue puck and misses the red.

**Target1:** The blue puck stays still.

**Target2:** The red puck stays still.

Review: 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `CR05d`, querying the untouched puck on identical contexts.

### CR05f (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `marble_striker_slowdown` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR05c` | parent=`CR05c`)

**Context1:** A rolling marble speeds down a smooth lane and hits a resting marble.

**Context2:** A rolling marble speeds down a smooth lane and misses a resting marble.

**Target1:** The rolling marble loses speed immediately.

**Target2:** The rolling marble maintains steady speed.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `CR05c` (`slows down right away`/`keeps rolling steadily` ↔ `loses speed immediately`/`maintains steady speed`).

### CR05g (skill=`collision_momentum_transfer` | sub=`impact_motion_transfer` | `pool_ball_hit_vs_miss` | design=`presence_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:8/8 | control=`target_form` | target_form=`negated` | matched=`CR05a` | parent=`CR05a`)

**Context1:** A moving white pool ball strikes a resting red pool ball squarely.

**Context2:** A moving white pool ball rolls right past a resting red pool ball.

**Target1:** The red pool ball does not stay still.

**Target2:** The red pool ball does not start rolling.

Review: 12w / 13w; 8w / 8w. Matched negated-target twin of `CR05a`, holding contexts fixed with zero negation in the contexts.

### CR06a (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marble_fast_vs_slow_hit` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`lexical_baseline`)

**Context1:** A fast rolling marble strikes a resting marble squarely on a smooth floor.

**Context2:** A slow rolling marble strikes a resting marble squarely on a smooth floor.

**Target1:** The resting marble shoots away fast.

**Target2:** The resting marble rolls away slowly.

Review: 13w / 13w; 6w / 6w. Plain everyday lexical baseline checking basic speed-transfer association (`fast → fast`, `slow → slowly`).

### CR06b (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `croquet_speed_vs_creep` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/5 | tier=`simple_baseline`)

**Context1:** A croquet ball speeds across the grass and hits a resting ball squarely.

**Context2:** A croquet ball creeps across the grass and hits a resting ball squarely.

**Target1:** The resting ball rolls far away.

**Target2:** The resting ball barely moves.

Review: 13w / 13w; 6w / 5w. Everyday sports baseline with zero shared `fast`/`slow` words between context and target.

### CR06c (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marbles_speed_transfer_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`binding_control`)

**Context1:** Matching blocks rest. A fast marble hits the red block squarely; a slow matching marble hits the blue squarely.

**Context2:** Matching blocks rest. A fast marble hits the blue block squarely; a slow matching marble hits the red squarely.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap with equal striker mass explicit (`matching`).

### CR06d (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `pool_speed_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:6/6 | tier=`simple_baseline`)

**Context1:** A white pool ball hits a resting red ball squarely, sending it far away.

**Context2:** A white pool ball hits a resting red ball squarely, barely budging it.

**Target1:** The white ball was moving fast.

**Target2:** The white ball was moving slowly.

Review: 14w / 13w; 6w / 6w. Reverse diagnostic with zero `fast`/`slowly` words in the context.

### CR06e (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marbles_speed_transfer_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR06c` | parent=`CR06c`)

**Context1:** Matching blocks rest. A slow matching marble hits the blue block squarely; a fast marble hits the red squarely.

**Context2:** Matching blocks rest. A slow matching marble hits the red block squarely; a fast marble hits the blue squarely.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 19w / 19w; 6w / 6w. Matched clause-order twin of `CR06c`, preserving exact word bag while reversing semicolon clauses.

### CR06f (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `marble_fast_vs_slow_hit` | design=`antonym__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`context_voice` | context_voice=`passive` | matched=`CR06a` | parent=`CR06a`)

**Context1:** A resting marble is struck squarely by a fast rolling marble on a smooth floor.

**Context2:** A resting marble is struck squarely by a slow rolling marble on a smooth floor.

**Target1:** The resting marble shoots away fast.

**Target2:** The resting marble rolls away slowly.

Review: 15w / 15w; 6w / 6w. Matched passive-voice twin of `CR06a`, putting the struck marble first while holding targets fixed.

### CR06g (skill=`collision_momentum_transfer` | sub=`incoming_speed_transfer` | `croquet_speed_vs_creep` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR06b` | parent=`CR06b`)

**Context1:** A croquet ball races across the grass and hits a resting ball squarely.

**Context2:** A croquet ball crawls across the grass and hits a resting ball squarely.

**Target1:** The resting ball rolls far away.

**Target2:** The resting ball barely moves.

Review: 13w / 13w; 6w / 5w. Matched context-verb synonym twin of `CR06b` (`speeds/creeps` ↔ `races/crawls`), holding targets fixed.

### CR07a (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `clay_balls_equal_vs_faster` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`lexical_baseline`)

**Context1:** Matching clay balls roll head-on at equal speeds and stick together.

**Context2:** Matching clay balls roll head-on, one much faster, and stick together.

**Target1:** The stuck balls come to a stop.

**Target2:** The stuck balls keep rolling together.

Review: 11w / 11w; 7w / 6w. Plain baseline contrasting balanced cancellation (`equal speeds → stop`) vs. unbalanced momentum (`one much faster → keep rolling`).

### CR07b (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `train_cars_head_on_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:8/8 | tier=`binding_control`)

**Context1:** Matching train cars roll head-on and latch. Before impact, the red moves fast, the blue slowly.

**Context2:** Matching train cars roll head-on and latch. Before impact, the blue moves fast, the red slowly.

**Target1:** The latched cars roll the red car's way.

**Target2:** The latched cars roll the blue car's way.

Review: 16w / 16w; 8w / 8w. Exact word-bag swap testing which colliding car's direction dominates after coupling.

### CR07c (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `skaters_head_on_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:8/8 | tier=`simple_baseline`)

**Context1:** Two equal-weight skaters glide head-on, grab each other, and stop immediately.

**Context2:** Two equal-weight skaters glide head-on, grab each other, and keep sliding.

**Target1:** Both skaters were gliding at the same speed.

**Target2:** One skater was gliding faster than the other.

Review: 11w / 11w; 8w / 8w. Reverse diagnostic inferring equal vs. unequal incoming speeds from stopping vs. continued sliding.

### CR07d (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `skaters_head_on_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:6/6 | tier=`binding_control`)

**Context1:** Equal-weight skaters Eli and Maya glide head-on and hug, pushing Maya backward as Eli moves forward.

**Context2:** Equal-weight skaters Eli and Maya glide head-on and hug, pushing Eli backward as Maya moves forward.

**Target1:** Eli was gliding faster than Maya.

**Target2:** Maya was gliding faster than Eli.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`Eli` ×2, `Maya` ×2 in both contexts) for reverse head-on momentum inference.

### CR07e (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `train_cars_head_on_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:8/8 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR07b` | parent=`CR07b`)

**Context1:** Matching train cars collide head-on and lock. Before impact, the red moves fast, the blue slowly.

**Context2:** Matching train cars collide head-on and lock. Before impact, the blue moves fast, the red slowly.

**Target1:** The latched cars roll the red car's way.

**Target2:** The latched cars roll the blue car's way.

Review: 16w / 16w; 8w / 8w. Matched context-verb synonym twin of `CR07b` (`roll ... and latch` ↔ `collide ... and lock`), holding targets fixed.

### CR07f (skill=`collision_momentum_transfer` | sub=`head_on_momentum_outcome` | `clay_balls_equal_vs_faster` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_form` | target_form=`negated` | matched=`CR07a` | parent=`CR07a`)

**Context1:** Matching clay balls roll head-on at equal speeds and stick together.

**Context2:** Matching clay balls roll head-on, one much faster, and stick together.

**Target1:** The stuck balls do not keep moving.

**Target2:** The stuck balls do not stop moving.

Review: 11w / 11w; 7w / 7w. Matched negated-target twin of `CR07a`, holding contexts fixed with zero negation in the contexts.

### CR08a (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `rubber_vs_clay_wall` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/11, T:5/6 | tier=`lexical_baseline`)

**Context1:** Sam throws a bouncy rubber ball at a brick wall.

**Context2:** Sam throws a lump of wet clay at a brick wall.

**Target1:** It bounces back toward Sam.

**Target2:** It sticks flat to the wall.

Review: 10w / 11w; 5w / 6w. Plain everyday lexical baseline checking basic bounce vs. stick material associations.

### CR08b (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `basketball_vs_beanbag_floor` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | tier=`simple_baseline`)

**Context1:** Maya drops a pumped-up basketball onto a gym floor.

**Context2:** Maya drops a cloth beanbag onto a gym floor.

**Target1:** It springs back into the air.

**Target2:** It stays flat on the floor.

Review: 9w / 9w; 6w / 6w. Short sports/playground baseline with zero `bouncy`/`sticky` cue words.

### CR08c (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `train_cars_spring_vs_velcro` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/7 | tier=`simple_baseline`)

**Context1:** A rolling toy car with a spring bumper hits a matching resting car.

**Context2:** A rolling toy car with a Velcro bumper hits a matching resting car.

**Target1:** The two cars separate after impact.

**Target2:** The two cars stick and roll together.

Review: 13w / 13w; 6w / 7w. Two-body elastic vs. inelastic coupling baseline.

### CR08d (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `balls_wall_rebound_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`binding_control`)

**Context1:** Nora throws a red rubber ball and blue clay ball at a wall.

**Context2:** Nora throws a blue rubber ball and red clay ball at a wall.

**Target1:** The red ball bounces back.

**Target2:** The blue ball bounces back.

Review: 13w / 13w; 5w / 5w. Exact word-bag swap with zero `bouncy`/`sticky` wording.

### CR08e (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `basketball_vs_beanbag_floor` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | control=`tense` | tense=`past` | matched=`CR08b` | parent=`CR08b`)

**Context1:** Maya dropped a pumped-up basketball onto a gym floor.

**Context2:** Maya dropped a cloth beanbag onto a gym floor.

**Target1:** It sprang back into the air.

**Target2:** It stayed flat on the floor.

Review: 9w / 9w; 6w / 6w. Matched past-tense twin of `CR08b` (`drops`/`springs`/`stays` ↔ `dropped`/`sprang`/`stayed`).

### CR08f (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `rubber_vs_clay_wall` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/11, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR08a` | parent=`CR08a`)

**Context1:** Sam throws a bouncy rubber ball at a brick wall.

**Context2:** Sam throws a lump of wet clay at a brick wall.

**Target1:** It rebounds toward Sam.

**Target2:** It flattens against the wall.

Review: 10w / 11w; 4w / 5w. Matched target-synonym twin of `CR08a` (`bounces back`/`sticks flat` ↔ `rebounds`/`flattens against`).

### CR08g (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `balls_wall_rebound_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | matched=`CR08d` | parent=`CR08d`)

**Context1:** Nora throws a blue clay ball and red rubber ball at a wall.

**Context2:** Nora throws a red clay ball and blue rubber ball at a wall.

**Target1:** The red ball bounces back.

**Target2:** The blue ball bounces back.

Review: 13w / 13w; 5w / 5w. Strict mention-order twin of `CR08d` preserving every word while naming the clay ball first.

### CR08h (skill=`collision_momentum_transfer` | sub=`rebound_vs_sticking` | `balls_wall_rebound_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`CR08d` | parent=`CR08d`)

**Context1:** Nora throws a red rubber ball and blue clay ball at a wall.

**Context2:** Nora throws a blue rubber ball and red clay ball at a wall.

**Target1:** The blue ball sticks to the wall.

**Target2:** The red ball sticks to the wall.

Review: 13w / 13w; 7w / 7w. Matched `target_polarity` twin of `CR08d`, querying the sticking ball on identical contexts.

### CR09a (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skateboard_bag_throw` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/5 | tier=`simple_baseline`)

**Context1:** Sam stands on a skateboard and tosses a sand-filled bag forward at medium speed.

**Context2:** Sam stands on a skateboard and tosses an empty bag forward at medium speed.

**Target1:** Sam rolls backward noticeably.

**Target2:** Sam barely moves at all.

Review: 14w / 14w; 4w / 5w. Fill-state baseline contrasting recoil from throwing a sand-filled vs. empty bag of identical outer shape at matching speed.

### CR09b (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `spring_carts_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | tier=`binding_control`)

**Context1:** A compressed spring snaps open between a light red cart and heavy blue cart.

**Context2:** A compressed spring snaps open between a light blue cart and heavy red cart.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 14w / 14w; 6w / 6w. Non-human exact word-bag swap isolating unequal recoil under equal mutual spring force.

### CR09c (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `boats_cord_pull_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | tier=`binding_control`)

**Context1:** Matching boats start at rest. A stretched cord pulls an empty red boat and loaded blue boat together.

**Context2:** Matching boats start at rest. A stretched cord pulls an empty blue boat and loaded red boat together.

**Target1:** The red boat initially drifts faster.

**Target2:** The blue boat initially drifts faster.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap testing mutual pull-in mass asymmetry using `empty` vs. `loaded`.

### CR09d (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skaters_equal_vs_unequal_recoil` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/13, T:8/9 | tier=`simple_baseline`)

**Context1:** Starting from rest on ice, two skaters of equal weight push off each other.

**Context2:** Starting from rest on ice, two skaters push off, one weighing much more.

**Target1:** Both skaters glide back at the same speed.

**Target2:** One skater glides back much faster than the other.

Review: 14w / 13w; 8w / 9w. Contrasts symmetric vs. asymmetric push-off recoil using `weighing much more` with standalone-valid targets.

### CR09e (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `spring_carts_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | matched=`CR09b` | parent=`CR09b`)

**Context1:** A compressed spring snaps open between a heavy blue cart and light red cart.

**Context2:** A compressed spring snaps open between a heavy red cart and light blue cart.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 14w / 14w; 6w / 6w. Strict mention-order twin of `CR09b` preserving every word while naming the heavy cart first.

### CR09f (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `spring_carts_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR09b` | parent=`CR09b`)

**Context1:** A compressed spring snaps open between a lightweight red cart and hefty blue cart.

**Context2:** A compressed spring snaps open between a lightweight blue cart and hefty red cart.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 14w / 14w; 6w / 6w. Matched weight-synonym twin of `CR09b` (`light`/`heavy` ↔ `lightweight`/`hefty`), holding targets fixed.

### CR09g (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skateboard_bag_throw` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:4/5 | control=`tense` | tense=`past` | matched=`CR09a` | parent=`CR09a`)

**Context1:** Sam stood on a skateboard and tossed a sand-filled bag forward at medium speed.

**Context2:** Sam stood on a skateboard and tossed an empty bag forward at medium speed.

**Target1:** Sam rolled backward noticeably.

**Target2:** Sam barely moved at all.

Review: 14w / 14w; 4w / 5w. Matched past-tense twin of `CR09a`.

### CR09h (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `boats_cord_pull_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`CR09c` | parent=`CR09c`)

**Context1:** Matching boats start at rest. A stretched cord pulls an empty red boat and loaded blue boat together.

**Context2:** Matching boats start at rest. A stretched cord pulls an empty blue boat and loaded red boat together.

**Target1:** The blue boat initially drifts more slowly.

**Target2:** The red boat initially drifts more slowly.

Review: 18w / 18w; 7w / 7w. Matched `target_polarity` twin of `CR09c`, querying the slower-drifting loaded boat on identical contexts.

### CR09i (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skaters_equal_push_weight_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:4/4 | tier=`binding_control`)

**Context1:** Leo and Nora stand still on ice skates. Leo weighs more than Nora. They push equally hard against each other.

**Context2:** Leo and Nora stand still on ice skates. Nora weighs more than Leo. They push equally hard against each other.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 20w / 20w. 4w / 4w. Both skaters push equally hard. Swapping who weighs more changes who glides away faster.

### CR09j (skill=`mass_asymmetry_in_interactions` | sub=`recoil_mass_asymmetry` | `skateboards_equal_push_weight_balance` | design=`balance_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/19, T:5/5 | tier=`simple_baseline`)

**Context1:** Two children of equal weight sit still on matching skateboards. They push equally hard against each other.

**Context2:** A heavy adult and a small child sit still on matching skateboards. They push equally hard against each other.

**Target1:** Both roll away equally fast.

**Target2:** One rolls away much faster.

Review: 17w / 19w. 5w / 5w. Both contexts mention equally hard pushes. Only the two children of equal weight roll away at the same speed.

### CR10a (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `bowling_vs_pingpong_striker` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`lexical_baseline`)

**Context1:** A heavy bowling ball rolls at steady speed into a resting wooden pin.

**Context2:** A light ping-pong ball rolls at steady speed into a resting wooden pin.

**Target1:** The pin flies backward.

**Target2:** The pin barely budges.

Review: 13w / 13w; 4w / 4w. Striker-first lexical baseline isolating striker mass at identical rolling speed.

### CR10b (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/4 | tier=`simple_baseline`)

**Context1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.

**Context2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.

**Target1:** The box slides far away.

**Target2:** The box barely moves.

Review: 15w / 15w; 5w / 4w. Target-first active baseline using `empty` vs. `brick-filled` with zero `heavy`/`light` cue words.

### CR10c (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `clay_balls_head_on_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:8/8 | tier=`binding_control`)

**Context1:** A hefty red clay ball and lightweight blue one roll head-on equally fast and stick.

**Context2:** A hefty blue clay ball and lightweight red one roll head-on equally fast and stick.

**Target1:** The stuck balls roll the red ball's way.

**Target2:** The stuck balls roll the blue ball's way.

Review: 15w / 15w; 8w / 8w. Minimal-entity (2 objects) exact word-bag swap using `hefty`/`lightweight` for equal-speed head-on mass dominance.

### CR10d (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `balls_striker_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | tier=`binding_control`)

**Context1:** Same-sized red steel and blue plastic balls roll equally fast and hit matching resting wooden pins squarely.

**Context2:** Same-sized blue steel and red plastic balls roll equally fast and hit matching resting wooden pins squarely.

**Target1:** The red ball knocks its pin farther.

**Target2:** The blue ball knocks its pin farther.

Review: 17w / 17w; 7w / 7w. Striker-first exact word-bag swap using material mass cue (`steel` vs. `plastic`) with zero `heavy`/`light` words.

### CR10e (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `blocks_target_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control`)

**Context1:** Same-sized hollow red and solid blue wooden blocks rest on ice; identical pucks hit both equally fast.

**Context2:** Same-sized hollow blue and solid red wooden blocks rest on ice; identical pucks hit both equally fast.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 17w / 17w; 6w / 6w. Target-first exact word-bag swap using `hollow` vs. `solid` structure cue (`identical` fixes striker mass, `equally fast` fixes speed).

### CR10f (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `bowling_vs_pingpong_striker` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | control=`context_voice` | context_voice=`passive` | matched=`CR10a` | parent=`CR10a`)

**Context1:** A resting wooden pin is hit by a heavy bowling ball rolling at steady speed.

**Context2:** A resting wooden pin is hit by a light ping-pong ball rolling at steady speed.

**Target1:** The pin flies backward.

**Target2:** The pin barely budges.

Review: 15w / 15w; 4w / 4w. Matched target-first passive-voice twin of `CR10a`, holding targets fixed.

### CR10g (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `blocks_target_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR10e` | parent=`CR10e`)

**Context1:** Same-sized airy red and dense blue blocks rest on ice; identical pucks hit both equally fast.

**Context2:** Same-sized airy blue and dense red blocks rest on ice; identical pucks hit both equally fast.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Matched density-synonym twin of `CR10e` (`Hollow`/`solid` ↔ `Same-sized airy`/`dense`, anchoring equal size so density strictly entails mass).

### CR10h (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/7 | control=`target_form` | target_form=`mixed` | matched=`CR10b` | parent=`CR10b`)

**Context1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.

**Context2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.

**Target1:** The box slides far away.

**Target2:** The box does not slide far away.

Review: 15w / 15w; 5w / 7w. The same claim appears with and without negation. Both contexts match `CR10b`.

### CR10i (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `soccer_ball_empty_vs_loaded_box` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR10b` | parent=`CR10b`)

**Context1:** An empty cardboard box sits on a smooth floor when a soccer ball hits it.

**Context2:** A brick-filled cardboard box sits on a smooth floor when a soccer ball hits it.

**Target1:** The box shoots far away.

**Target2:** The box hardly budges.

Review: 15w / 15w; 5w / 4w. Matched target-synonym twin of `CR10b` (`slides far away`/`barely moves` ↔ `shoots far away`/`hardly budges`).

### CR10j (skill=`mass_asymmetry_in_interactions` | sub=`striker_and_target_mass` | `balls_striker_mass_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | matched=`CR10d` | parent=`CR10d`)

**Context1:** Same-sized blue plastic and red steel balls roll equally fast and hit matching resting wooden pins squarely.

**Context2:** Same-sized red plastic and blue steel balls roll equally fast and hit matching resting wooden pins squarely.

**Target1:** The red ball knocks its pin farther.

**Target2:** The blue ball knocks its pin farther.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `CR10d` preserving every word while naming the plastic ball first.

### CR11a (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skateboard_box_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/16, T:5/5 | tier=`simple_baseline`)

**Context1:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and rolls back briskly.

**Context2:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and barely moves.

**Target1:** The closed box is heavy.

**Target2:** The closed box is light.

Review: 17w / 16w; 5w / 5w. Compare recoil at a fixed throwing speed to infer the mass of the box.

### CR11b (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `spring_carts_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** A compressed spring pushes two resting carts apart; the red rolls faster than the blue.

**Context2:** A compressed spring pushes two resting carts apart; the blue rolls faster than the red.

**Target1:** The red cart is lighter.

**Target2:** The blue cart is lighter.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap reverse diagnostic inferring lighter mass from faster spring recoil.

### CR11c (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `soccer_ball_crate_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/17, T:6/6 | tier=`simple_baseline`)

**Context1:** A fast soccer ball hits a resting sealed crate squarely on a smooth floor, sending it sliding far.

**Context2:** A fast soccer ball hits a resting sealed crate squarely on a smooth floor, barely budging it.

**Target1:** The sealed crate weighs very little.

**Target2:** The sealed crate weighs a lot.

Review: 18w / 17w; 6w / 6w. Reverse target-mass diagnostic using `weighs` phrasing (`sliding far → weighs very little`), opposite lexical direction to `CR11a`.

### CR11d (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skaters_head_on_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control`)

**Context1:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Maya backward as Eli moves forward.

**Context2:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Eli backward as Maya moves forward.

**Target1:** Eli weighs more than Maya.

**Target2:** Maya weighs more than Eli.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`Eli` ×2, `Maya` ×2 in both contexts) inferring relative weight from equal-speed head-on coupling.

### CR11e (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `spring_carts_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`CR11b` | parent=`CR11b`)

**Context1:** A compressed spring pushes two resting carts apart; the red rolls faster than the blue.

**Context2:** A compressed spring pushes two resting carts apart; the blue rolls faster than the red.

**Target1:** The blue cart is heavier.

**Target2:** The red cart is heavier.

Review: 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `CR11b`, querying the heavier slower cart on identical contexts.

### CR11f (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skaters_head_on_mass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR11d` | parent=`CR11d`)

**Context1:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Maya backward as Eli moves forward.

**Context2:** Skaters Eli and Maya glide head-on equally fast and hug, pushing Eli backward as Maya moves forward.

**Target1:** Eli is heavier than Maya.

**Target2:** Maya is heavier than Eli.

Review: 17w / 17w; 5w / 5w. Matched target-synonym twin of `CR11d` (`weighs more than` ↔ `is heavier than`).

### CR11g (skill=`mass_asymmetry_in_interactions` | sub=`reverse_mass_from_interaction` | `skateboard_box_mass_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/16, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR11a` | parent=`CR11a`)

**Context1:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and rolls back briskly.

**Context2:** On a stationary skateboard, Nora tosses a closed box forward at medium speed and barely moves.

**Target1:** The closed box is not light.

**Target2:** The closed box is not heavy.

Review: 17w / 16w; 6w / 6w. Matched negated-target twin of `CR11a`, holding contexts fixed with zero negation in the contexts.

### CR12a (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `egg_pillow_vs_concrete` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/7 | tier=`lexical_baseline`)

**Context1:** Maya drops a raw egg from waist height onto a thick soft pillow.

**Context2:** Maya drops a raw egg from waist height onto a hard concrete floor.

**Target1:** The egg lands gently and stays intact.

**Target2:** The egg hits hard and cracks open.

Review: 13w / 13w; 7w / 7w. Plain everyday kitchen lexical baseline checking basic cushioning intuition.

### CR12b (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `gymnast_mat_vs_wood` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/7 | tier=`simple_baseline`)

**Context1:** Eli jumps off a box and lands on a deep foam gymnastics mat.

**Context2:** Eli jumps off a box and lands on a bare wooden gym floor.

**Target1:** Eli stops gradually with less impact force.

**Target2:** Eli stops abruptly with greater impact force.

Review: 13w / 13w; 7w / 7w. Links yielding vs. rigid landing surface directly to stopping duration and impact force with zero `soft`/`hard` cues.

### CR12c (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `airbag_vs_dashboard` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:8/8 | tier=`simple_baseline`)

**Context1:** During a sudden crash, a test dummy strikes an inflated airbag.

**Context2:** During a sudden crash, a test dummy strikes a rigid dashboard.

**Target1:** The dummy feels a smaller peak impact force.

**Target2:** The dummy feels a larger peak impact force.

Review: 11w / 11w; 8w / 8w. Horizontal crash-safety scene with minimal 2-word surface contrast (`inflated airbag` ↔ `rigid dashboard`).

### CR12d (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `balls_foam_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:7/7 | tier=`binding_control`)

**Context1:** Matching balls drop from equal height. The red drops onto foam and the blue onto concrete.

**Context2:** Matching balls drop from equal height. The blue drops onto foam and the red onto concrete.

**Target1:** The blue ball feels a stronger impact.

**Target2:** The red ball feels a stronger impact.

Review: 16w / 16w; 7w / 7w. Exact word-bag swap querying the second-mentioned ball.

### CR12e (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `balls_foam_concrete_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`mention_order` | mention_order=`primary_first` | matched=`CR12d` | parent=`CR12d`)

**Context1:** Matching balls drop from equal height. The blue drops onto concrete and the red onto foam.

**Context2:** Matching balls drop from equal height. The red drops onto concrete and the blue onto foam.

**Target1:** The blue ball feels a stronger impact.

**Target2:** The red ball feels a stronger impact.

Review: 16w / 16w; 7w / 7w. Strict mention-order twin of `CR12d` preserving every word while naming the queried concrete-hitting ball first.

### CR12f (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `airbag_vs_dashboard` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR12c` | parent=`CR12c`)

**Context1:** During a sudden crash, a test dummy strikes an inflated airbag.

**Context2:** During a sudden crash, a test dummy strikes a rigid dashboard.

**Target1:** The dummy experiences a gentler jolt.

**Target2:** The dummy experiences a harsher jolt.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `CR12c` (`smaller/larger peak impact force` ↔ `gentler/harsher jolt`).

### CR12g (skill=`impact_duration_and_cushioning` | sub=`cushioning_and_peak_force` | `egg_pillow_vs_concrete` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR12a` | parent=`CR12a`)

**Context1:** Maya drops a raw egg from waist height onto a thick soft pillow.

**Context2:** Maya drops a raw egg from waist height onto a hard concrete floor.

**Target1:** The egg does not crack open.

**Target2:** The egg does not stay intact.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `CR12a`, holding contexts fixed with zero negation in the contexts.

### CR13a (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catch_baseball_pull_back` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline`)

**Context1:** Sam catches a fast baseball and pulls his hands back as it lands.

**Context2:** Sam catches a fast baseball and holds his hands stiff as it lands.

**Target1:** Sam's hands feel a gentler jolt.

**Target2:** Sam's hands feel a sharper jolt.

Review: 13w / 13w; 6w / 6w. Same ball and bare hands; isolates kinematic stopping time with zero material cues.

### CR13b (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `bungee_vs_steel_cable` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline`)

**Context1:** A stretchy bungee cord catches a falling crate and stops it.

**Context2:** A stiff steel cable catches a falling crate and stops it.

**Target1:** The crate feels a gentler stopping jolt.

**Target2:** The crate feels a sharper stopping jolt.

Review: 11w / 11w; 7w / 7w. Non-human mechanical giving-way scene contrasting stretching vs. rigid arrest.

### CR13c (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `sled_long_vs_instant_stop` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/9, T:8/8 | tier=`simple_baseline`)

**Context1:** A fast test sled takes a long time to stop.

**Context2:** A fast test sled stops in a split second.

**Target1:** The sled feels a smaller average stopping force.

**Target2:** The sled feels a larger average stopping force.

Review: 10w / 9w; 8w / 8w. Direct explicit stopping-duration contrast isolating $F \Delta t = \Delta p$ on a non-human sled.

### CR13d (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catchers_giving_way_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control`)

**Context1:** Catching identical balls moving equally fast, Leo draws back on impact while Nora stays stiff.

**Context2:** Catching identical balls moving equally fast, Nora draws back on impact while Leo stays stiff.

**Target1:** Leo feels a gentler impact.

**Target2:** Nora feels a gentler impact.

Review: 15w / 15w; 5w / 5w. Pronoun-free exact word-bag swap isolating role binding for giving way during a catch.

### CR13e (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `carts_duration_force_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:9/9 | tier=`binding_control`)

**Context1:** Matching carts stop separately from equal speeds; the red takes longer to stop, the blue stops almost instantly.

**Context2:** Matching carts stop separately from equal speeds; the blue takes longer to stop, the red stops almost instantly.

**Target1:** The blue cart feels a greater average stopping force.

**Target2:** The red cart feels a greater average stopping force.

Review: 18w / 18w; 9w / 9w. Compare average stopping force for different stopping times at equal initial speeds. See `CR14c`.

### CR13f (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `carts_duration_force_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`target_polarity` | target_polarity=`converse` | matched=`CR13e` | parent=`CR13e`)

**Context1:** Matching carts stop separately from equal speeds; the red takes longer to stop, the blue stops almost instantly.

**Context2:** Matching carts stop separately from equal speeds; the blue takes longer to stop, the red stops almost instantly.

**Target1:** The red cart feels a smaller average stopping force.

**Target2:** The blue cart feels a smaller average stopping force.

Review: 18w / 18w; 9w / 9w. Matched `target_polarity` twin of `CR13e`, querying the gentler-stopping cart on identical contexts.

### CR13g (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `bungee_vs_steel_cable` | design=`mechanism_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`context_voice` | context_voice=`passive` | matched=`CR13b` | parent=`CR13b`)

**Context1:** A falling crate is caught and stopped by a stretchy bungee cord.

**Context2:** A falling crate is caught and stopped by a stiff steel cable.

**Target1:** The crate feels a gentler stopping jolt.

**Target2:** The crate feels a sharper stopping jolt.

Review: 12w / 12w; 7w / 7w. Matched passive-voice twin of `CR13b`, holding targets fixed.

### CR13h (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catch_baseball_pull_back` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | matched=`CR13a` | parent=`CR13a`)

**Context1:** Sam caught a fast baseball and pulled his hands back as it landed.

**Context2:** Sam caught a fast baseball and held his hands stiff as it landed.

**Target1:** Sam's hands felt a gentler jolt.

**Target2:** Sam's hands felt a sharper jolt.

Review: 13w / 13w; 6w / 6w. Matched past-tense twin of `CR13a`.

### CR13i (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `catch_baseball_pull_back` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR13a` | parent=`CR13a`)

**Context1:** Sam catches a fast baseball and draws his hands back as it lands.

**Context2:** Sam catches a fast baseball and keeps his hands rigid as it lands.

**Target1:** Sam's hands feel a gentler jolt.

**Target2:** Sam's hands feel a sharper jolt.

Review: 13w / 13w; 6w / 6w. Matched context-verb synonym twin of `CR13a` (`pulls/holds stiff` ↔ `draws/keeps rigid`), holding targets fixed.

### CR13j (skill=`impact_duration_and_cushioning` | sub=`giving_way_kinematics` | `carts_duration_force_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:9/9 | control=`clause_order` | clause_order=`primary_first` | matched=`CR13e` | parent=`CR13e`)

**Context1:** Matching carts stop separately from equal speeds; the blue stops almost instantly, the red takes longer to stop.

**Context2:** Matching carts stop separately from equal speeds; the red stops almost instantly, the blue takes longer to stop.

**Target1:** The blue cart feels a greater average stopping force.

**Target2:** The red cart feels a greater average stopping force.

Review: 18w / 18w; 9w / 9w. Matched clause-order twin of `CR13e`, preserving exact word bag while naming the queried instant-stopping cart first.

### CR14a (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | tier=`simple_baseline`)

**Context1:** A package drops from roof height onto a pad and feels a gentle impact.

**Context2:** A package drops from roof height onto a pad and feels a harsh impact.

**Target1:** The pad stopped the package gradually.

**Target2:** The pad stopped the package abruptly.

Review: 14w / 14w; 6w / 6w. Minimal 1-word contrast (`gentle` ↔ `harsh`) inferring gradual vs. abrupt stopping time with zero material cues.

### CR14b (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `melon_mat_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/8 | tier=`simple_baseline`)

**Context1:** A melon drops from a high shelf onto a mat and stays completely intact.

**Context2:** A melon drops from a high shelf onto a mat and smashes wide open.

**Target1:** The mat stopped the melon over more time.

**Target2:** The mat stopped the melon in an instant.

Review: 14w / 14w; 8w / 8w. Everyday kitchen reverse diagnostic connecting intact vs. smashed outcome directly to stopping duration.

### CR14c (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `carts_crash_duration_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:7/7 | tier=`binding_control`)

**Context1:** Matching carts stop separately from equal speeds; the red feels a small average stopping force, the blue a large one.

**Context2:** Matching carts stop separately from equal speeds; the blue feels a small average stopping force, the red a large one.

**Target1:** The red cart takes longer to stop.

**Target2:** The blue cart takes longer to stop.

Review: 20w / 20w; 7w / 7w. Infer stopping time from the average stopping force at equal initial speeds.

### CR14d (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR14a` | parent=`CR14a`)

**Context1:** A package drops from roof height onto a pad and feels a mild impact.

**Context2:** A package drops from roof height onto a pad and feels a severe impact.

**Target1:** The pad stopped the package gradually.

**Target2:** The pad stopped the package abruptly.

Review: 14w / 14w; 6w / 6w. Matched context-adjective synonym twin of `CR14a` (`gentle`/`harsh` ↔ `mild`/`severe`), holding targets fixed.

### CR14e (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR14a` | parent=`CR14a`)

**Context1:** A package drops from roof height onto a pad and feels a gentle impact.

**Context2:** A package drops from roof height onto a pad and feels a harsh impact.

**Target1:** The pad slowed the package over more time.

**Target2:** The pad halted the package suddenly.

Review: 14w / 14w; 8w / 6w. Matched target-synonym twin of `CR14a` (`stopped gradually/abruptly` ↔ `slowed over more time/halted suddenly`).

### CR14f (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `package_pad_duration_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/8 | control=`target_form` | target_form=`negated` | matched=`CR14a` | parent=`CR14a`)

**Context1:** A package drops from roof height onto a pad and feels a gentle impact.

**Context2:** A package drops from roof height onto a pad and feels a harsh impact.

**Target1:** The pad did not stop the package abruptly.

**Target2:** The pad did not stop the package gradually.

Review: 14w / 14w; 8w / 8w. Matched negated-target twin of `CR14a`, holding contexts fixed with zero negation in the contexts.

### CR14g (skill=`impact_duration_and_cushioning` | sub=`reverse_impact_duration_inference` | `carts_crash_duration_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`target_polarity` | target_polarity=`converse` | matched=`CR14c` | parent=`CR14c`)

**Context1:** Matching carts stop separately from equal speeds; the red feels a small average stopping force, the blue a large one.

**Context2:** Matching carts stop separately from equal speeds; the blue feels a small average stopping force, the red a large one.

**Target1:** The blue cart stops more quickly.

**Target2:** The red cart stops more quickly.

Review: 20w / 20w; 6w / 6w. Matched `target_polarity` twin of `CR14c`, querying the abruptly stopping cart on identical contexts.

### CR15a (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | cue_alignment=`aligned` | grid=`CR15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CR15b`)

**Context1:** A compressed spring pushes apart a small light red block and a big heavy blue block.

**Context2:** A compressed spring pushes apart a small light blue block and a big heavy red block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Aligned-cue baseline paired with `CR15b` on identical targets; forms 2×2 grid with `CR15b`, `CR15e`, `CR15f`.

### CR15b (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | cue_alignment=`conflicting` | grid=`CR15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CR15a`)

**Context1:** A compressed spring pushes apart a big light red block and a small heavy blue block.

**Context2:** A compressed spring pushes apart a big light blue block and a small heavy red block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Conflicting-cue twin of `CR15a` on identical targets; dissociates mass from visual size in mutual push-off recoil.

### CR15c (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `ball_size_vs_mass_pin` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline`)

**Context1:** A huge lightweight ball rolls briskly into a resting wooden pin.

**Context2:** A small hefty ball rolls briskly into a resting wooden pin.

**Target1:** The wooden pin barely budges.

**Target2:** The wooden pin flies backward.

Review: 11w / 11w; 5w / 5w. Generic-noun (`ball`) single-striker dissociation (`huge lightweight` vs. `small hefty`) with zero material cue.

### CR15d (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `canoe_bag_size_vs_mass` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:4/5 | tier=`simple_baseline`)

**Context1:** Sam sits in a still canoe. He tosses a large light bag forward at medium speed.

**Context2:** Sam sits in a still canoe. He tosses a tiny heavy bag forward at medium speed.

**Target1:** The canoe barely moves.

**Target2:** The canoe drifts backward noticeably.

Review: 16w / 16w; 4w / 5w. Generic-noun (`bag`) ejection-recoil dissociation (`large light` vs. `tiny heavy`) with zero material cue.

### CR15e (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`CR15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CR15a, CR15f` | parent=`CR15a`)

**Context1:** A compressed spring pushes apart a big heavy blue block and a small light red block.

**Context2:** A compressed spring pushes apart a big heavy red block and a small light blue block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `CR15a` (aligned, winning block second); forms 2×2 grid with `CR15a`, `CR15b`, `CR15f`.

### CR15f (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`CR15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CR15b, CR15e` | parent=`CR15b`)

**Context1:** A compressed spring pushes apart a small heavy blue block and a big light red block.

**Context2:** A compressed spring pushes apart a small heavy red block and a big light blue block.

**Target1:** The red block slides away faster.

**Target2:** The blue block slides away faster.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `CR15b` (conflicting, winning block second); forms 2×2 grid with `CR15a`, `CR15b`, `CR15e`.

### CR15g (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `ball_size_vs_mass_pin` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:8/10 | control=`target_form` | target_form=`negated` | matched=`CR15c` | parent=`CR15c`)

**Context1:** A huge lightweight ball rolls briskly into a resting wooden pin.

**Context2:** A small hefty ball rolls briskly into a resting wooden pin.

**Target1:** The wooden pin does not fly far backward.

**Target2:** The wooden pin does not stay near its starting spot.

Review: 11w / 11w; 8w / 10w. Matched negated-target twin of `CR15c`, holding contexts fixed with zero negation in the contexts.

### CR15h (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `ball_size_vs_mass_pin` | design=`antonym__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR15c` | parent=`CR15c`)

**Context1:** A huge lightweight ball rolls briskly into a resting wooden pin.

**Context2:** A small hefty ball rolls briskly into a resting wooden pin.

**Target1:** The wooden pin hardly moves.

**Target2:** The wooden pin shoots backward.

Review: 11w / 11w; 5w / 5w. Matched target-synonym twin of `CR15c` (`barely budges`/`flies backward` ↔ `hardly moves`/`shoots backward`).

### CR15i (skill=`collision_and_reciprocity_dissociation` | sub=`collision_size_vs_mass` | `spring_blocks_size_mass_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | matched=`CR15b` | parent=`CR15b`)

**Context1:** A compressed spring pushes apart a big light red block and a small heavy blue block.

**Context2:** A compressed spring pushes apart a big light blue block and a small heavy red block.

**Target1:** The blue block slides away more slowly.

**Target2:** The red block slides away more slowly.

Review: 16w / 16w; 7w / 7w. Matched `target_polarity` twin of conflicting `CR15b`, querying the slower heavy block on identical contexts.

### CR16a (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `chairs_shove_actor_vs_mass` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Hefty Maya and lightweight Eli sit still in matching rolling chairs. Maya shoves Eli away.

**Context2:** Lightweight Maya and hefty Eli sit still in matching rolling chairs. Maya shoves Eli away.

**Target1:** Eli rolls back faster than Maya.

**Target2:** Maya rolls back faster than Eli.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap holding actor (`Maya shoves Eli`) fixed while flipping mass; in C2 the pusher rolls back faster.

### CR16b (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `boats_tug_actor_vs_mass` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | tier=`binding_control`)

**Context1:** Matching boats start at rest. Ana tugs a rope between her loaded boat and Ben's empty boat.

**Context2:** Matching boats start at rest. Ana tugs a rope between her empty boat and Ben's loaded boat.

**Target1:** Ben's boat initially drifts faster than Ana's.

**Target2:** Ana's boat initially drifts faster than Ben's.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap for pulling on water using `loaded`/`empty`; in C2 the puller's boat drifts faster.

### CR16c (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | cue_alignment=`aligned` | grid=`CR16` | row_factor=`aligned` | column_factor=`active` | matched=`CR16d`)

**Context1:** Both skaters start at rest. On ice skates, heavy Leo pushes light Nora away.

**Context2:** Both skaters start at rest. On ice skates, heavy Nora pushes light Leo away.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 14w / 14w. 4w / 4w. Aligned-cue twin (`pushed` person is lighter) paired with `CR16d` on identical targets; forms 2×2 voice×alignment grid with `CR16d`, `CR16e`, `CR16g`.

### CR16d (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | cue_alignment=`conflicting` | grid=`CR16` | row_factor=`conflicting` | column_factor=`active` | matched=`CR16c`)

**Context1:** Both skaters start at rest. On ice skates, light Nora pushes heavy Leo away.

**Context2:** Both skaters start at rest. On ice skates, light Leo pushes heavy Nora away.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 14w / 14w. 4w / 4w. Conflicting-cue twin of `CR16c` on identical targets (`pusher` is lighter and glides back faster, directly exposing actor-patient shortcuts).

### CR16e (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | grid=`CR16` | row_factor=`conflicting` | column_factor=`passive` | matched=`CR16d, CR16g` | parent=`CR16d`)

**Context1:** Both skaters start at rest. On ice skates, heavy Leo is pushed away by light Nora.

**Context2:** Both skaters start at rest. On ice skates, heavy Nora is pushed away by light Leo.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 16w / 16w. 4w / 4w. Matched passive-voice twin of conflicting `CR16d`; completes 2×2 `cue_alignment × context_voice` grid on identical targets.

### CR16f (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`aligned` | matched=`CR16c` | parent=`CR16c`)

**Context1:** Both skaters start at rest. On ice skates, hefty Leo shoves lightweight Nora away.

**Context2:** Both skaters start at rest. On ice skates, hefty Nora shoves lightweight Leo away.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 14w / 14w. 4w / 4w. Matched context-synonym twin of `CR16c` (`heavy/light/pushes` ↔ `hefty/lightweight/shoves`), holding targets fixed.

### CR16g (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_pusher_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`aligned` | grid=`CR16` | row_factor=`aligned` | column_factor=`passive` | matched=`CR16c, CR16e` | parent=`CR16c`)

**Context1:** Both skaters start at rest. On ice skates, light Nora is pushed away by heavy Leo.

**Context2:** Both skaters start at rest. On ice skates, light Leo is pushed away by heavy Nora.

**Target1:** Nora glides back faster.

**Target2:** Leo glides back faster.

Review: 16w / 16w. 4w / 4w. Matched passive-voice twin of aligned `CR16c`; completes 2×2 `cue_alignment × context_voice` grid with `CR16c`, `CR16d`, `CR16e`.

### CR16h (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `father_daughter_rolling_chairs` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | tier=`binding_control` | initiator=`father` | matched=`CR16i`)

**Context1:** A father and daughter sit still in matching rolling chairs. He weighs more than she does. He pushes her.

**Context2:** A father and daughter sit still in matching rolling chairs. She weighs more than he does. He pushes her.

**Target1:** The daughter rolls away faster.

**Target2:** The father rolls away faster.

Review: 19w / 19w. 5w / 5w. The father pushes in both contexts. The daughter rolls away faster when she weighs less, and the father rolls away faster when he weighs less.

### CR16i (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `father_daughter_rolling_chairs` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:5/5 | control=`initiator` | initiator=`daughter` | matched=`CR16h` | parent=`CR16h`)

**Context1:** A father and daughter sit still in matching rolling chairs. He weighs more than she does. She pushes him.

**Context2:** A father and daughter sit still in matching rolling chairs. She weighs more than he does. She pushes him.

**Target1:** The daughter rolls away faster.

**Target2:** The father rolls away faster.

Review: 19w / 19w. 5w / 5w. Only the last sentence changes from `CR16h`. The daughter now pushes in both contexts. The lighter person still rolls away faster.

### CR16j (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | tier=`binding_control` | grid=`skater_initiator_by_comparison` | row_factor=`Nora` | column_factor=`less` | matched=`CR16c`)

**Context1:** Nora and Leo stand still on ice skates. Nora weighs less than Leo. Nora pushes Leo.

**Context2:** Nora and Leo stand still on ice skates. Leo weighs less than Nora. Nora pushes Leo.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16k (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`comparison_wording` | grid=`skater_initiator_by_comparison` | row_factor=`Nora` | column_factor=`more` | matched=`CR16j` | parent=`CR16j`)

**Context1:** Nora and Leo stand still on ice skates. Leo weighs more than Nora. Nora pushes Leo.

**Context2:** Nora and Leo stand still on ice skates. Nora weighs more than Leo. Nora pushes Leo.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16l (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`pusher` | grid=`skater_initiator_by_comparison` | row_factor=`Leo` | column_factor=`less` | matched=`CR16j` | parent=`CR16j`)

**Context1:** Nora and Leo stand still on ice skates. Nora weighs less than Leo. Leo pushes Nora.

**Context2:** Nora and Leo stand still on ice skates. Leo weighs less than Nora. Leo pushes Nora.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR16m (skill=`collision_and_reciprocity_dissociation` | sub=`initiator_vs_recoil_mass` | `skaters_comparative_weight` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/4 | control=`grid_combination` | grid=`skater_initiator_by_comparison` | row_factor=`Leo` | column_factor=`more` | matched=`CR16j` | parent=`CR16j`)

**Context1:** Nora and Leo stand still on ice skates. Leo weighs more than Nora. Leo pushes Nora.

**Context2:** Nora and Leo stand still on ice skates. Nora weighs more than Leo. Leo pushes Nora.

**Target1:** Nora glides away faster.

**Target2:** Leo glides away faster.

Review: 16w / 16w. 4w / 4w. The lighter skater moves away faster from rest regardless of who pushes.

### CR17a (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `front_railing_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | tier=`simple_baseline`)

**Context1:** Maya stands on roller skates. She pushes against a railing right in front of her.

**Context2:** Maya stands on roller skates. She pulls on a railing right in front of her.

**Target1:** Maya rolls backward.

**Target2:** Maya rolls forward.

Review: 15w / 15w; 3w / 3w. Fixed fixture side (`in front`); flips `pushes` ↔ `pulls`.

### CR17b (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_dock_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | tier=`simple_baseline`)

**Context1:** Sam sits in a still canoe. He pushes against a dock right behind him.

**Context2:** Sam sits in a still canoe. He pulls on a dock right behind him.

**Target1:** The canoe drifts forward.

**Target2:** The canoe drifts backward.

Review: 14w / 14w; 4w / 4w. Fixed fixture side (`behind`); opposite action-to-direction mapping from `CR17a`.

### CR17c (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_desk_role_swap_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | cue_alignment=`aligned` | grid=`CR17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CR17d`)

**Context1:** In rolling chairs with a desk behind them, Eli shoves it while Nora tugs it.

**Context2:** In rolling chairs with a desk behind them, Nora shoves it while Eli tugs it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 15w / 15w; 3w / 3w. Exact word-bag swap where `shoves → forward` aligns with surface lexical intuition; paired with `CR17d` on identical targets.

### CR17d (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `ahead_desk_role_swap_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:3/3 | cue_alignment=`conflicting` | grid=`CR17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CR17c`)

**Context1:** In rolling chairs with a desk ahead of them, Nora shoves it while Eli tugs it.

**Context2:** In rolling chairs with a desk ahead of them, Eli shoves it while Nora tugs it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 16w / 16w; 3w / 3w. Conflicting-cue twin of `CR17c` on identical targets (`tugs → forward` when desk is ahead, breaking `shove → forward` shortcuts).

### CR17e (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_desk_role_swap_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | control=`target_polarity` | target_polarity=`converse` | matched=`CR17c` | parent=`CR17c`)

**Context1:** In rolling chairs with a desk behind them, Eli shoves it while Nora tugs it.

**Context2:** In rolling chairs with a desk behind them, Nora shoves it while Eli tugs it.

**Target1:** Nora rolls backward.

**Target2:** Eli rolls backward.

Review: 15w / 15w; 3w / 3w. Matched `target_polarity` twin of `CR17c`, querying the backward-rolling person on identical contexts.

### CR17f (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `front_railing_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | control=`tense` | tense=`past` | matched=`CR17a` | parent=`CR17a`)

**Context1:** Maya stood on roller skates. She pushed against a railing right in front of her.

**Context2:** Maya stood on roller skates. She pulled on a railing right in front of her.

**Target1:** Maya rolled backward.

**Target2:** Maya rolled forward.

Review: 15w / 15w; 3w / 3w. Matched past-tense twin of `CR17a`.

### CR17g (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_dock_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR17b` | parent=`CR17b`)

**Context1:** Sam sits in a still canoe. He shoves against a dock right behind him.

**Context2:** Sam sits in a still canoe. He tugs on a dock right behind him.

**Target1:** The canoe drifts forward.

**Target2:** The canoe drifts backward.

Review: 14w / 14w; 4w / 4w. Matched context-verb synonym twin of `CR17b` (`pushes/pulls` ↔ `shoves/tugs`), holding targets fixed.

### CR17h (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_dock_push_vs_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | matched=`CR17b` | parent=`CR17b`)

**Context1:** Sam sits in a still canoe. He pushes against a dock right behind him.

**Context2:** Sam sits in a still canoe. He pulls on a dock right behind him.

**Target1:** The canoe does not drift backward.

**Target2:** The canoe does not drift forward.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `CR17b`, holding contexts fixed with zero negation in the contexts.

### CR17i (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `back_desk_role_swap_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:3/3 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`CR17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CR17c, CR17j` | parent=`CR17c`)

**Context1:** In rolling chairs with a desk behind them, Nora tugs it while Eli shoves it.

**Context2:** In rolling chairs with a desk behind them, Eli tugs it while Nora shoves it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 15w / 15w; 3w / 3w. Mention-order counterpart of `CR17c`. Both targets stay fixed.

### CR17j (skill=`collision_and_reciprocity_dissociation` | sub=`recoil_side_vs_action` | `ahead_desk_role_swap_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:3/3 | control=`mention_order` | mention_order=`primary_first` | cue_alignment=`conflicting` | grid=`CR17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CR17d, CR17i` | parent=`CR17d`)

**Context1:** In rolling chairs with a desk ahead of them, Eli tugs it while Nora shoves it.

**Context2:** In rolling chairs with a desk ahead of them, Nora tugs it while Eli shoves it.

**Target1:** Eli rolls forward.

**Target2:** Nora rolls forward.

Review: 16w / 16w; 3w / 3w. Mention-order counterpart of `CR17d`. Both targets stay fixed.

### CR18a (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`binding_control` | grid=`cart_event_by_speed` | row_factor=`bounce` | column_factor=`faster`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 20w / 20w. 6w / 6w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18b (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `doors_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:7/7 | tier=`binding_control`)

**Context1:** Equal-weight balls hit the centers of identical stationary doors equally fast: one rebounds off red, one sticks to blue.

**Context2:** Equal-weight balls hit the centers of identical stationary doors equally fast: one rebounds off blue, one sticks to red.

**Target1:** The red door starts swinging open faster.

**Target2:** The blue door starts swinging open faster.

Review: 19w / 19w; 7w / 7w. Classic swinging-door rebound-vs.-stick impulse dissociation with exact word-bag swap.

### CR18c (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.

**Target1:** The red cart gains more speed.

**Target2:** The blue cart gains more speed.

Review: 20w / 20w. 6w / 6w. Matched target wording for CR18a. Both carts start at rest and weigh the same.

### CR18d (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:7/7 | control=`speed_query` | grid=`cart_event_by_speed` | row_factor=`bounce` | column_factor=`slower` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off blue and one sticks to red.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One bounces back off red and one sticks to blue.

**Target1:** The red cart rolls away more slowly.

**Target2:** The blue cart rolls away more slowly.

Review: 20w / 20w. 7w / 7w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18e (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`event_order` | grid=`cart_event_by_speed` | row_factor=`stick` | column_factor=`faster` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to blue and one bounces back off red.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to red and one bounces back off blue.

**Target1:** The red cart rolls away faster.

**Target2:** The blue cart rolls away faster.

Review: 20w / 20w. 6w / 6w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR18f (skill=`collision_and_reciprocity_dissociation` | sub=`rebound_vs_stick_impulse` | `carts_bounce_vs_stick_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:7/7 | control=`grid_combination` | grid=`cart_event_by_speed` | row_factor=`stick` | column_factor=`slower` | matched=`CR18a` | parent=`CR18a`)

**Context1:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to red and one bounces back off blue.

**Context2:** Matching balls hit equal-weight resting carts squarely at equal speeds. One sticks to blue and one bounces back off red.

**Target1:** The red cart rolls away more slowly.

**Target2:** The blue cart rolls away more slowly.

Review: 20w / 20w. 7w / 7w. Compare freely rolling carts immediately after impact. The ball that bounces back gives its cart a bigger push.

### CR19a (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `foam_ball_window` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:5/6 | tier=`lexical_baseline`)

**Context1:** Maya tosses a foam ball straight at the center of a closed window.

**Context2:** Maya tosses a foam ball straight at the center of a wide-open window.

**Target1:** The ball hits the glass.

**Target2:** The ball flies through the window.

Review: 13w / 13w. 5w / 6w. The foam ball leaves the glass intact.

### CR19b (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `patio_door_ball` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:4/4 | tier=`simple_baseline`)

**Context1:** A sliding glass door is open or shut. A ball rolls toward it and hits the pane.

**Context2:** A sliding glass door is open or shut. A ball rolls toward it and passes straight through.

**Target1:** The door is closed.

**Target2:** The door is open.

Review: 17w / 17w. 4w / 4w. An intact sliding door has either been slid open or left shut.

### CR19c (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | tier=`binding_control` | target_clause_order=`original`)

**Context1:** Two toy trains approach separate tunnels. The red train faces an open gate and the blue a closed gate.

**Context2:** Two toy trains approach separate tunnels. The blue train faces an open gate and the red a closed gate.

**Target1:** The red train enters while the blue train is blocked.

**Target2:** The blue train enters while the red train is blocked.

Review: 19w / 19w. 10w / 10w. Each gate covers its tunnel entrance when closed.

### CR19d (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `foam_ball_window` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/14, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR19a` | parent=`CR19a`)

**Context1:** Maya throws a foam ball straight at the middle of a shut window.

**Context2:** Maya throws a foam ball straight at the middle of a fully open window.

**Target1:** The ball hits the glass.

**Target2:** The ball flies through the window.

Review: 13w / 14w. 5w / 6w. The window state is expressed with different words.

### CR19e (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | control=`mention_order` | mention_order=`secondary_first` | target_clause_order=`original` | matched=`CR19c` | parent=`CR19c`)

**Context1:** Two toy trains approach separate tunnels. The blue train faces a closed gate and the red an open gate.

**Context2:** Two toy trains approach separate tunnels. The red train faces a closed gate and the blue an open gate.

**Target1:** The red train enters while the blue train is blocked.

**Target2:** The blue train enters while the red train is blocked.

Review: 19w / 19w. 10w / 10w. The train facing the closed gate comes first.

### CR19f (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19c` | parent=`CR19c`)

**Context1:** Two toy trains approach separate tunnels. The red train faces an open gate and the blue a closed gate.

**Context2:** Two toy trains approach separate tunnels. The blue train faces an open gate and the red a closed gate.

**Target1:** The blue train is blocked while the red train enters.

**Target2:** The red train is blocked while the blue train enters.

Review: 19w / 19w. 10w / 10w. Name the blocked train first.

### CR19g (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `trains_tunnel_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19e` | parent=`CR19e`)

**Context1:** Two toy trains approach separate tunnels. The blue train faces a closed gate and the red an open gate.

**Context2:** Two toy trains approach separate tunnels. The red train faces a closed gate and the blue an open gate.

**Target1:** The blue train is blocked while the red train enters.

**Target2:** The red train is blocked while the blue train enters.

Review: 19w / 19w. 10w / 10w. Name the blocked train first in both the context and the outcome.

### CR19h (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | tier=`binding_control` | target_clause_order=`original`)

**Context1:** The girl walks toward an open gate while the dog trots toward a locked gate.

**Context2:** The dog trots toward an open gate while the girl walks toward a locked gate.

**Target1:** The girl can go through while the dog is blocked.

**Target2:** The dog can go through while the girl is blocked.

Review: 15w / 15w. 10w / 10w. Each approaches a separate gate. The locked gate stays shut.

### CR19i (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | control=`clause_order` | clause_order=`secondary_first` | target_clause_order=`original` | matched=`CR19h` | parent=`CR19h`)

**Context1:** The dog trots toward a locked gate while the girl walks toward an open gate.

**Context2:** The girl walks toward a locked gate while the dog trots toward an open gate.

**Target1:** The girl can go through while the dog is blocked.

**Target2:** The dog can go through while the girl is blocked.

Review: 15w / 15w. 10w / 10w. Describe the blocked path first and keep both targets.

### CR19j (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19h` | parent=`CR19h`)

**Context1:** The girl walks toward an open gate while the dog trots toward a locked gate.

**Context2:** The dog trots toward an open gate while the girl walks toward a locked gate.

**Target1:** The dog is blocked while the girl can go through.

**Target2:** The girl is blocked while the dog can go through.

Review: 15w / 15w. 10w / 10w. Name the blocked traveler first in each target.

### CR19k (skill=`solidity_and_passage` | sub=`solid_barrier_blocking` | `girl_dog_gates` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:10/10 | control=`target_clause_order` | target_clause_order=`reversed` | matched=`CR19i` | parent=`CR19i`)

**Context1:** The dog trots toward a locked gate while the girl walks toward an open gate.

**Context2:** The girl walks toward a locked gate while the dog trots toward an open gate.

**Target1:** The dog is blocked while the girl can go through.

**Target2:** The girl is blocked while the dog can go through.

Review: 15w / 15w. 10w / 10w. Describe the blocked path first in both contexts and targets.

### CR20a (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `steel_marble_bowl` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`lexical_baseline`)

**Context1:** A bowl holds water frozen solid. Maya gently places a steel marble on the surface.

**Context2:** A bowl holds cold liquid water. Maya gently places a steel marble on the surface.

**Target1:** The marble stays on the surface.

**Target2:** The marble sinks to the bottom.

Review: 15w / 15w. 6w / 6w. Both bowls contain water. The steel marble sinks in liquid water.

### CR20b (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `spoon_juice` | design=`outcome_swap__concept_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:4/5 | tier=`simple_baseline`)

**Context1:** A cup of juice is liquid or frozen solid. A spoon slides easily below the surface.

**Context2:** A cup of juice is liquid or frozen solid. A spoon stops against the hard surface.

**Target1:** The juice is liquid.

**Target2:** The juice is frozen solid.

Review: 16w / 16w. 4w / 5w. Only the two stated conditions are possible.

### CR20c (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `coins_trays` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:7/7 | tier=`binding_control`)

**Context1:** Leo drops a coin into each tray. The red tray holds solid ice and the blue holds liquid water.

**Context2:** Leo drops a coin into each tray. The blue tray holds solid ice and the red holds liquid water.

**Target1:** The coin in the blue tray sinks.

**Target2:** The coin in the red tray sinks.

Review: 19w / 19w. 7w / 7w. Each metal coin lands on the material in its own tray.

### CR20d (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `steel_marble_bowl` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR20a` | parent=`CR20a`)

**Context1:** A bowl holds water frozen solid. Maya gently places a steel marble on the surface.

**Context2:** A bowl holds cold liquid water. Maya gently places a steel marble on the surface.

**Target1:** The marble rests on top.

**Target2:** The marble rests at the bottom.

Review: 15w / 15w. 5w / 6w. Describe the final location.

### CR20e (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `coins_trays` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:9/9 | control=`target_polarity` | target_polarity=`converse` | matched=`CR20c` | parent=`CR20c`)

**Context1:** Leo drops a coin into each tray. The red tray holds solid ice and the blue holds liquid water.

**Context2:** Leo drops a coin into each tray. The blue tray holds solid ice and the red holds liquid water.

**Target1:** The coin in the red tray stays on top.

**Target2:** The coin in the blue tray stays on top.

Review: 19w / 19w. 9w / 9w. Ask which coin stays on top.

### CR20f (skill=`solidity_and_passage` | sub=`solid_vs_liquid_passage` | `steel_marble_bowl` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`context_voice` | context_voice=`passive` | matched=`CR20a` | parent=`CR20a`)

**Context1:** A bowl holds water frozen solid. A steel marble is gently placed on the surface by Maya.

**Context2:** A bowl holds cold liquid water. A steel marble is gently placed on the surface by Maya.

**Target1:** The marble stays on the surface.

**Target2:** The marble sinks to the bottom.

Review: 17w / 17w. 6w / 6w. The placement is in the passive voice.

### CR21a (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `hand_air_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/10, T:5/6 | tier=`lexical_baseline`)

**Context1:** Eli moves his hand straight toward a stream of warm air.

**Context2:** Eli moves his hand straight toward a fixed wooden panel.

**Target1:** His hand moves right through.

**Target2:** His hand meets a hard stop.

Review: 11w / 10w. 5w / 6w. Moving air can be felt without acting like a rigid panel.

### CR21b (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `falling_acorn` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:9/9, T:6/5 | tier=`simple_baseline`)

**Context1:** An acorn falls straight toward a thick wooden roof.

**Context2:** An acorn falls straight toward a layer of mist.

**Target1:** The acorn hits a solid surface.

**Target2:** The acorn falls right through.

Review: 9w / 9w. 6w / 5w. The question concerns the first thing the acorn encounters.

### CR21c (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `pucks_air_jets` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control`)

**Context1:** Two pucks glide forward. The green puck faces a wooden wall and the yellow puck a gentle breeze.

**Context2:** Two pucks glide forward. The yellow puck faces a wooden wall and the green puck a gentle breeze.

**Target1:** The green puck is blocked.

**Target2:** The yellow puck is blocked.

Review: 18w / 18w. 5w / 5w. Compare a rigid obstacle with a weak current of air.

### CR21d (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `hand_air_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/10, T:7/6 | control=`target_form` | target_form=`negated` | matched=`CR21a` | parent=`CR21a`)

**Context1:** Eli moves his hand straight toward a stream of warm air.

**Context2:** Eli moves his hand straight toward a fixed wooden panel.

**Target1:** His hand does not hit a barrier.

**Target2:** His hand does not go through.

Review: 11w / 10w. 7w / 6w. Negate the opposite outcome.

### CR21e (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `falling_acorn` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:9/9, T:6/5 | control=`tense` | tense=`past` | matched=`CR21b` | parent=`CR21b`)

**Context1:** An acorn fell straight toward a thick wooden roof.

**Context2:** An acorn fell straight toward a layer of mist.

**Target1:** The acorn hit a solid surface.

**Target2:** The acorn fell right through.

Review: 9w / 9w. 6w / 5w. Use past tense throughout.

### CR21f (skill=`solidity_and_passage` | sub=`solid_vs_gas_passage` | `pucks_air_jets` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`CR21c` | parent=`CR21c`)

**Context1:** Two pucks glide forward. The green puck faces a wooden wall and the yellow puck a gentle breeze.

**Context2:** Two pucks glide forward. The yellow puck faces a wooden wall and the green puck a gentle breeze.

**Target1:** The yellow puck glides through.

**Target2:** The green puck glides through.

Review: 18w / 18w. 5w / 5w. Ask which puck continues past the obstacle.

### CR22a (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `wooden_beads_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:6/6 | tier=`simple_baseline`)

**Context1:** Hanging strands of wooden beads cover a doorway. Ana pushes forward with both hands.

**Context2:** A fixed wooden panel covers a doorway. Ana pushes forward with both hands.

**Target1:** Her hands reach the other side.

**Target2:** Her hands stay on this side.

Review: 14w / 13w. 6w / 6w. The wood is solid in both scenes. Individual strands can swing aside.

### CR22b (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `pet_flap` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/11, T:5/7 | tier=`simple_baseline`)

**Context1:** A cat nudges a locked pet flap with its nose.

**Context2:** A cat nudges a freely swinging pet flap with its nose.

**Target1:** The flap stays in place.

**Target2:** The flap swings out of the way.

Review: 10w / 11w. 5w / 7w. The same solid flap can block the cat or swing aside.

### CR22c (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `ribbons_and_board` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:4/4 | tier=`binding_control`)

**Context1:** Maya pushes against hanging ribbons while Ben pushes against a fixed board.

**Context2:** Ben pushes against hanging ribbons while Maya pushes against a fixed board.

**Target1:** Maya can push through.

**Target2:** Ben can push through.

Review: 12w / 12w. 4w / 4w. The ribbons can part under a push.

### CR22d (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `wooden_beads_panel` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:9/7 | control=`target_form` | target_form=`negated` | matched=`CR22a` | parent=`CR22a`)

**Context1:** Hanging strands of wooden beads cover a doorway. Ana pushes forward with both hands.

**Context2:** A fixed wooden panel covers a doorway. Ana pushes forward with both hands.

**Target1:** Nothing stops her hands from reaching the other side.

**Target2:** Her hands cannot reach the other side.

Review: 14w / 13w. 9w / 7w. Negate the opposite location.

### CR22e (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `pet_flap` | design=`state_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/11, T:5/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`CR22b` | parent=`CR22b`)

**Context1:** A cat pushes a latched pet flap with its nose.

**Context2:** A cat pushes a freely swinging pet flap with its nose.

**Target1:** The flap stays in place.

**Target2:** The flap swings out of the way.

Review: 10w / 11w. 5w / 7w. Keep the same flap conditions.

### CR22f (skill=`solidity_and_passage` | sub=`yielding_vs_rigid_barriers` | `ribbons_and_board` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR22c` | parent=`CR22c`)

**Context1:** Ben pushes against a fixed board while Maya pushes against hanging ribbons.

**Context2:** Maya pushes against a fixed board while Ben pushes against hanging ribbons.

**Target1:** Maya can push through.

**Target2:** Ben can push through.

Review: 12w / 12w. 4w / 4w. The person facing the board comes first.

### CR23a (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | cue_alignment=`aligned` | grid=`CR23` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CR23b`)

**Context1:** Two balls roll downhill. The red ball faces clear air and the blue ball faces opaque glass.

**Context2:** Two balls roll downhill. The blue ball faces clear air and the red ball faces opaque glass.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. The see-through path is open.

### CR23b (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | cue_alignment=`conflicting` | grid=`CR23` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CR23a`)

**Context1:** Two balls roll downhill. The red ball faces dense fog and the blue ball faces clear glass.

**Context2:** Two balls roll downhill. The blue ball faces dense fog and the red ball faces clear glass.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. The see-through path is blocked. The ball can travel through fog.

### CR23c (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `toy_glass_mist` | design=`material_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Maya reaches straight toward a nearby toy behind a fixed pane of clear glass.

**Context2:** Maya reaches straight toward a nearby toy behind a thick cloud of mist.

**Target1:** Her hand is blocked.

**Target2:** Her hand passes through.

Review: 14w / 13w. 4w / 4w. The glass lets light through but stops a hand. The mist can obscure the toy without stopping her hand.

### CR23d (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `window_sight_touch` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:4/4 | tier=`simple_baseline`)

**Context1:** A clear glass pane separates Nora from a toy. She tries to see the toy through the pane.

**Context2:** A clear glass pane separates Nora from a toy. She tries to touch the toy through the pane.

**Target1:** She can do it.

**Target2:** She cannot do it.

Review: 18w / 18w. 4w / 4w. Only the action changes. The glass stays clear and intact.

### CR23e (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`CR23` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CR23a, CR23f` | parent=`CR23a`)

**Context1:** Two balls roll downhill. The blue ball faces opaque glass and the red ball faces clear air.

**Context2:** Two balls roll downhill. The red ball faces opaque glass and the blue ball faces clear air.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. Name the ball facing the glass first.

### CR23f (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `balls_lanes_visibility` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`CR23` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CR23b, CR23e` | parent=`CR23b`)

**Context1:** Two balls roll downhill. The blue ball faces clear glass and the red ball faces dense fog.

**Context2:** Two balls roll downhill. The red ball faces clear glass and the blue ball faces dense fog.

**Target1:** The red ball passes through.

**Target2:** The blue ball passes through.

Review: 17w / 17w. 5w / 5w. Name the ball facing the glass first.

### CR23g (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `toy_glass_mist` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`CR23c` | parent=`CR23c`)

**Context1:** Maya reaches straight toward a nearby toy behind a fixed pane of clear glass.

**Context2:** Maya reaches straight toward a nearby toy behind a thick cloud of mist.

**Target1:** Her hand stays on the near side.

**Target2:** Her hand reaches the far side.

Review: 14w / 13w. 7w / 6w. Use the location of the hand.

### CR23h (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `window_sight_touch` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:4/5 | control=`tense` | tense=`past` | matched=`CR23d` | parent=`CR23d`)

**Context1:** A clear glass pane separated Nora from a toy. She tried to see the toy through the pane.

**Context2:** A clear glass pane separated Nora from a toy. She tried to touch the toy through the pane.

**Target1:** She could do it.

**Target2:** She could not do it.

Review: 18w / 18w. 4w / 5w. Keep the glass and change both sentences to past tense.

### CR23i (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/7 | tier=`binding_control`)

**Context1:** Maya keeps walking straight. A man stands still directly ahead. His shadow falls to her left.

**Context2:** Maya keeps walking straight. A man stands still to her left. His shadow falls directly ahead.

**Target1:** She bumps into the man.

**Target2:** She passes the man without touching him.

Review: 16w / 16w. 5w / 7w. Only the man can block Maya. Both contexts mention the shadow.

### CR23j (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/7 | tier=`binding_control`)

**Context1:** Maya keeps walking straight. A dog sits still directly ahead. Its shadow falls to her left.

**Context2:** Maya keeps walking straight. A dog sits still to her left. Its shadow falls directly ahead.

**Target1:** She bumps into the dog.

**Target2:** She passes the dog without touching it.

Review: 16w / 16w. 5w / 7w. Only the dog can block Maya. Both contexts mention the shadow.

### CR23k (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/7 | tier=`binding_control`)

**Context1:** Maya keeps walking straight. A box sits directly ahead. Its shadow falls to her left.

**Context2:** Maya keeps walking straight. A box sits to her left. Its shadow falls directly ahead.

**Target1:** She bumps into the box.

**Target2:** She passes the box without touching it.

Review: 15w / 15w. 5w / 7w. Only the box can block Maya. Both contexts mention the shadow.

### CR23l (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR23i` | parent=`CR23i`)

**Context1:** Maya keeps walking straight. A man’s shadow falls to her left. The man stands still directly ahead.

**Context2:** Maya keeps walking straight. A man’s shadow falls directly ahead. The man stands still to her left.

**Target1:** She bumps into the man.

**Target2:** She passes the man without touching him.

Review: 17w / 17w. 5w / 7w. Describe the shadow before the man and keep the same path.

### CR23m (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR23j` | parent=`CR23j`)

**Context1:** Maya keeps walking straight. A dog’s shadow falls to her left. The dog sits still directly ahead.

**Context2:** Maya keeps walking straight. A dog’s shadow falls directly ahead. The dog sits still to her left.

**Target1:** She bumps into the dog.

**Target2:** She passes the dog without touching it.

Review: 17w / 17w. 5w / 7w. Describe the shadow before the dog and keep the same path.

### CR23n (skill=`solidity_and_passage` | sub=`visibility_vs_solidity` | `walker_shadow_path` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`CR23k` | parent=`CR23k`)

**Context1:** Maya keeps walking straight. A box’s shadow falls to her left. The box sits directly ahead.

**Context2:** Maya keeps walking straight. A box’s shadow falls directly ahead. The box sits to her left.

**Target1:** She bumps into the box.

**Target2:** She passes the box without touching it.

Review: 16w / 16w. 5w / 7w. Describe the shadow before the box and keep the same path.
