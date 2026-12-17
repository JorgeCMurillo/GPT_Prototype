# Physical Interactions — `attraction_and_repulsion` (`physical_interactions_v0_3`)

Compiled release `physical_interactions_v0_3` containing **133 pairs** across **1 family**, **5 skills**, **15 sub-scenarios**, and **64 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `attraction_and_repulsion` | `magnetic_orientation_and_alignment` | 3 | 13 | 26 (13 + 13) | 20.00% |
| `attraction_and_repulsion` | `electrostatic_charge_interactions` | 3 | 13 | 26 (13 + 13) | 20.00% |
| `attraction_and_repulsion` | `distance_and_barriers` | 3 | 13 | 26 (13 + 13) | 20.00% |
| `attraction_and_repulsion` | `magnetic_response_and_reciprocity` | 3 | 13 | 26 (13 + 13) | 20.00% |
| `attraction_and_repulsion` | `attraction_repulsion_dissociation` | 3 | 12 | 29 (12 + 17) | 20.00% |

## Family: `attraction_and_repulsion` (64 scenes, 133 pairs)

### AR01a (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Maya brings the opposite ends of two bar magnets close together.

**Context2:** Maya brings the matching ends of two bar magnets close together.

**Target1:** The magnets pull together.

**Target2:** The magnets push apart.

Review: 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word orientation contrast (`opposite` ↔ `matching`); parent for `AR01f`, `AR01g`, and `AR01h`.

### AR01b (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `wand_magnets_color_ends` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Eli releases two nearby identical wand magnets on a track, one red end facing the other's blue end.

**Context2:** Eli releases two nearby identical wand magnets on a track, one red end facing the other's red end.

**Target1:** The two magnets snap together.

**Target2:** The two magnets slide apart.

Review: 18w / 18w; 5w / 5w. Color-coded identical wand magnets testing opposite vs. matching ends without using the words `opposite` or `matching`.

### AR01c (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `ring_magnets_pencil_stack` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Stacked on a pencil, two ring magnets have opposite sides facing.

**Context2:** Stacked on a pencil, two ring magnets have matching sides facing.

**Target1:** The top ring drops onto the other.

**Target2:** The top ring floats above the other.

Review: 11w / 11w; 7w / 7w. Fronted-modifier stacked ring-magnet scene contrasting clicking down against floating above.

### AR01d (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `magnet_pairs_orientation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two magnet pairs sit apart; the green pair faces matching ends and the yellow pair faces opposite ends.

**Context2:** Two magnet pairs sit apart; the yellow pair faces matching ends and the green pair faces opposite ends.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned magnet pair with opposite ends facing.

### AR01e (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `magnet_pairs_orientation_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | force_type=`magnetic` | matched=`AR01d` | parent=`AR01d`)

**Context1:** Two magnet pairs sit apart; the yellow pair faces opposite ends and the green pair faces matching ends.

**Context2:** Two magnet pairs sit apart; the green pair faces opposite ends and the yellow pair faces matching ends.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `AR01d`, preserving every word while naming the queried attracting pair first.

### AR01f (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR01a` | parent=`AR01a`)

**Context1:** Maya moves the unlike ends of two bar magnets near each other.

**Context2:** Maya moves the identical ends of two bar magnets near each other.

**Target1:** The magnets pull together.

**Target2:** The magnets push apart.

Review: 12w / 12w; 4w / 4w. Matched context-wording synonym twin of `AR01a` (`brings ... opposite/matching ... close together` ↔ `moves ... unlike/identical ... near each other`), holding targets fixed.

### AR01g (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR01a` | parent=`AR01a`)

**Context1:** Maya brings the opposite ends of two bar magnets close together.

**Context2:** Maya brings the matching ends of two bar magnets close together.

**Target1:** The two magnets attract each other.

**Target2:** The two magnets repel each other.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `AR01a`, pairing everyday `pull together`/`push apart` phrasing with explicit `attract`/`repel` phrasing.

### AR01h (skill=`magnetic_orientation_and_alignment` | sub=`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR01a` | parent=`AR01a`)

**Context1:** Maya brings the opposite ends of two bar magnets close together.

**Context2:** Maya brings the matching ends of two bar magnets close together.

**Target1:** The magnets do not push apart.

**Target2:** The magnets do not pull together.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `AR01a`, holding contexts fixed with zero negation in the contexts.

### AR02a (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_turn_around` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Two disc magnets push each other apart. Nora turns one magnet around.

**Context2:** Two disc magnets pull each other together. Nora turns one magnet around.

**Target1:** The magnets now pull together.

**Target2:** The magnets now push apart.

Review: 12w / 12w; 5w / 5w. Two-sentence single-flip lexical baseline with inverted context-target verbs defeating lexical echo; active-voice parent for `AR02e`.

### AR02b (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `hanging_magnet_nearby_alignment` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/7 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** A hanging magnet faces a nearby magnet with matching ends.

**Context2:** A hanging magnet faces a nearby magnet with opposite ends.

**Target1:** The hanging magnet initially swings away from it.

**Target2:** The hanging magnet initially swings toward it.

Review: 10w / 10w; 8w / 7w. Compare the initial swing toward or away from the nearby magnet.

### AR02c (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `train_cars_flip_rear` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Two magnetic train cars keep pushing away when lined up. Ana flips the rear car around and realigns them.

**Context2:** Two magnetic train cars snap cleanly together when lined up. Ana flips the rear car around and realigns them.

**Target1:** The train cars now click together.

**Target2:** The train cars now push apart.

Review: 19w / 19w; 6w / 6w. Two-sentence everyday magnetic toy-train flip scene; parent for past-tense `AR02h`.

### AR02d (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_wall_flip_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two disc magnets push away from a wall magnet; Sam flips the white and keeps the black steady.

**Context2:** Two disc magnets push away from a wall magnet; Sam flips the black and keeps the white steady.

**Target1:** The white magnet now sticks.

**Target2:** The black magnet now sticks.

Review: 18w / 18w; 5w / 5w. Semicolon exact word-bag swap isolating which repelling disc magnet was flipped to attract.

### AR02e (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_turn_around` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR02a` | parent=`AR02a`)

**Context1:** Two disc magnets push each other apart. One magnet is turned around by Nora.

**Context2:** Two disc magnets pull each other together. One magnet is turned around by Nora.

**Target1:** The magnets now pull together.

**Target2:** The magnets now push apart.

Review: 14w / 14w; 5w / 5w. Matched passive-voice twin of `AR02a`, holding targets fixed.

### AR02f (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `disc_magnets_wall_flip_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR02d` | parent=`AR02d`)

**Context1:** Two disc magnets push away from a wall magnet; Sam flips the white and keeps the black steady.

**Context2:** Two disc magnets push away from a wall magnet; Sam flips the black and keeps the white steady.

**Target1:** The black magnet still pushes away.

**Target2:** The white magnet still pushes away.

Review: 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `AR02d`, querying the unflipped magnet that keeps pushing away on identical contexts.

### AR02g (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `hanging_magnet_nearby_alignment` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR02b` | parent=`AR02b`)

**Context1:** A suspended magnet faces a close magnet with identical ends.

**Context2:** A suspended magnet faces a close magnet with different ends.

**Target1:** The hanging magnet initially swings away from it.

**Target2:** The hanging magnet initially swings toward it.

Review: 10w / 10w; 8w / 7w. Matched context-wording synonym twin of `AR02b` (`hanging ... nearby ... matching/opposite` ↔ `suspended ... close ... identical/different`), holding targets fixed.

### AR02h (skill=`magnetic_orientation_and_alignment` | sub=`magnet_flip_and_alignment` | `train_cars_flip_rear` | design=`outcome_flip__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR02c` | parent=`AR02c`)

**Context1:** Two magnetic train cars kept pushing away when lined up. Ana flipped the rear car around and realigned them.

**Context2:** Two magnetic train cars snapped cleanly together when lined up. Ana flipped the rear car around and realigned them.

**Target1:** The train cars then clicked together.

**Target2:** The train cars then pushed apart.

Review: 19w / 19w; 6w / 6w. Matched past-tense twin of `AR02c`.

### AR03a (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `button_magnets_table_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Held close on a table, two loose button magnets snap tightly together.

**Context2:** Held close on a table, two loose button magnets shove straight apart.

**Target1:** The facing ends are opposite.

**Target2:** The facing ends are matching.

Review: 12w / 12w; 5w / 5w. Fronted-modifier reverse orientation diagnostic with zero orientation words in context; paired with explicit `magnetic poles` wording in `AR03h`.

### AR03b (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `train_color_end_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Ben slides a red-and-blue magnet's red end near a stationary toy train's identical front magnet. The train pulls closer.

**Context2:** Ben slides a red-and-blue magnet's red end near a stationary toy train's identical front magnet. The train rolls away.

**Target1:** The train's front end is blue.

**Target2:** The train's front end is red.

Review: 19w / 19w; 6w / 6w. Two-sentence reverse color-coded orientation diagnostic inferring the toy train's facing end from pulling closer vs. rolling away.

### AR03c (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `ring_magnets_pencil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Stacked on a pencil, a ring magnet floats above another ring magnet.

**Context2:** Stacked on a pencil, a ring magnet drops onto another ring magnet.

**Target1:** The facing sides are matching.

**Target2:** The facing sides are opposite.

Review: 12w / 12w; 5w / 5w. Fronted-modifier reverse ring-magnet diagnostic inferring matching vs. opposite facing sides from hovering vs. dropping; parent for `AR03i`.

### AR03d (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `hanging_wand_shelf_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** A hanging magnetic wand initially swings toward a button magnet on the shelf.

**Context2:** A hanging magnetic wand initially swings away from a button magnet on the shelf.

**Target1:** Opposite ends face each other.

**Target2:** Matching ends face each other.

Review: 13w / 14w; 5w / 5w. Infer the facing poles from the initial direction of the swing.

### AR03e (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two magnetic blocks near a wall clasp: the tan snaps in, the gray pushes back.

**Context2:** Two magnetic blocks near a wall clasp: the gray snaps in, the tan pushes back.

**Target1:** The tan block faces an opposite end.

**Target2:** The gray block faces an opposite end.

Review: 15w / 15w; 7w / 7w. Exact word-bag colon swap reverse diagnostic inferring which block faces an opposite end from snapping in vs. pushing back.

### AR03f (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | force_type=`magnetic` | matched=`AR03e` | parent=`AR03e`)

**Context1:** Two magnetic blocks near a wall clasp: the gray pushes back, the tan snaps in.

**Context2:** Two magnetic blocks near a wall clasp: the tan pushes back, the gray snaps in.

**Target1:** The tan block faces an opposite end.

**Target2:** The gray block faces an opposite end.

Review: 15w / 15w; 7w / 7w. Matched clause-order twin of `AR03e`, preserving exact word bag while naming the queried snapping block second.

### AR03g (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:7/7 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR03e` | parent=`AR03e`)

**Context1:** Two magnetic blocks near a wall clasp: the tan snaps in, the gray pushes back.

**Context2:** Two magnetic blocks near a wall clasp: the gray snaps in, the tan pushes back.

**Target1:** The gray block faces a matching end.

**Target2:** The tan block faces a matching end.

Review: 15w / 15w; 7w / 7w. Matched `target_polarity` twin of `AR03e`, querying the repelled block facing a matching end on identical contexts.

### AR03h (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `button_magnets_table_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR03a` | parent=`AR03a`)

**Context1:** Held close on a table, two loose button magnets snap tightly together.

**Context2:** Held close on a table, two loose button magnets shove straight apart.

**Target1:** Opposite magnetic poles face each other.

**Target2:** Like magnetic poles face each other.

Review: 12w / 12w; 6w / 6w. Matched target-synonym twin of `AR03a`, pairing everyday `facing ends` phrasing with explicit `magnetic poles` phrasing.

### AR03i (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `ring_magnets_pencil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR03c` | parent=`AR03c`)

**Context1:** Stacked on a pencil, a ring magnet floats above another ring magnet.

**Context2:** Stacked on a pencil, a ring magnet drops onto another ring magnet.

**Target1:** The facing sides are not opposite.

**Target2:** The facing sides are not matching.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `AR03c`, holding contexts fixed with zero negation in the contexts.

### AR03j (skill=`magnetic_orientation_and_alignment` | sub=`reverse_orientation_inference` | `hanging_wand_shelf_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR03d` | parent=`AR03d`)

**Context1:** A hanging magnetic wand initially swung toward a button magnet on the shelf.

**Context2:** A hanging magnetic wand initially swung away from a button magnet on the shelf.

**Target1:** Opposite ends faced each other.

**Target2:** Matching ends faced each other.

Review: 13w / 14w; 5w / 5w. Matched past-tense twin of `AR03d`.

### AR04a (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloon_wool_wall_cling` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:6/6 | tier=`lexical_baseline` | force_type=`electrostatic`)

**Context1:** After rubbing a balloon on wool, Maya presses it against a wall and lets go.

**Context2:** Holding a fresh neutral balloon, Maya presses it against a wall and lets go.

**Target1:** The balloon clings to the wall.

**Target2:** The balloon drops to the floor.

Review: 15w / 14w; 6w / 6w. Fronted-modifier static-cling lexical baseline contrasting wool-rubbed vs. neutral balloon; active-voice parent for `AR04f`.

### AR04b (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `comb_hair_paper_scraps` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/12, T:8/8 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Leo rubs a plastic comb through dry hair, then holds it over paper scraps.

**Context2:** Leo holds a plastic comb over paper scraps without rubbing it first.

**Target1:** The paper scraps jump up to the comb.

**Target2:** The paper scraps stay flat on the table.

Review: 14w / 12w; 8w / 8w. Everyday comb-and-paper static scene using natural negative phrasing (`without rubbing it first`); parent for past-tense `AR04h`.

### AR04c (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `spoon_wool_paper_confetti` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/15, T:6/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Nora rubs a plastic spoon on wool and holds it over paper confetti.

**Context2:** Nora takes a clean neutral spoon off the counter and holds it over paper confetti.

**Target1:** The confetti jumps onto the spoon.

**Target2:** The confetti stays still below.

Review: 13w / 15w; 6w / 5w. Everyday kitchen static scene contrasting a wool-rubbed spoon against a neutral spoon over paper confetti; parent for `AR04g`.

### AR04d (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloons_rub_neutral_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two balloons sit near paper scraps; Ana rubs the red on wool and leaves the blue neutral.

**Context2:** Two balloons sit near paper scraps; Ana rubs the blue on wool and leaves the red neutral.

**Target1:** The red balloon lifts paper scraps.

**Target2:** The blue balloon lifts paper scraps.

Review: 17w / 17w; 6w / 6w. Semicolon exact word-bag swap isolating which balloon was charged by rubbing on wool.

### AR04e (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloons_rub_neutral_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | force_type=`electrostatic` | matched=`AR04d` | parent=`AR04d`)

**Context1:** Two balloons sit near paper scraps; Ana rubs the red on wool and leaves the blue neutral.

**Context2:** Two balloons sit near paper scraps; Ana rubs the blue on wool and leaves the red neutral.

**Target1:** The blue balloon leaves paper scraps flat.

**Target2:** The red balloon leaves paper scraps flat.

Review: 17w / 17w; 7w / 7w. Matched `target_polarity` twin of `AR04d`, querying the neutral balloon that leaves paper scraps flat on identical contexts.

### AR04f (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `balloon_wool_wall_cling` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/15, T:6/6 | control=`context_voice` | context_voice=`passive` | force_type=`electrostatic` | matched=`AR04a` | parent=`AR04a`)

**Context1:** After being rubbed on wool, a balloon is pressed against a wall and released by Maya.

**Context2:** While completely neutral, a fresh balloon is pressed against a wall and released by Maya.

**Target1:** The balloon clings to the wall.

**Target2:** The balloon drops to the floor.

Review: 16w / 15w; 6w / 6w. Matched passive-voice twin of `AR04a`, holding targets fixed.

### AR04g (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `spoon_wool_paper_confetti` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/15, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`electrostatic` | matched=`AR04c` | parent=`AR04c`)

**Context1:** Nora wipes a plastic spoon briskly on fleece and holds it above paper confetti.

**Context2:** Nora picks a fresh neutral spoon off the table and holds it above paper confetti.

**Target1:** The confetti jumps onto the spoon.

**Target2:** The confetti stays still below.

Review: 14w / 15w; 6w / 5w. Matched context-wording synonym twin of `AR04c` (`rubs ... wool / takes ... clean ... counter ... over` ↔ `wipes ... briskly on fleece / picks ... fresh ... table ... above`), holding targets fixed.

### AR04h (skill=`electrostatic_charge_interactions` | sub=`charging_by_rubbing` | `comb_hair_paper_scraps` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/12, T:8/8 | control=`tense` | tense=`past` | force_type=`electrostatic` | matched=`AR04b` | parent=`AR04b`)

**Context1:** Leo rubbed a plastic comb through dry hair, then held it over paper scraps.

**Context2:** Leo held a plastic comb over paper scraps without rubbing it first.

**Target1:** The paper scraps jumped up to the comb.

**Target2:** The paper scraps stayed flat on the table.

Review: 14w / 12w; 8w / 8w. Matched past-tense twin of `AR04b`.

### AR05a (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:6/7 | tier=`lexical_baseline` | force_type=`electrostatic`)

**Context1:** Two hanging plastic strips carry opposite static charges close together.

**Context2:** Two hanging plastic strips carry matching static charges close together.

**Target1:** The strips swing toward each other.

**Target2:** The strips push away from each other.

Review: 10w / 10w; 6w / 7w. Electrostatic polarity lexical baseline with 1-word contrast (`opposite` ↔ `matching`); parent for `AR05f` and `AR05g`.

### AR05b (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `balloons_positive_vs_negative` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Hanging on strings, a positively charged balloon is released beside a negatively charged balloon.

**Context2:** Hanging on strings, a positively charged balloon is released beside another positively charged balloon.

**Target1:** The two balloons drift together.

**Target2:** The two balloons push apart.

Review: 14w / 14w; 5w / 5w. Fronted-modifier positive/negative charge-sign contrast on hanging balloons.

### AR05c (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `socks_same_vs_opposite_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:7/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Two hanging socks carry the same static charge near each other.

**Context2:** Two hanging socks carry opposite static charges near each other.

**Target1:** The socks push away from each other.

**Target2:** The socks cling tightly together.

Review: 11w / 10w; 7w / 5w. Everyday laundry static-charge contrast testing repulsion for same charge vs. clinging for opposite charges; parent for `AR05h`.

### AR05d (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `balloon_pairs_charge_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two balloon pairs hang apart; the green pair has matching charges and the yellow pair has opposite charges.

**Context2:** Two balloon pairs hang apart; the yellow pair has matching charges and the green pair has opposite charges.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned balloon pair carrying opposite charges.

### AR05e (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `balloon_pairs_charge_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`primary_first` | force_type=`electrostatic` | matched=`AR05d` | parent=`AR05d`)

**Context1:** Two balloon pairs hang apart; the yellow pair has opposite charges and the green pair has matching charges.

**Context2:** Two balloon pairs hang apart; the green pair has opposite charges and the yellow pair has matching charges.

**Target1:** The yellow pair pulls together.

**Target2:** The green pair pulls together.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `AR05d`, preserving every word while naming the queried attracting pair first.

### AR05f (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`electrostatic` | matched=`AR05a` | parent=`AR05a`)

**Context1:** Two suspended plastic strips hold unlike static charges near each other.

**Context2:** Two suspended plastic strips hold identical static charges near each other.

**Target1:** The strips swing toward each other.

**Target2:** The strips push away from each other.

Review: 11w / 11w; 6w / 7w. Matched context-wording synonym twin of `AR05a` (`hanging ... carry opposite/matching ... close together` ↔ `suspended ... hold unlike/identical ... near each other`), holding targets fixed.

### AR05g (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR05a` | parent=`AR05a`)

**Context1:** Two hanging plastic strips carry opposite static charges close together.

**Context2:** Two hanging plastic strips carry matching static charges close together.

**Target1:** The plastic strips attract each other.

**Target2:** The plastic strips repel each other.

Review: 10w / 10w; 6w / 6w. Matched target-synonym twin of `AR05a`, pairing everyday `swing toward`/`push away` phrasing with explicit `attract`/`repel` phrasing.

### AR05h (skill=`electrostatic_charge_interactions` | sub=`like_vs_opposite_charges` | `socks_same_vs_opposite_charge` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`electrostatic` | matched=`AR05c` | parent=`AR05c`)

**Context1:** Two hanging socks carry the same static charge near each other.

**Context2:** Two hanging socks carry opposite static charges near each other.

**Target1:** The socks do not cling together.

**Target2:** The socks do not push apart.

Review: 11w / 10w; 6w / 6w. Matched negated-target twin of `AR05c`, holding contexts fixed with zero negation in the contexts.

### AR06a (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloon_hair_lift_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Held right above dry hair, a rubber balloon makes strands lift straight up.

**Context2:** Held right above dry hair, a rubber balloon leaves every strand lying flat.

**Target1:** The balloon is charged.

**Target2:** The balloon is neutral.

Review: 13w / 13w; 4w / 4w. Fronted-modifier reverse static-charge diagnostic inferring charged vs. neutral balloon directly from hair lifting; parent for `AR06i`.

### AR06b (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_swing_flare_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Two charged balloons released side by side on strings swing closely together.

**Context2:** Two charged balloons released side by side on strings flare wide apart.

**Target1:** The balloons hold opposite charges.

**Target2:** The balloons hold matching charges.

Review: 12w / 12w; 5w / 5w. Both balloons carry charge. Infer whether their charges match from the direction of motion.

### AR06c (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `laundry_sock_shirt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** A wool sock comes out of a laundry basket. It clings tightly to a dry shirt.

**Context2:** A wool sock comes out of a laundry basket. It slides right off a dry shirt.

**Target1:** The clothes carry static charge.

**Target2:** The clothes are electrically neutral.

Review: 16w / 16w; 5w / 5w. Two-sentence everyday laundry static-cling reverse diagnostic; parent for past-tense `AR06j`.

### AR06d (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `brushed_hair_fanning_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Eli brushes his hair on a dry day. The strands fan out and push apart.

**Context2:** Eli brushes his hair on a dry day. The strands lie flat and stay together.

**Target1:** The hair strands hold matching charges.

**Target2:** The hair strands are electrically neutral.

Review: 15w / 15w; 6w / 6w. Two-sentence everyday dry-hair repulsion diagnostic inferring matching static charges from strands fanning apart.

### AR06e (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_wall_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two balloons press against a wall: the white sticks fast, the black falls down.

**Context2:** Two balloons press against a wall: the black sticks fast, the white falls down.

**Target1:** The white balloon carries a static charge.

**Target2:** The black balloon carries a static charge.

Review: 14w / 14w; 7w / 7w. Exact word-bag colon swap reverse diagnostic inferring which balloon is statically charged from clinging to the wall.

### AR06f (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_wall_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | force_type=`electrostatic` | matched=`AR06e` | parent=`AR06e`)

**Context1:** Two balloons press against a wall: the black falls down, the white sticks fast.

**Context2:** Two balloons press against a wall: the white falls down, the black sticks fast.

**Target1:** The white balloon carries a static charge.

**Target2:** The black balloon carries a static charge.

Review: 14w / 14w; 7w / 7w. Matched clause-order twin of `AR06e`, preserving exact word bag while naming the queried clinging balloon second.

### AR06g (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_wall_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_polarity` | target_polarity=`converse` | force_type=`electrostatic` | matched=`AR06e` | parent=`AR06e`)

**Context1:** Two balloons press against a wall: the white sticks fast, the black falls down.

**Context2:** Two balloons press against a wall: the black sticks fast, the white falls down.

**Target1:** The black balloon is electrically neutral.

**Target2:** The white balloon is electrically neutral.

Review: 14w / 14w; 6w / 6w. Matched `target_polarity` twin of `AR06e`, querying the falling neutral balloon on identical contexts.

### AR06h (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloons_swing_flare_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR06b` | parent=`AR06b`)

**Context1:** Two charged balloons released side by side on strings swing closely together.

**Context2:** Two charged balloons released side by side on strings flare wide apart.

**Target1:** Unlike electrical charges sit on the balloons.

**Target2:** Like electrical charges sit on the balloons.

Review: 12w / 12w; 7w / 7w. Matched target-synonym twin of `AR06b`, pairing everyday `opposite`/`matching charges` phrasing with explicit `unlike`/`like electrical charges` phrasing.

### AR06i (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `balloon_hair_lift_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`target_form` | target_form=`negated` | force_type=`electrostatic` | matched=`AR06a` | parent=`AR06a`)

**Context1:** Held right above dry hair, a rubber balloon makes strands lift straight up.

**Context2:** Held right above dry hair, a rubber balloon leaves every strand lying flat.

**Target1:** The balloon is not neutral.

**Target2:** The balloon is not charged.

Review: 13w / 13w; 5w / 5w. Matched negated-target twin of `AR06a`, holding contexts fixed with zero negation in the contexts.

### AR06j (skill=`electrostatic_charge_interactions` | sub=`reverse_charge_inference` | `laundry_sock_shirt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`tense` | tense=`past` | force_type=`electrostatic` | matched=`AR06c` | parent=`AR06c`)

**Context1:** A wool sock came out of a laundry basket. It clung tightly to a dry shirt.

**Context2:** A wool sock came out of a laundry basket. It slid right off a dry shirt.

**Target1:** The clothes carried static charge.

**Target2:** The clothes were electrically neutral.

Review: 16w / 16w; 5w / 5w. Matched past-tense twin of `AR06c`.

### AR07a (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Maya sets a bar magnet close to a loose steel paper clip.

**Context2:** Maya sets a bar magnet far from a loose steel paper clip.

**Target1:** The paper clip snaps over.

**Target2:** The paper clip stays still.

Review: 12w / 12w; 5w / 5w. Plain everyday lexical baseline with 2-word distance swap (`close to` ↔ `far from`) and minimal object-first targets; parent for `AR07f`, `AR07g`, and `AR07h`.

### AR07b (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `comb_hair_paper_scraps_distance` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** After rubbing a plastic comb through dry hair, Leo keeps it close to tiny paper scraps.

**Context2:** After rubbing a plastic comb through dry hair, Leo keeps it far from tiny paper scraps.

**Target1:** The paper scraps jump up.

**Target2:** The paper scraps stay flat.

Review: 16w / 16w; 5w / 5w. Fronted-modifier electrostatic distance-falloff baseline with classic comb-and-paper-scraps scene and minimal 5-word targets.

### AR07c (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `repelling_magnets_distance` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Facing with matching ends on a table, two bar magnets sit close together.

**Context2:** Facing with matching ends on a table, two bar magnets sit far apart.

**Target1:** The magnets shove apart.

**Target2:** The magnets stay still.

Review: 13w / 13w; 4w / 4w. Fronted-modifier repulsion distance-falloff scene contrasting strong pushing at short range against stillness when far apart.

### AR07d (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `balloons_scraps_distance_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two equally charged balloons hang over paper scraps; the green hangs far away and the yellow hangs close by.

**Context2:** Two equally charged balloons hang over paper scraps; the yellow hangs far away and the green hangs close by.

**Target1:** The yellow balloon lifts paper scraps.

**Target2:** The green balloon lifts paper scraps.

Review: 19w / 19w; 6w / 6w. Semicolon exact word-bag swap querying the second-mentioned charged balloon hanging close to paper scraps.

### AR07e (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `balloons_scraps_distance_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`primary_first` | force_type=`electrostatic` | matched=`AR07d` | parent=`AR07d`)

**Context1:** Two equally charged balloons hang over paper scraps; the yellow hangs close by and the green hangs far away.

**Context2:** Two equally charged balloons hang over paper scraps; the green hangs close by and the yellow hangs far away.

**Target1:** The yellow balloon lifts paper scraps.

**Target2:** The green balloon lifts paper scraps.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `AR07d`, preserving every word while naming the queried close balloon first.

### AR07f (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR07a` | parent=`AR07a`)

**Context1:** Maya places a bar magnet right beside a loose steel paper clip.

**Context2:** Maya places a bar magnet well away from a loose steel paper clip.

**Target1:** The paper clip snaps over.

**Target2:** The paper clip stays still.

Review: 12w / 13w; 5w / 5w. Matched context-wording synonym twin of `AR07a` (`sets ... close to/far from` ↔ `places ... right beside/well away from`), holding targets fixed.

### AR07g (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR07a` | parent=`AR07a`)

**Context1:** Maya sets a bar magnet close to a loose steel paper clip.

**Context2:** Maya sets a bar magnet far from a loose steel paper clip.

**Target1:** The magnetic attraction on the clip is strong.

**Target2:** The magnetic attraction on the clip is weak.

Review: 12w / 12w; 8w / 8w. Matched target-synonym twin of `AR07a`, pairing everyday `snaps over`/`stays still` phrasing with explicit `magnetic attraction` strength phrasing.

### AR07h (skill=`distance_and_barriers` | sub=`distance_strength_falloff` | `magnet_clip_close_vs_far` | design=`distance_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR07a` | parent=`AR07a`)

**Context1:** Maya sets a bar magnet close to a loose steel paper clip.

**Context2:** Maya sets a bar magnet far from a loose steel paper clip.

**Target1:** The paper clip does not stay still.

**Target2:** The paper clip does not snap over.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `AR07a`, holding contexts fixed with zero negation in the contexts.

### AR08a (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `clip_paper_vs_thick_books` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** A steel clip rests on a thin sheet of paper. Nora begins sliding a magnet underneath.

**Context2:** A steel clip rests on a thick stack of books. Nora begins sliding a magnet underneath.

**Target1:** The steel clip slides along.

**Target2:** The steel clip stays still.

Review: 16w / 16w; 5w / 5w. Two-sentence thin-paper vs. thick-books barrier baseline with active `begins sliding` phrasing and minimal targets; active-voice parent for `AR08e`.

### AR08b (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `nail_glass_pane_vs_wood_block` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** A hanging steel nail faces a magnet across a thin glass pane.

**Context2:** A hanging steel nail faces a magnet across a thick wooden block.

**Target1:** The nail swings closer.

**Target2:** The nail hangs still.

Review: 12w / 12w; 4w / 4w. Minimal thin-glass vs. thick-wood barrier contrast avoiding weight and surface-friction confounds; parent for `AR08g`.

### AR08c (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `balloon_plastic_cup_vs_wood_box` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Without touching the paper scraps inside, Ana presses a charged balloon to a thin plastic cup.

**Context2:** Without touching the paper scraps inside, Ana presses a charged balloon to a thick wooden box.

**Target1:** The paper scraps jump inside.

**Target2:** The paper scraps stay still.

Review: 16w / 16w; 5w / 5w. Electrostatic thin-insulator vs. thick-box barrier scene using symmetric negative phrasing (`Without touching`); parent for past-tense `AR08h`.

### AR08d (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `boards_clips_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Identical magnets sweep under two boards topped with steel clips; the white is thin and the black is thick.

**Context2:** Identical magnets sweep under two boards topped with steel clips; the black is thin and the white is thick.

**Target1:** The white board's clip slides.

**Target2:** The black board's clip slides.

Review: 19w / 19w; 5w / 5w. Semicolon exact word-bag swap isolating which board is thin enough for the magnet underneath to slide its steel clip; parent for `AR08f`.

### AR08e (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `clip_paper_vs_thick_books` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR08a` | parent=`AR08a`)

**Context1:** A steel clip rests on a thin sheet of paper. A magnet is slid underneath by Nora.

**Context2:** A steel clip rests on a thick stack of books. A magnet is slid underneath by Nora.

**Target1:** The steel clip slides along.

**Target2:** The steel clip stays still.

Review: 17w / 17w; 5w / 5w. Matched passive-voice twin of `AR08a`, holding targets fixed.

### AR08f (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `boards_clips_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR08d` | parent=`AR08d`)

**Context1:** Identical magnets sweep under two boards topped with steel clips; the white is thin and the black is thick.

**Context2:** Identical magnets sweep under two boards topped with steel clips; the black is thin and the white is thick.

**Target1:** The black board's clip stays still.

**Target2:** The white board's clip stays still.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `AR08d`, querying the thick-board clip that stays still on identical contexts.

### AR08g (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `nail_glass_pane_vs_wood_block` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR08b` | parent=`AR08b`)

**Context1:** A suspended steel nail sits opposite a magnet across a slim glass sheet.

**Context2:** A suspended steel nail sits opposite a magnet across a bulky wooden slab.

**Target1:** The nail swings closer.

**Target2:** The nail hangs still.

Review: 13w / 13w; 4w / 4w. Matched context-wording synonym twin of `AR08b` (`hanging ... faces ... thin glass pane/thick wooden block` ↔ `suspended ... sits opposite ... slim glass sheet/bulky wooden slab`), holding targets fixed.

### AR08h (skill=`distance_and_barriers` | sub=`action_through_thin_barriers` | `balloon_plastic_cup_vs_wood_box` | design=`barrier_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | control=`tense` | tense=`past` | force_type=`electrostatic` | matched=`AR08c` | parent=`AR08c`)

**Context1:** Without touching the paper scraps inside, Ana pressed a charged balloon to a thin plastic cup.

**Context2:** Without touching the paper scraps inside, Ana pressed a charged balloon to a thick wooden box.

**Target1:** The paper scraps jumped inside.

**Target2:** The paper scraps stayed still.

Review: 16w / 16w; 5w / 5w. Matched past-tense twin of `AR08c`.

### AR09a (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `clip_board_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** As Sam slides a magnet under a wooden board, a steel clip on top glides along.

**Context2:** As Sam slides a magnet under a wooden board, a steel clip on top stays still.

**Target1:** The wooden board is thin.

**Target2:** The wooden board is thick.

Review: 16w / 16w; 5w / 5w. Single-sentence comma-clause reverse barrier-thickness diagnostic holding material fixed with zero thickness or distance cues in the context; parent for `AR09i`.

### AR09b (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `balloon_hair_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`simple_baseline` | force_type=`electrostatic`)

**Context1:** Ben lifts a freshly charged balloon above dry hair, and the strands rise up.

**Context2:** Ben lifts a freshly charged balloon above dry hair, and the strands stay flat.

**Target1:** The balloon is close to the hair.

**Target2:** The balloon is far from the hair.

Review: 14w / 14w; 7w / 7w. Reverse electrostatic proximity diagnostic using `lifts`; specifying `freshly charged` isolates distance rather than charge state, with zero distance cues in the context; paired with explicit `electrostatic range` wording in `AR09h`.

### AR09c (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `bar_magnets_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Set on a table with opposite ends facing, two bar magnets snap straight together.

**Context2:** Set on a table with opposite ends facing, two bar magnets stay completely still.

**Target1:** The magnets started close by.

**Target2:** The magnets started far apart.

Review: 14w / 14w; 5w / 5w. Fronted-modifier reverse magnetic-proximity diagnostic; fixing `opposite ends facing` isolates distance rather than orientation, with zero distance cues or `together` echo.

### AR09d (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `divider_nail_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Maya presses a magnet against a plastic divider, and a hanging steel nail behind it swings over.

**Context2:** Maya presses a magnet against a plastic divider, and a hanging steel nail behind it hangs still.

**Target1:** The plastic divider is thin.

**Target2:** The plastic divider is thick.

Review: 17w / 17w; 5w / 5w. Reverse plastic-divider thickness diagnostic using a comma clause and zero thickness cues in context; parent for past-tense `AR09j`.

### AR09e (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | force_type=`electrostatic`)

**Context1:** Two equally charged combs over paper scraps: the tan lifts scraps up, the gray leaves scraps flat.

**Context2:** Two equally charged combs over paper scraps: the gray lifts scraps up, the tan leaves scraps flat.

**Target1:** The tan comb is closer.

**Target2:** The gray comb is closer.

Review: 17w / 17w; 5w / 5w. Exact word-bag colon swap reverse diagnostic inferring which charged comb is closer to the paper scraps; parent for `AR09f` and `AR09g`.

### AR09f (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | force_type=`electrostatic` | matched=`AR09e` | parent=`AR09e`)

**Context1:** Two equally charged combs over paper scraps: the gray leaves scraps flat, the tan lifts scraps up.

**Context2:** Two equally charged combs over paper scraps: the tan leaves scraps flat, the gray lifts scraps up.

**Target1:** The tan comb is closer.

**Target2:** The gray comb is closer.

Review: 17w / 17w; 5w / 5w. Matched clause-order twin of `AR09e`, preserving exact word bag while naming the queried closer comb second.

### AR09g (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | force_type=`electrostatic` | matched=`AR09e` | parent=`AR09e`)

**Context1:** Two equally charged combs over paper scraps: the tan lifts scraps up, the gray leaves scraps flat.

**Context2:** Two equally charged combs over paper scraps: the gray lifts scraps up, the tan leaves scraps flat.

**Target1:** The gray comb is farther.

**Target2:** The tan comb is farther.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of `AR09e`, querying the farther comb that leaves scraps flat on identical contexts.

### AR09h (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `balloon_hair_distance_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR09b` | parent=`AR09b`)

**Context1:** Ben lifts a freshly charged balloon above dry hair, and the strands rise up.

**Context2:** Ben lifts a freshly charged balloon above dry hair, and the strands stay flat.

**Target1:** The balloon sits within electrostatic range.

**Target2:** The balloon sits outside electrostatic range.

Review: 14w / 14w; 6w / 6w. Matched target-synonym twin of `AR09b`, pairing everyday `close to`/`far from` phrasing with explicit `electrostatic range` phrasing.

### AR09i (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `clip_board_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR09a` | parent=`AR09a`)

**Context1:** As Sam slides a magnet under a wooden board, a steel clip on top glides along.

**Context2:** As Sam slides a magnet under a wooden board, a steel clip on top stays still.

**Target1:** The wooden board is not thick.

**Target2:** The wooden board is not thin.

Review: 16w / 16w; 6w / 6w. Matched negated-target twin of `AR09a`, holding contexts fixed with zero negation in the contexts.

### AR09j (skill=`distance_and_barriers` | sub=`reverse_distance_or_barrier_inference` | `divider_nail_thickness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR09d` | parent=`AR09d`)

**Context1:** Maya pressed a magnet against a plastic divider, and a hanging steel nail behind it swung over.

**Context2:** Maya pressed a magnet against a plastic divider, and a hanging steel nail behind it hung still.

**Target1:** The plastic divider was thin.

**Target2:** The plastic divider was thick.

Review: 17w / 17w; 5w / 5w. Matched past-tense twin of `AR09d`.

### AR10a (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:4/4 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** Maya brings a bar magnet close to a small steel clip.

**Context2:** Maya brings a bar magnet close to a small plastic clip.

**Target1:** The clip snaps over.

**Target2:** The clip stays still.

Review: 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word material contrast (`steel` ↔ `plastic`) and shared noun `clip`; active-voice parent for `AR10f` and `AR10h`.

### AR10b (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `wand_iron_nail_vs_wood_stick` | design=`object_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Leo sweeps a wand magnet right over an iron nail on a desk.

**Context2:** Leo sweeps a wand magnet right over a wooden stick on a desk.

**Target1:** The magnet lifts it up.

**Target2:** The magnet leaves it behind.

Review: 13w / 13w; 5w / 5w. Everyday `iron nail` vs. `wooden stick` baseline using neutral pronoun `it` in targets to prevent lexical matching; parent for `AR10g`.

### AR10c (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `marble_steel_vs_glass_deflect` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Eli rolls a steel marble slowly past a strong disc magnet on a table.

**Context2:** Eli rolls a glass marble slowly past a strong disc magnet on a table.

**Target1:** The marble curves toward the magnet.

**Target2:** The marble rolls straight past.

Review: 14w / 14w; 6w / 5w. Rolling-deflection scene contrasting `steel` vs. `glass` marble with shared noun `marble`.

### AR10d (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `buttons_steel_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two buttons rest near a magnet; the green is plastic and the yellow is steel.

**Context2:** Two buttons rest near a magnet; the yellow is plastic and the green is steel.

**Target1:** The yellow button snaps over.

**Target2:** The green button snaps over.

Review: 15w / 15w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned steel button; parent for `AR10e`.

### AR10e (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `buttons_steel_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`primary_first` | force_type=`magnetic` | matched=`AR10d` | parent=`AR10d`)

**Context1:** Two buttons rest near a magnet; the yellow is steel and the green is plastic.

**Context2:** Two buttons rest near a magnet; the green is steel and the yellow is plastic.

**Target1:** The yellow button snaps over.

**Target2:** The green button snaps over.

Review: 15w / 15w; 5w / 5w. Strict mention-order twin of `AR10d`, preserving every word while naming the queried steel button first.

### AR10f (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR10a` | parent=`AR10a`)

**Context1:** A bar magnet is brought close to a small steel clip by Maya.

**Context2:** A bar magnet is brought close to a small plastic clip by Maya.

**Target1:** The clip snaps over.

**Target2:** The clip stays still.

Review: 13w / 13w; 4w / 4w. Matched passive-voice twin of `AR10a`, holding targets fixed.

### AR10g (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `wand_iron_nail_vs_wood_stick` | design=`object_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR10b` | parent=`AR10b`)

**Context1:** Leo glides a wand magnet directly above an iron nail on a table.

**Context2:** Leo glides a wand magnet directly above a wooden stick on a table.

**Target1:** The magnet lifts it up.

**Target2:** The magnet leaves it behind.

Review: 13w / 13w; 5w / 5w. Matched context-wording synonym twin of `AR10b` (`sweeps ... right over ... desk` ↔ `glides ... directly above ... table`), holding targets fixed.

### AR10h (skill=`magnetic_response_and_reciprocity` | sub=`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR10a` | parent=`AR10a`)

**Context1:** Maya brings a bar magnet close to a small steel clip.

**Context2:** Maya brings a bar magnet close to a small plastic clip.

**Target1:** The clip does not stay still.

**Target2:** The clip does not snap over.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `AR10a`, holding contexts fixed with zero negation in the contexts.

### AR11a (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnet_steel_vs_wood_door` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/5 | tier=`lexical_baseline` | force_type=`magnetic`)

**Context1:** A bar magnet hangs on a string right beside a heavy steel door.

**Context2:** A bar magnet hangs on a string right beside a heavy wooden door.

**Target1:** The magnet swings toward the door.

**Target2:** The magnet hangs straight down.

Review: 13w / 13w; 6w / 5w. Everyday fixed-partner reciprocity baseline showing an unmagnetized heavy steel door pulls a free hanging magnet toward it; parent for `AR11e`.

### AR11b (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `boats_magnet_steel_vs_wood_bar` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Two light toy boats float close on calm water; one carries a magnet, the other a steel bar.

**Context2:** Two light toy boats float close on calm water; one carries a magnet, the other a wooden bar.

**Target1:** Both boats move toward each other.

**Target2:** Both boats stay in place.

Review: 18w / 18w; 6w / 5w. Two-body free-floating reciprocity scene showing both the magnet boat and the steel-bar boat move toward each other on calm water.

### AR11c (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/7 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Sitting close on a smooth floor, two light toy cars carry magnets with opposite ends facing.

**Context2:** Sitting close on a smooth floor, two light toy cars carry magnets with matching ends facing.

**Target1:** Both cars roll toward each other.

**Target2:** Both cars roll away from each other.

Review: 16w / 16w; 6w / 7w. Fronted-modifier mutual pull vs. push reciprocity scene on two free toy cars; parent for `AR11g` and past-tense `AR11h`.

### AR11d (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnets_posts_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two magnets hang near heavy posts; the white hangs beside steel and the black hangs beside wood.

**Context2:** Two magnets hang near heavy posts; the black hangs beside steel and the white hangs beside wood.

**Target1:** The white magnet swings over.

**Target2:** The black magnet swings over.

Review: 17w / 17w; 5w / 5w. Semicolon exact word-bag swap isolating which hanging magnet is pulled by a fixed steel post; parent for `AR11f`.

### AR11e (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnet_steel_vs_wood_door` | design=`material_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR11a` | parent=`AR11a`)

**Context1:** A bar magnet dangles from a thread right next to a thick steel door.

**Context2:** A bar magnet dangles from a thread right next to a thick wooden door.

**Target1:** The magnet swings toward the door.

**Target2:** The magnet hangs straight down.

Review: 14w / 14w; 6w / 5w. Matched context-wording synonym twin of `AR11a` (`hangs on a string right beside a heavy` ↔ `dangles from a thread right next to a thick`), holding targets fixed.

### AR11f (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `hanging_magnets_posts_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR11d` | parent=`AR11d`)

**Context1:** Two magnets hang near heavy posts; the white hangs beside steel and the black hangs beside wood.

**Context2:** Two magnets hang near heavy posts; the black hangs beside steel and the white hangs beside wood.

**Target1:** The black magnet hangs still.

**Target2:** The white magnet hangs still.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of `AR11d`, querying the magnet beside wood that hangs still on identical contexts.

### AR11g (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR11c` | parent=`AR11c`)

**Context1:** Sitting close on a smooth floor, two light toy cars carry magnets with opposite ends facing.

**Context2:** Sitting close on a smooth floor, two light toy cars carry magnets with matching ends facing.

**Target1:** Each car pulls equally on the other.

**Target2:** Each car pushes equally on the other.

Review: 16w / 16w; 7w / 7w. Matched target-synonym twin of `AR11c`, pairing everyday two-car motion with explicit equal-reciprocity force phrasing.

### AR11h (skill=`magnetic_response_and_reciprocity` | sub=`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | design=`orientation_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:6/7 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR11c` | parent=`AR11c`)

**Context1:** Sitting close on a smooth floor, two light toy cars carried magnets with opposite ends facing.

**Context2:** Sitting close on a smooth floor, two light toy cars carried magnets with matching ends facing.

**Target1:** Both cars rolled toward each other.

**Target2:** Both cars rolled away from each other.

Review: 16w / 16w; 6w / 7w. Matched past-tense twin of `AR11c`.

### AR12a (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `button_magnet_response_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** As Nora lowers a wand magnet near a small button, the button snaps onto it.

**Context2:** As Nora lowers a wand magnet near a small button, the button stays completely still.

**Target1:** The button is magnetic.

**Target2:** The button is non-magnetic.

Review: 15w / 15w; 4w / 4w. Comma-clause reverse response diagnostic with zero material cues in context; paired with `affected`/`unaffected` wording in `AR12h`.

### AR12b (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `hanging_magnet_door_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Hanging on a string beside a painted door, a bar magnet swings straight into it.

**Context2:** Hanging on a string beside a painted door, a bar magnet hangs completely still.

**Target1:** The painted door is steel.

**Target2:** The painted door is wood.

Review: 15w / 14w; 5w / 5w. Fronted-modifier reverse reciprocity diagnostic inferring a fixed painted door's material from a free hanging magnet's motion; parent for `AR12i`.

### AR12c (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_marble_deflect_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:16/16, T:4/4 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** Rolling slowly past a strong disc magnet on a desk, a painted marble curves sharply inward.

**Context2:** Rolling slowly past a strong disc magnet on a desk, a painted marble rolls straight ahead.

**Target1:** The marble is steel.

**Target2:** The marble is glass.

Review: 16w / 16w; 4w / 4w. Reverse rolling-deflection diagnostic inferring `steel` vs. `glass` from curving inward vs. rolling straight ahead, with zero material cues in context.

### AR12d (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `boats_wrapped_block_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/16, T:5/5 | tier=`simple_baseline` | force_type=`magnetic`)

**Context1:** On calm water, a magnet boat and a boat carrying a wrapped block start drifting toward each other.

**Context2:** On calm water, a magnet boat and a boat carrying a wrapped block stay completely still.

**Target1:** The wrapped block is iron.

**Target2:** The wrapped block is wood.

Review: 18w / 16w; 5w / 5w. Two-boat reverse reciprocity diagnostic inferring `iron` vs. `wood` from mutual inward drifting vs. staying still; parent for past-tense `AR12j`.

### AR12e (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`binding_control` | force_type=`magnetic`)

**Context1:** Two painted pegs near a magnet: the tan snaps over, the gray stays still.

**Context2:** Two painted pegs near a magnet: the gray snaps over, the tan stays still.

**Target1:** The tan peg is steel.

**Target2:** The gray peg is steel.

Review: 14w / 14w; 5w / 5w. Exact word-bag colon swap reverse diagnostic inferring which painted peg is steel; parent for `AR12f` and `AR12g`.

### AR12f (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`clause_order` | clause_order=`secondary_first` | force_type=`magnetic` | matched=`AR12e` | parent=`AR12e`)

**Context1:** Two painted pegs near a magnet: the gray stays still, the tan snaps over.

**Context2:** Two painted pegs near a magnet: the tan stays still, the gray snaps over.

**Target1:** The tan peg is steel.

**Target2:** The gray peg is steel.

Review: 14w / 14w; 5w / 5w. Matched clause-order twin of `AR12e`, preserving exact word bag while naming the queried snapping peg second.

### AR12g (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`target_polarity` | target_polarity=`converse` | force_type=`magnetic` | matched=`AR12e` | parent=`AR12e`)

**Context1:** Two painted pegs near a magnet: the tan snaps over, the gray stays still.

**Context2:** Two painted pegs near a magnet: the gray snaps over, the tan stays still.

**Target1:** The gray peg is plastic.

**Target2:** The tan peg is plastic.

Review: 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `AR12e`, querying the unmoved plastic peg on identical contexts.

### AR12h (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `button_magnet_response_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR12a` | parent=`AR12a`)

**Context1:** As Nora lowers a wand magnet near a small button, the button snaps onto it.

**Context2:** As Nora lowers a wand magnet near a small button, the button stays completely still.

**Target1:** The button is affected by magnets.

**Target2:** The button is unaffected by magnets.

Review: 15w / 15w; 6w / 6w. Matched target-synonym twin of `AR12a`, pairing `magnetic`/`non-magnetic` with `affected`/`unaffected by magnets` phrasing.

### AR12i (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `hanging_magnet_door_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:6/6 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR12b` | parent=`AR12b`)

**Context1:** Hanging on a string beside a painted door, a bar magnet swings straight into it.

**Context2:** Hanging on a string beside a painted door, a bar magnet hangs completely still.

**Target1:** The painted door is not wood.

**Target2:** The painted door is not steel.

Review: 15w / 14w; 6w / 6w. Matched negated-target twin of `AR12b`, holding contexts fixed with zero negation in the contexts.

### AR12j (skill=`magnetic_response_and_reciprocity` | sub=`reverse_response_or_reciprocity_inference` | `boats_wrapped_block_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:18/16, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR12d` | parent=`AR12d`)

**Context1:** On calm water, a magnet boat and a boat carrying a wrapped block started drifting toward each other.

**Context2:** On calm water, a magnet boat and a boat carrying a wrapped block stayed completely still.

**Target1:** The wrapped block was iron.

**Target2:** The wrapped block was wood.

Review: 18w / 16w; 5w / 5w. Matched past-tense twin of `AR12d`.

### AR13a (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`AR13b`)

**Context1:** Near a magnet's south pole, the green bar's north pole faces it and the yellow bar is wood.

**Context2:** Near a magnet's south pole, the yellow bar's north pole faces it and the green bar is wood.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Aligned-cue baseline paired with `AR13b` on identical targets where the `pole` cue aligns with pulling closer; 2×2 grid cell (aligned, pulling bar first).

### AR13b (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`AR13a`)

**Context1:** Near a magnet's south pole, the green bar is steel and the yellow bar's south pole faces it.

**Context2:** Near a magnet's south pole, the yellow bar is steel and the green bar's south pole faces it.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Conflicting-cue twin of `AR13a` on identical targets; plain steel pulls closer while the same-pole magnet pushes away; 2×2 grid cell (conflicting, pulling bar first).

### AR13c (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:3/3 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** Beside a magnet's north pole, Maya places a loose steel block.

**Context2:** Beside a magnet's north pole, Maya places another magnet, north pole first.

**Target1:** It pulls closer.

**Target2:** It pushes away.

Review: 11w / 12w; 3w / 3w. Two-object conflicting dissociation contrasting plain steel against a second magnet presented north pole first; parent for `AR13h` and `AR13i`.

### AR13d (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `pencil_ring_steel_vs_north_down` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/18, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** A ring magnet sits north pole up on a pencil. Leo drops a steel ring down.

**Context2:** A ring magnet sits north pole up on a pencil. Leo drops a ring magnet north pole down.

**Target1:** The top ring clicks down.

**Target2:** The top ring floats above.

Review: 16w / 18w; 5w / 5w. Two-object ring-magnet dissociation contrasting a steel ring dropping flat against a north-pole-down ring magnet hovering above; parent for past-tense `AR13j`.

### AR13e (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`AR13a, AR13f` | parent=`AR13a`)

**Context1:** Near a magnet's south pole, the yellow bar is wood and the green bar's north pole faces it.

**Context2:** Near a magnet's south pole, the green bar is wood and the yellow bar's north pole faces it.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of aligned `AR13a`, preserving every word while naming the queried pulling bar second; 2×2 grid cell (aligned, pulling bar second).

### AR13f (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`AR13b, AR13e` | parent=`AR13b`)

**Context1:** Near a magnet's south pole, the yellow bar's south pole faces it and the green bar is steel.

**Context2:** Near a magnet's south pole, the green bar's south pole faces it and the yellow bar is steel.

**Target1:** The green bar moves toward the magnet.

**Target2:** The yellow bar moves toward the magnet.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of conflicting `AR13b`, preserving every word while naming the queried steel bar second; 2×2 grid cell (conflicting, pulling bar second).

### AR13g (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | force_type=`magnetic` | matched=`AR13b` | parent=`AR13b`)

**Context1:** Near a magnet's south pole, the green bar is steel and the yellow bar's south pole faces it.

**Context2:** Near a magnet's south pole, the yellow bar is steel and the green bar's south pole faces it.

**Target1:** The yellow bar pushes away.

**Target2:** The green bar pushes away.

Review: 18w / 18w; 5w / 5w. Matched `target_polarity` twin of conflicting `AR13b`, querying the repelled same-pole bar on identical contexts.

### AR13h (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`target_form` | target_form=`negated` | force_type=`magnetic` | matched=`AR13c` | parent=`AR13c`)

**Context1:** Beside a magnet's north pole, Maya places a loose steel block.

**Context2:** Beside a magnet's north pole, Maya places another magnet, north pole first.

**Target1:** It does not push away.

**Target2:** It does not pull closer.

Review: 11w / 12w; 5w / 5w. Matched negated-target twin of `AR13c`, holding contexts fixed with zero negation in the contexts.

### AR13i (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | force_type=`magnetic` | matched=`AR13c` | parent=`AR13c`)

**Context1:** Beside a magnet's north pole, Maya places a loose steel block.

**Context2:** Beside a magnet's north pole, Maya places another magnet, north pole first.

**Target1:** Magnetic attraction pulls it in.

**Target2:** Magnetic repulsion pushes it away.

Review: 11w / 12w; 5w / 5w. Matched target-synonym twin of `AR13c`, pairing everyday `pulls closer`/`pushes away` with explicit `magnetic attraction`/`repulsion` phrasing.

### AR13j (skill=`attraction_repulsion_dissociation` | sub=`steel_vs_same_pole_magnet` | `pencil_ring_steel_vs_north_down` | design=`partner_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:16/18, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR13d` | parent=`AR13d`)

**Context1:** A ring magnet sat north pole up on a pencil. Leo dropped a steel ring down.

**Context2:** A ring magnet sat north pole up on a pencil. Leo dropped a ring magnet north pole down.

**Target1:** The top ring clicked down.

**Target2:** The top ring floated above.

Review: 16w / 18w; 5w / 5w. Matched past-tense twin of `AR13d`.

### AR14a (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_single_flip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR14` | row_factor=`aligned` | column_factor=`correct_first` | matched=`AR14b`)

**Context1:** Two magnet pairs push apart; Sam flips one tan magnet around and leaves the gray pair steady.

**Context2:** Two magnet pairs push apart; Sam flips one gray magnet around and leaves the tan pair steady.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Aligned-cue baseline paired with `AR14b` on identical targets where flipping one magnet reverses pushing into pulling.

### AR14b (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR14` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`AR14a`)

**Context1:** Two magnet pairs pull together; Sam flips both tan magnets around and flips one gray magnet around.

**Context2:** Two magnet pairs pull together; Sam flips both gray magnets around and flips one tan magnet around.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Conflicting-cue twin of `AR14a` on identical targets; flipping both magnets preserves pulling while flipping one reverses it; parent for `AR14f`.

### AR14c (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** Two bar magnets pull together. Sam flips one magnet around.

**Context2:** Two bar magnets pull together. Sam flips both magnets around.

**Target1:** The magnets push apart.

**Target2:** The magnets pull together.

Review: 10w / 10w; 4w / 4w. Two-object single-vs-double-flip dissociation starting from attraction; active-voice parent for `AR14e` and `AR14g`.

### AR14d (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `train_cars_push_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`magnetic`)

**Context1:** Two magnetic train cars push apart. Ana flips one car around and realigns them.

**Context2:** Two magnetic train cars push apart. Ana flips both cars around and realigns them.

**Target1:** The train cars click together.

**Target2:** The train cars push apart.

Review: 14w / 14w; 5w / 5w. Two-object single-vs-double-flip dissociation starting from repulsion; parent for past-tense `AR14h`.

### AR14e (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`context_voice` | context_voice=`passive` | force_type=`magnetic` | matched=`AR14c` | parent=`AR14c`)

**Context1:** Two bar magnets pull together. One magnet is flipped around by Sam.

**Context2:** Two bar magnets pull together. Both magnets are flipped around by Sam.

**Target1:** The magnets push apart.

**Target2:** The magnets pull together.

Review: 12w / 12w; 4w / 4w. Matched passive-voice twin of `AR14c`, holding targets fixed.

### AR14f (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | force_type=`magnetic` | matched=`AR14b` | parent=`AR14b`)

**Context1:** Two magnet pairs pull together; Sam flips both tan magnets around and flips one gray magnet around.

**Context2:** Two magnet pairs pull together; Sam flips both gray magnets around and flips one tan magnet around.

**Target1:** The gray pair pushes apart.

**Target2:** The tan pair pushes apart.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `AR14b`, querying the single-flipped pair that now pushes apart on identical contexts.

### AR14g (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/12, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`magnetic` | matched=`AR14c` | parent=`AR14c`)

**Context1:** Two bar magnets snap together. Sam turns one magnet end for end.

**Context2:** Two bar magnets snap together. Sam turns both magnets end for end.

**Target1:** The magnets push apart.

**Target2:** The magnets pull together.

Review: 12w / 12w; 4w / 4w. Matched context-wording synonym twin of `AR14c` (`pull ... flips ... around` ↔ `snap ... turns ... end for end`), holding targets fixed.

### AR14h (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `train_cars_push_single_vs_double_flip` | design=`flip_count_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | control=`tense` | tense=`past` | force_type=`magnetic` | matched=`AR14d` | parent=`AR14d`)

**Context1:** Two magnetic train cars pushed apart. Ana flipped one car around and realigned them.

**Context2:** Two magnetic train cars pushed apart. Ana flipped both cars around and realigned them.

**Target1:** The train cars clicked together.

**Target2:** The train cars pushed apart.

Review: 14w / 14w; 5w / 5w. Matched past-tense twin of `AR14d`.

### AR14i (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_single_flip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | force_type=`magnetic` | grid=`AR14` | row_factor=`aligned` | column_factor=`correct_second` | matched=`AR14a, AR14j` | parent=`AR14a`)

**Context1:** Two magnet pairs push apart; Sam leaves the gray pair steady and flips one tan magnet around.

**Context2:** Two magnet pairs push apart; Sam leaves the tan pair steady and flips one gray magnet around.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Mention-order counterpart of `AR14a`. Both targets stay fixed.

### AR14j (skill=`attraction_repulsion_dissociation` | sub=`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | force_type=`magnetic` | grid=`AR14` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`AR14b, AR14i` | parent=`AR14b`)

**Context1:** Two magnet pairs pull together; Sam flips one gray magnet around and flips both tan magnets around.

**Context2:** Two magnet pairs pull together; Sam flips one tan magnet around and flips both gray magnets around.

**Target1:** Both magnets in the tan pair pull together.

**Target2:** Both magnets in the gray pair pull together.

Review: 17w / 17w; 8w / 8w. Mention-order counterpart of `AR14b`. Both targets stay fixed.

### AR15a (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_wall_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | cue_alignment=`aligned` | force_type=`electrostatic` | grid=`AR15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`AR15b`)

**Context1:** Two balloons hang near a neutral wall; the red is rubbed on wool and the blue is neutral.

**Context2:** Two balloons hang near a neutral wall; the blue is rubbed on wool and the red is neutral.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `AR15b` on identical targets where the wool-rubbed balloon pulls toward a neutral wall while the neutral balloon stays still.

### AR15b (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_rubbed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | cue_alignment=`conflicting` | force_type=`electrostatic` | grid=`AR15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`AR15a`)

**Context1:** Two balloons hang near a wool-rubbed balloon; the red is neutral and the blue is rubbed on wool.

**Context2:** Two balloons hang near a wool-rubbed balloon; the blue is neutral and the red is rubbed on wool.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Conflicting-cue twin of `AR15a` on identical targets; near a wool-rubbed balloon, the neutral balloon pulls closer by induction while the identically rubbed balloon pushes away.

### AR15c (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloon_neutral_vs_rubbed` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`electrostatic`)

**Context1:** Nora brings a balloon rubbed on wool near a hanging balloon with no charge.

**Context2:** Nora brings a balloon rubbed on wool near another hanging balloon rubbed on wool.

**Target1:** The hanging balloon swings closer.

**Target2:** The hanging balloon pushes away.

Review: 14w / 14w; 5w / 5w. Two-object electrostatic dissociation using natural negative phrasing (`with no charge`) contrasting neutral attraction against like-charge repulsion; parent for `AR15e`.

### AR15d (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:5/5 | tier=`simple_baseline` | cue_alignment=`conflicting` | force_type=`electrostatic`)

**Context1:** Eli lifts a charged plastic strip beside a neutral hanging strip.

**Context2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.

**Target1:** The hanging strip swings inward.

**Target2:** The hanging strip pushes away.

Review: 11w / 11w; 5w / 5w. Two-object plastic-strip dissociation contrasting attraction of a neutral strip against repulsion of a like-charged strip; parent for `AR15f` and `AR15g`.

### AR15e (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloon_neutral_vs_rubbed` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | force_type=`electrostatic` | matched=`AR15c` | parent=`AR15c`)

**Context1:** Nora moves a charged balloon close to an uncharged hanging balloon.

**Context2:** Nora moves a charged balloon close to an identically charged hanging balloon.

**Target1:** The hanging balloon swings closer.

**Target2:** The hanging balloon pushes away.

Review: 11w / 12w; 5w / 5w. Matched context-wording synonym twin of `AR15c` (`brings ... wool-rubbed ... near ... neutral/another wool-rubbed` ↔ `moves ... charged ... close to ... uncharged/identically charged`), holding targets fixed.

### AR15f (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | force_type=`electrostatic` | matched=`AR15d` | parent=`AR15d`)

**Context1:** Eli lifts a charged plastic strip beside a neutral hanging strip.

**Context2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.

**Target1:** The charged strip attracts the hanging strip.

**Target2:** The charged strip repels the hanging strip.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `AR15d`, pairing everyday `swings inward`/`pushes away` with explicit `attracts`/`repels` phrasing.

### AR15g (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | design=`charge_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_form` | target_form=`negated` | force_type=`electrostatic` | matched=`AR15d` | parent=`AR15d`)

**Context1:** Eli lifts a charged plastic strip beside a neutral hanging strip.

**Context2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.

**Target1:** The hanging strip does not push away.

**Target2:** The hanging strip does not swing inward.

Review: 11w / 11w; 7w / 7w. Matched negated-target twin of `AR15d`, holding contexts fixed with zero negation in the contexts.

### AR15h (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_wall_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | force_type=`electrostatic` | grid=`AR15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`AR15a, AR15i` | parent=`AR15a`)

**Context1:** Two balloons hang near a neutral wall; the blue is neutral and the red is rubbed on wool.

**Context2:** Two balloons hang near a neutral wall; the red is neutral and the blue is rubbed on wool.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Mention-order counterpart of `AR15a`. Both targets stay fixed.

### AR15i (skill=`attraction_repulsion_dissociation` | sub=`neutral_attract_vs_like_repel` | `balloons_rubbed_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | force_type=`electrostatic` | grid=`AR15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`AR15b, AR15h` | parent=`AR15b`)

**Context1:** Two balloons hang near a wool-rubbed balloon; the blue is rubbed on wool and the red is neutral.

**Context2:** Two balloons hang near a wool-rubbed balloon; the red is rubbed on wool and the blue is neutral.

**Target1:** The red balloon swings toward it.

**Target2:** The blue balloon swings toward it.

Review: 18w / 18w; 6w / 6w. Mention-order counterpart of `AR15b`. Both targets stay fixed.
