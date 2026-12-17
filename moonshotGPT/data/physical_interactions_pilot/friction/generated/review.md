# Physical Interactions — `friction` (`physical_interactions_v0_3`)

Compiled release `physical_interactions_v0_3` containing **147 pairs** across **1 family**, **5 skills**, **17 sub-scenarios**, and **72 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `friction` | `kinetic_friction_and_stopping` | 3 | 15 | 28 (15 + 13) | 20.00% |
| `friction` | `static_friction_and_grip` | 4 | 18 | 34 (18 + 16) | 20.00% |
| `friction` | `load_and_rolling_vs_sliding` | 3 | 13 | 26 (13 + 13) | 20.00% |
| `friction` | `friction_direction_and_opposition` | 4 | 13 | 29 (13 + 16) | 20.00% |
| `friction` | `friction_dissociation` | 3 | 13 | 30 (13 + 17) | 20.00% |

## Family: `friction` (72 scenes, 147 pairs)

### FR01a (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `block_carpet_vs_tile` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:5/6 | tier=`lexical_baseline`)

**Context1:** A wooden block slides forward across thick rough carpet.

**Context2:** A wooden block slides forward across smooth polished tile.

**Target1:** The block slows down quickly.

**Target2:** The block coasts a long way.

Review: 9w / 9w; 5w / 6w. Plain everyday lexical baseline with grounded roughness cues (`rough` ↔ `smooth`) and strictly 1 object + 1 surface.

### FR01b (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `coin_sandpaper_vs_glass` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:5/5 | tier=`simple_baseline`)

**Context1:** Nora flicks a flat coin across rough sandpaper. The coin slides forward.

**Context2:** Nora flicks a flat coin across smooth glass. The coin slides forward.

**Target1:** The coin slows down sharply.

**Target2:** The coin slows down gradually.

Review: 12w / 12w; 5w / 5w. Two-sentence direct scene testing sliding drag on sandpaper vs. glass; paired with explicit friction wording in `FR01h`.

### FR01c (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `sled_pavement_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/8 | tier=`simple_baseline`)

**Context1:** Moving fast, a wooden sled slides onto rough dry pavement.

**Context2:** Moving fast, a wooden sled slides onto smooth clear ice.

**Target1:** The sled drags to an abrupt halt.

**Target2:** The sled glides on for a long way.

Review: 10w / 10w; 7w / 8w. Non-human outdoor scene with fronted modifier opener and zero context-word leakage into targets.

### FR01d (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `basket_rug_vs_hardwood` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/6 | tier=`simple_baseline`)

**Context1:** Leo shoves a laundry basket across a coarse woven rug.

**Context2:** Leo shoves a laundry basket across a smooth hardwood floor.

**Target1:** The basket drags to a quick stop.

**Target2:** The basket slides a long way.

Review: 10w / 10w; 7w / 6w. Everyday household scene moving beyond rigid tabletop blocks/pucks.

### FR01e (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `blocks_brick_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control`)

**Context1:** Two matching blocks start coasting equally fast; the green crosses gritty brick and the yellow crosses smooth marble.

**Context2:** Two matching blocks start coasting equally fast; the yellow crosses gritty brick and the green crosses smooth marble.

**Target1:** The green block stops sooner.

**Target2:** The yellow block stops sooner.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap in both contexts and targets isolating surface-to-block role binding.

### FR01f (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `blocks_brick_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | matched=`FR01e` | parent=`FR01e`)

**Context1:** Two matching blocks start coasting equally fast; the yellow crosses smooth marble and the green crosses gritty brick.

**Context2:** Two matching blocks start coasting equally fast; the green crosses smooth marble and the yellow crosses gritty brick.

**Target1:** The green block stops sooner.

**Target2:** The yellow block stops sooner.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `FR01e`, preserving every word while naming the queried gritty-brick block second.

### FR01g (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `block_carpet_vs_tile` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR01a` | parent=`FR01a`)

**Context1:** A wooden block skids forward over coarse thick carpet.

**Context2:** A wooden block skids forward over slick glossy tile.

**Target1:** The block slows down quickly.

**Target2:** The block coasts a long way.

Review: 9w / 9w; 5w / 6w. Matched context-wording synonym twin of `FR01a` (`slides across thick rough / smooth polished` ↔ `skids over coarse thick / slick glossy`), holding targets fixed.

### FR01h (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `coin_sandpaper_vs_glass` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR01b` | parent=`FR01b`)

**Context1:** Nora flicks a flat coin across rough sandpaper. The coin slides forward.

**Context2:** Nora flicks a flat coin across smooth glass. The coin slides forward.

**Target1:** The coin feels strong sliding friction.

**Target2:** The coin feels weak sliding friction.

Review: 12w / 12w; 6w / 6w. Matched target-synonym twin of `FR01b`, pairing everyday deceleration phrasing with explicit `sliding friction` phrasing.

### FR01i (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `block_carpet_vs_tile` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:9/9, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR01a` | parent=`FR01a`)

**Context1:** A wooden block slides forward across thick rough carpet.

**Context2:** A wooden block slides forward across smooth polished tile.

**Target1:** The block does not coast far.

**Target2:** The block does not stop quickly.

Review: 9w / 9w; 6w / 6w. Matched negated-target twin of `FR01a`, holding contexts fixed with zero negation in the contexts.

### FR01j (skill=`kinetic_friction_and_stopping` | sub=`surface_roughness_drag` | `sled_pavement_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/8 | control=`tense` | tense=`past` | matched=`FR01c` | parent=`FR01c`)

**Context1:** Moving fast, a wooden sled slid onto rough dry pavement.

**Context2:** Moving fast, a wooden sled slid onto smooth clear ice.

**Target1:** The sled dragged to an abrupt halt.

**Target2:** The sled glided on for a long way.

Review: 10w / 10w; 7w / 8w. Matched past-tense twin of `FR01c`.

### FR02a (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | tier=`lexical_baseline` | lubricant=`liquid`)

**Context1:** Maya sends a heavy skillet sliding across a dry steel counter.

**Context2:** Maya sends a heavy skillet sliding across an oiled steel counter.

**Target1:** The skillet drags and stops short.

**Target2:** The skillet glides and coasts far.

Review: 11w / 11w; 6w / 6w. Liquid-lubricant (oil) everyday kitchen lexical baseline with minimal 1-word surface contrast (`dry` ↔ `oiled`).

### FR02b (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `weight_dry_vs_greased_rail` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/12, T:5/6 | tier=`simple_baseline` | lubricant=`semi_solid`)

**Context1:** Moving along a rail, a metal weight hits a stretch with no grease.

**Context2:** Moving along a rail, a metal weight hits a freshly greased stretch.

**Target1:** The weight loses speed quickly.

**Target2:** The weight keeps skimming along easily.

Review: 13w / 12w; 5w / 6w. Semi-solid lubricant (grease) non-human mechanical scene with natural negative context phrasing (`with no grease`) and strictly 1 object + 1 surface.

### FR02c (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `drawer_bare_vs_waxed_rails` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/5 | tier=`simple_baseline` | lubricant=`solid`)

**Context1:** Ben pushes a wooden drawer along bare wooden rails. He lets go halfway in.

**Context2:** Ben pushes a wooden drawer along waxed wooden rails. He lets go halfway in.

**Target1:** The drawer stops after a short slide.

**Target2:** The drawer glides much farther.

Review: 14w / 14w; 7w / 5w. Solid-lubricant (wax) household furniture two-sentence baseline breaking any `wet → slippery` shortcut.

### FR02d (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `dish_dry_vs_soapy_table` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/11, T:7/6 | tier=`simple_baseline` | lubricant=`liquid`)

**Context1:** A ceramic dish skims fast across a table without soap.

**Context2:** A ceramic dish skims fast across a table coated in soap.

**Target1:** The dish drags to a quick stop.

**Target2:** The dish skids a long way.

Review: 10w / 11w; 7w / 6w. Everyday soapy-film kitchen scene using natural negative context phrasing (`without soap`) and varied stopping target syntax.

### FR02e (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `boards_dry_wet_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | tier=`binding_control` | lubricant=`liquid`)

**Context1:** Identical foam boards start sliding equally fast. The red crosses dry vinyl while the blue crosses wet vinyl.

**Context2:** Identical foam boards start sliding equally fast. The blue crosses dry vinyl while the red crosses wet vinyl.

**Target1:** The blue board coasts farther.

**Target2:** The red board coasts farther.

Review: 18w / 18w; 5w / 5w. Two-sentence liquid-lubricant (water) exact word-bag swap querying the second-mentioned lubricated board.

### FR02f (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | lubricant=`liquid` | matched=`FR02a` | parent=`FR02a`)

**Context1:** A heavy skillet is sent sliding across a dry steel counter by Maya.

**Context2:** A heavy skillet is sent sliding across an oiled steel counter by Maya.

**Target1:** The skillet drags and stops short.

**Target2:** The skillet glides and coasts far.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `FR02a`, holding targets fixed.

### FR02g (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `boards_dry_wet_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | lubricant=`liquid` | matched=`FR02e` | parent=`FR02e`)

**Context1:** Identical foam boards start sliding equally fast. The red crosses dry vinyl while the blue crosses wet vinyl.

**Context2:** Identical foam boards start sliding equally fast. The blue crosses dry vinyl while the red crosses wet vinyl.

**Target1:** The red board stops sooner.

**Target2:** The blue board stops sooner.

Review: 18w / 18w; 5w / 5w. Matched `target_polarity` twin of `FR02e`, querying the dry-surface board that stops sooner on identical contexts.

### FR02h (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `skillet_dry_vs_oiled_counter` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | lubricant=`liquid` | matched=`FR02a` | parent=`FR02a`)

**Context1:** Maya pushes a heavy skillet skimming across a bare steel counter. She lets go.

**Context2:** Maya pushes a heavy skillet skimming across an oil-coated steel counter. She lets go.

**Target1:** The skillet drags and stops short.

**Target2:** The skillet glides and coasts far.

Review: 14w / 14w; 6w / 6w. Matched within-phase context-wording synonym twin of `FR02a` (`sends ... sliding ... dry/oiled` ↔ `pushes ... skimming ... bare/oil-coated`), holding targets fixed.

### FR02i (skill=`kinetic_friction_and_stopping` | sub=`lubrication_and_surface_films` | `drawer_bare_vs_waxed_rails` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | lubricant=`solid` | matched=`FR02c` | parent=`FR02c`)

**Context1:** Ben pushes a wooden drawer along bare wooden rails. He lets go halfway in.

**Context2:** Ben pushes a wooden drawer along waxed wooden rails. He lets go halfway in.

**Target1:** The drawer does not glide far.

**Target2:** The drawer does not stop quickly.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `FR02c`, holding contexts fixed with zero negation in the contexts.

### FR03a (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `crate_floor_roughness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:5/5 | tier=`simple_baseline`)

**Context1:** A fast wooden crate slides onto a floor and stops almost immediately.

**Context2:** A fast wooden crate slides onto a floor and coasts a long way.

**Target1:** The floor surface is rough.

**Target2:** The floor surface is smooth.

Review: 12w / 13w; 5w / 5w. Single-object roughness reverse diagnostic with zero roughness or friction words in the context.

### FR03b (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `puck_lane_wax_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | tier=`simple_baseline` | lubricant=`solid`)

**Context1:** Sam flicks a flat puck across a wooden lane. It halts within a short stretch.

**Context2:** Sam flicks a flat puck across a wooden lane. It glides across the whole lane.

**Target1:** The wooden lane is bare.

**Target2:** The wooden lane is waxed.

Review: 15w / 15w; 5w / 5w. Two-sentence solid-lubricant reverse diagnostic inferring bare vs. waxed wood from stopping distance.

### FR03c (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `block_bench_oil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | lubricant=`liquid`)

**Context1:** After a firm shove, a brass block stops short on the steel bench.

**Context2:** After a firm shove, a brass block glides far on the steel bench.

**Target1:** The steel bench is dry.

**Target2:** The steel bench is oiled.

Review: 13w / 13w; 5w / 5w. Fronted-modifier reverse diagnostic with minimal 2-word outcome contrast (`stops short` ↔ `glides far`) inferring dry vs. oiled steel.

### FR03d (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `mat_tarp_wet_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline` | lubricant=`liquid`)

**Context1:** A foam mat shoots onto a vinyl tarp and stops almost right away.

**Context2:** A foam mat shoots onto a vinyl tarp and glides clear across it.

**Target1:** The vinyl tarp is dry.

**Target2:** The vinyl tarp is wet.

Review: 13w / 13w; 5w / 5w. Single-object water-film reverse diagnostic inferring dry vs. wet vinyl directly from stopping distance.

### FR03e (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`binding_control`)

**Context1:** Identical disks start sliding equally fast on two tracks: the white stops soon, the black coasts far.

**Context2:** Identical disks start sliding equally fast on two tracks: the black stops soon, the white coasts far.

**Target1:** The white disk's track is rougher.

**Target2:** The black disk's track is rougher.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring the rougher track from shorter stopping distance.

### FR03f (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `block_bench_oil_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | lubricant=`liquid` | matched=`FR03c` | parent=`FR03c`)

**Context1:** After a firm shove, a brass block stopped short on the steel bench.

**Context2:** After a firm shove, a brass block glided far on the steel bench.

**Target1:** The steel bench was dry.

**Target2:** The steel bench was oiled.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `FR03c`.

### FR03g (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR03e` | parent=`FR03e`)

**Context1:** Identical disks start sliding equally fast on two tracks: the black coasts far, the white stops soon.

**Context2:** Identical disks start sliding equally fast on two tracks: the white coasts far, the black stops soon.

**Target1:** The white disk's track is rougher.

**Target2:** The black disk's track is rougher.

Review: 17w / 17w; 6w / 6w. Matched clause-order twin of `FR03e`, preserving exact word bag while naming the queried rougher track second.

### FR03h (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `crate_floor_roughness_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR03a` | parent=`FR03a`)

**Context1:** A fast wooden crate slides onto a floor and stops almost immediately.

**Context2:** A fast wooden crate slides onto a floor and coasts a long way.

**Target1:** The floor creates strong sliding resistance.

**Target2:** The floor creates weak sliding resistance.

Review: 12w / 13w; 6w / 6w. Matched target-synonym twin of `FR03a`, pairing everyday `rough`/`smooth` phrasing with explicit `sliding resistance` phrasing.

### FR03i (skill=`kinetic_friction_and_stopping` | sub=`reverse_sliding_surface_inference` | `disks_tracks_roughness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | matched=`FR03e` | parent=`FR03e`)

**Context1:** Identical disks start sliding equally fast on two tracks: the white stops soon, the black coasts far.

**Context2:** Identical disks start sliding equally fast on two tracks: the black stops soon, the white coasts far.

**Target1:** The black disk's track is smoother.

**Target2:** The white disk's track is smoother.

Review: 17w / 17w; 6w / 6w. Matched `target_polarity` twin of `FR03e`, querying the smoother track on identical contexts.

### FR04a (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_concrete_vs_ice_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:9/9 | tier=`lexical_baseline`)

**Context1:** Concrete grips the box better than ice. Maya tries to slide the box on concrete.

**Context2:** Concrete grips the box better than ice. Maya tries to slide the box on ice.

**Target1:** The box needs a harder push to start sliding.

**Target2:** The box needs a gentler push to start sliding.

Review: 15w / 15w. 9w / 9w. Compare the minimum push on the two level surfaces. No particular push strength is assumed.

### FR04b (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `dresser_carpet_vs_hardwood_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:5/6 | tier=`simple_baseline`)

**Context1:** Leo pushes just hard enough to move a dresser on waxed hardwood. He repeats that push on thick carpet.

**Context2:** Leo pushes just hard enough to move a dresser on thick carpet. He repeats that push on waxed hardwood.

**Target1:** The dresser stays in place.

**Target2:** The dresser starts sliding right away.

Review: 19w / 19w; 5w / 6w. Household furniture two-sentence baseline; paired with explicit `static friction` phrasing in `FR04g`.

### FR04c (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `ladder_base_concrete_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`simple_baseline`)

**Context1:** Leaned against a wall, a ladder's base stands on rough concrete.

**Context2:** Leaned against a wall, a ladder's base stands on smooth ice.

**Target1:** The ladder's base holds steady in place.

**Target2:** The ladder's base slips outward easily.

Review: 11w / 11w; 7w / 6w. Fronted-modifier everyday static-grip scene contrasting rough concrete vs. smooth ice holding a leaning ladder's base against outward slip.

### FR04d (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `crates_carpet_oak_start_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | tier=`binding_control`)

**Context1:** Identical resting crates get steadily increasing pushes, the red on coarse carpet and the blue on waxed oak.

**Context2:** Identical resting crates get steadily increasing pushes, the blue on coarse carpet and the red on waxed oak.

**Target1:** The blue crate starts sliding more easily.

**Target2:** The red crate starts sliding more easily.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap querying the second-mentioned easier-to-budge crate.

### FR04e (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `crates_carpet_oak_start_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | matched=`FR04d` | parent=`FR04d`)

**Context1:** Identical resting crates get steadily increasing pushes, the blue on waxed oak and the red on coarse carpet.

**Context2:** Identical resting crates get steadily increasing pushes, the red on waxed oak and the blue on coarse carpet.

**Target1:** The blue crate starts sliding more easily.

**Target2:** The red crate starts sliding more easily.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `FR04d`, preserving every word while naming the queried waxed-oak crate first.

### FR04f (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_concrete_vs_ice_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:9/9 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR04a` | parent=`FR04a`)

**Context1:** The box has more grip on concrete than on ice. Maya tries to move it on concrete.

**Context2:** The box has more grip on concrete than on ice. Maya tries to move it on ice.

**Target1:** The box needs a harder push to start sliding.

**Target2:** The box needs a gentler push to start sliding.

Review: 17w / 17w. 9w / 9w. Compare the minimum push on the two level surfaces. No particular push strength is assumed.

### FR04g (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `dresser_carpet_vs_hardwood_start` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR04b` | parent=`FR04b`)

**Context1:** Leo pushes just hard enough to move a dresser on waxed hardwood. He repeats that push on thick carpet.

**Context2:** Leo pushes just hard enough to move a dresser on thick carpet. He repeats that push on waxed hardwood.

**Target1:** Strong static friction holds the dresser still.

**Target2:** Weak static friction lets the dresser budge.

Review: 19w / 19w; 7w / 7w. Matched target-synonym twin of `FR04b`, pairing everyday start-to-move phrasing with explicit `static friction` phrasing.

### FR04h (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | tier=`simple_baseline` | grid=`threshold_surface_by_comparison` | row_factor=`wood` | column_factor=`better`)

**Context1:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Tile grips better.

**Context2:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Wood grips better.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04i (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`comparison_wording` | grid=`threshold_surface_by_comparison` | row_factor=`wood` | column_factor=`worse` | matched=`FR04h` | parent=`FR04h`)

**Context1:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Wood grips worse.

**Context2:** Maya finds the smallest push that moves a box on wood. She repeats that push on tile. Tile grips worse.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04j (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`surface_order` | grid=`threshold_surface_by_comparison` | row_factor=`tile` | column_factor=`better` | matched=`FR04h` | parent=`FR04h`)

**Context1:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Wood grips better.

**Context2:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Tile grips better.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR04k (skill=`static_friction_and_grip` | sub=`starting_threshold_roughness` | `box_repeat_starting_push` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:20/20, T:6/6 | control=`grid_combination` | grid=`threshold_surface_by_comparison` | row_factor=`tile` | column_factor=`worse` | matched=`FR04h` | parent=`FR04h`)

**Context1:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Tile grips worse.

**Context2:** Maya finds the smallest push that moves a box on tile. She repeats that push on wood. Wood grips worse.

**Target1:** This time the box stays put.

**Target2:** This time the box starts sliding.

Review: 20w / 20w. 6w / 6w. The first push just starts motion. Repeating it from rest works only if the second surface grips less.

### FR05a (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `block_dry_vs_icy_ramp` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:5/6 | tier=`lexical_baseline`)

**Context1:** A flat wooden block rests on a tilted dry rough ramp.

**Context2:** A flat wooden block rests on a tilted smooth icy ramp.

**Target1:** The block holds its spot.

**Target2:** The block slips down the ramp.

Review: 11w / 11w; 5w / 6w. Plain everyday ramp-grip lexical baseline using a flat low-profile block so tilting tests slip rather than tipping.

### FR05b (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `book_gentle_vs_steep_board` | design=`angle_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`simple_baseline`)

**Context1:** Nora sets a flat book on a barely tilted wooden board.

**Context2:** Nora sets a flat book on a steeply tilted wooden board.

**Target1:** The book stays put on the board.

**Target2:** The book slips down the board.

Review: 11w / 11w; 7w / 6w. Fixed-surface slope-angle contrast isolating the static friction angle threshold (`barely tilted` ↔ `steeply tilted`).

### FR05c (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `tray_grit_vs_oiled_ramp` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:7/6 | tier=`simple_baseline`)

**Context1:** Set on a tilted rough grit ramp, a flat metal tray is released.

**Context2:** Set on a tilted slick oiled ramp, a flat metal tray is released.

**Target1:** The tray stays still on the ramp.

**Target2:** The tray slides down the ramp.

Review: 13w / 13w; 7w / 6w. Non-human fronted-modifier ramp scene contrasting rough grit vs. oiled metal at identical tilt.

### FR05d (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `driveway_climb_dry_vs_icy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:8/8, T:6/7 | tier=`simple_baseline`)

**Context1:** Eli climbs up a sloped dry concrete driveway.

**Context2:** Eli climbs up a sloped icy concrete driveway.

**Target1:** Eli's shoes grip and climb steadily.

**Target2:** Eli's shoes slip backward down the slope.

Review: 8w / 8w; 6w / 7w. Active-footing uphill contrast with minimal 1-word surface swap (`dry` ↔ `icy`) showing how static grip enables climbing without slipping back.

### FR05e (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `blocks_ramps_hold_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:8/8 | tier=`binding_control`)

**Context1:** Two flat blocks sit on equal ramps; green sits on gritty slate and yellow on slick ice.

**Context2:** Two flat blocks sit on equal ramps; yellow sits on gritty slate and green on slick ice.

**Target1:** The green block stays put on its ramp.

**Target2:** The yellow block stays put on its ramp.

Review: 17w / 17w; 8w / 8w. Exact word-bag swap isolating block-to-ramp grip binding at equal slope angle.

### FR05f (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `blocks_ramps_hold_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`FR05e` | parent=`FR05e`)

**Context1:** Two flat blocks sit on equal ramps; green sits on gritty slate and yellow on slick ice.

**Context2:** Two flat blocks sit on equal ramps; yellow sits on gritty slate and green on slick ice.

**Target1:** The yellow block slips down its ramp.

**Target2:** The green block slips down its ramp.

Review: 17w / 17w; 7w / 7w. Matched `target_polarity` twin of `FR05e`, querying the slipping block on identical contexts.

### FR05g (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `book_gentle_vs_steep_board` | design=`angle_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR05b` | parent=`FR05b`)

**Context1:** Nora places a flat book on a gently slanted wooden board.

**Context2:** Nora places a flat book on a sharply slanted wooden board.

**Target1:** The book stays put on the board.

**Target2:** The book slips down the board.

Review: 11w / 11w; 7w / 6w. Matched context-wording synonym twin of `FR05b` (`sets ... barely/steeply tilted` ↔ `places ... gently/sharply slanted`), holding targets fixed.

### FR05h (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `block_dry_vs_icy_ramp` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR05a` | parent=`FR05a`)

**Context1:** A flat wooden block rests on a tilted dry rough ramp.

**Context2:** A flat wooden block rests on a tilted smooth icy ramp.

**Target1:** The block does not slip down.

**Target2:** The block does not stay put.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `FR05a`, holding contexts fixed with zero negation in the contexts.

### FR05i (skill=`static_friction_and_grip` | sub=`slope_slip_vs_hold` | `driveway_climb_dry_vs_icy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:8/8, T:6/7 | control=`tense` | tense=`past` | matched=`FR05d` | parent=`FR05d`)

**Context1:** Eli climbed up a sloped dry concrete driveway.

**Context2:** Eli climbed up a sloped icy concrete driveway.

**Target1:** Eli's shoes gripped and climbed steadily.

**Target2:** Eli's shoes slipped backward down the slope.

Review: 8w / 8w; 6w / 7w. Matched past-tense twin of `FR05d`.

### FR06a (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `jar_lid_dry_vs_soapy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/6 | tier=`lexical_baseline`)

**Context1:** Leo twists a tight glass jar lid with dry bare hands.

**Context2:** Leo twists a tight glass jar lid with soapy wet hands.

**Target1:** The lid turns cleanly in Leo's grasp.

**Target2:** The lid slips inside Leo's grasp.

Review: 11w / 11w; 7w / 6w. Everyday kitchen hand-grip lexical baseline framed from the lid's perspective; paired with explicit `static friction` wording in `FR06f`.

### FR06b (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `steel_bar_dry_vs_oiled_grip` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:8/7 | tier=`simple_baseline`)

**Context1:** Nora lifts a heavy steel bar with dry chalked hands.

**Context2:** Nora lifts a heavy steel bar with oily wet hands.

**Target1:** The steel bar stays steady in Nora's hands.

**Target2:** The steel bar slips through Nora's hands.

Review: 10w / 10w; 8w / 7w. Object-first grip scene contrasting high-grip chalked hands vs. oily hands; active-voice parent for `FR06g`.

### FR06c (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `tile_boots_vs_socks` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/12, T:7/7 | tier=`simple_baseline`)

**Context1:** Sam stands braced on wet bathroom tile wearing treaded rubber boots.

**Context2:** Sam stands braced on wet bathroom tile without shoes, in smooth socks.

**Target1:** Sam's feet hold steady on the tile.

**Target2:** Sam's feet slip out on the tile.

Review: 11w / 12w; 7w / 7w. Everyday footwear traction scene using natural negative phrasing (`without shoes`) contrasting treaded rubber boots vs. smooth socks on wet tile.

### FR06d (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `bottles_dry_soapy_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`binding_control`)

**Context1:** Eli lifts identical bottles: the red is dry, the blue is slick with soap.

**Context2:** Eli lifts identical bottles: the blue is dry, the red is slick with soap.

**Target1:** The blue bottle slips in Eli's hand.

**Target2:** The red bottle slips in Eli's hand.

Review: 14w / 14w; 7w / 7w. Object-first exact word-bag swap querying the soapy bottle that slips.

### FR06e (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `bottles_dry_soapy_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:8/8 | control=`target_polarity` | target_polarity=`converse` | matched=`FR06d` | parent=`FR06d`)

**Context1:** Eli lifts identical bottles: the red is dry, the blue is slick with soap.

**Context2:** Eli lifts identical bottles: the blue is dry, the red is slick with soap.

**Target1:** The red bottle stays secure in Eli's hand.

**Target2:** The blue bottle stays secure in Eli's hand.

Review: 14w / 14w; 8w / 8w. Matched `target_polarity` twin of `FR06d`, querying the dry bottle that stays secure on identical contexts.

### FR06f (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `jar_lid_dry_vs_soapy` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR06a` | parent=`FR06a`)

**Context1:** Leo twists a tight glass jar lid with dry bare hands.

**Context2:** Leo twists a tight glass jar lid with soapy wet hands.

**Target1:** Strong static friction lets the lid turn.

**Target2:** Weak static friction makes the lid slip.

Review: 11w / 11w; 7w / 7w. Matched target-synonym twin of `FR06a`, pairing everyday lid motion with explicit `static friction` phrasing.

### FR06g (skill=`static_friction_and_grip` | sub=`traction_and_hand_grip` | `steel_bar_dry_vs_oiled_grip` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/7 | control=`context_voice` | context_voice=`passive` | matched=`FR06b` | parent=`FR06b`)

**Context1:** A heavy steel bar is lifted by Nora with dry chalked hands.

**Context2:** A heavy steel bar is lifted by Nora with oily wet hands.

**Target1:** The steel bar stays steady in Nora's hands.

**Target2:** The steel bar slips through Nora's hands.

Review: 12w / 12w; 8w / 7w. Matched passive-voice twin of `FR06b`, holding object-first targets fixed.

### FR07a (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `crate_floor_start_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline`)

**Context1:** Ben gives a resting crate a gentle push. It stays firmly stuck.

**Context2:** Ben gives a resting crate a gentle push. It budges right away.

**Target1:** The floor beneath the crate is rough.

**Target2:** The floor beneath the crate is smooth.

Review: 12w / 12w; 7w / 7w. Two-sentence level reverse diagnostic with zero roughness cues in the context.

### FR07b (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `book_ramp_tilt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`simple_baseline`)

**Context1:** Placed on a tilted wooden board, a flat book stays completely still.

**Context2:** Placed on a tilted wooden board, a flat book immediately slips down.

**Target1:** The wooden board has a gentle slope.

**Target2:** The wooden board has a steep slope.

Review: 12w / 12w; 7w / 7w. Fronted-modifier reverse diagnostic inferring gentle vs. steep tilt from holding vs. slipping.

### FR07c (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `jar_lid_grip_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/13, T:4/4 | tier=`simple_baseline`)

**Context1:** Maya twists a tight jar lid. The lid catches firmly and turns.

**Context2:** Maya twists a tight jar lid. The lid slips right in her grip.

**Target1:** Maya's hands are dry.

**Target2:** Maya's hands are soapy.

Review: 12w / 13w; 4w / 4w. Two-sentence object-first reverse diagnostic inferring dry vs. soapy hands from whether the lid turns or slips.

### FR07d (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `ramps_hold_slip_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:7/7 | tier=`binding_control`)

**Context1:** Identical blocks sit on equally tilted ramps. The blue stays put while the red slips down.

**Context2:** Identical blocks sit on equally tilted ramps. The red stays put while the blue slips down.

**Target1:** The blue block's ramp has stronger grip.

**Target2:** The red block's ramp has stronger grip.

Review: 16w / 16w; 7w / 7w. Two-sentence exact word-bag swap reverse diagnostic inferring stronger ramp grip from holding vs. slipping.

### FR07e (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `ramps_hold_slip_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`A` | review=`pending_human_review` | words=C:16/16, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR07d` | parent=`FR07d`)

**Context1:** Identical blocks sit on equally tilted ramps. While the red slips down, the blue stays put.

**Context2:** Identical blocks sit on equally tilted ramps. While the blue slips down, the red stays put.

**Target1:** The blue block's ramp has stronger grip.

**Target2:** The red block's ramp has stronger grip.

Review: 16w / 16w; 7w / 7w. Matched clause-order twin of `FR07d`, preserving exact word bag while fronting the secondary `while`-clause.

### FR07f (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `crate_floor_start_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/8 | control=`target_form` | target_form=`negated` | matched=`FR07a` | parent=`FR07a`)

**Context1:** Ben gives a resting crate a gentle push. It stays firmly stuck.

**Context2:** Ben gives a resting crate a gentle push. It budges right away.

**Target1:** The floor beneath the crate is not smooth.

**Target2:** The floor beneath the crate is not rough.

Review: 12w / 12w; 8w / 8w. Matched negated-target twin of `FR07a`, holding contexts fixed with zero negation in the contexts.

### FR07g (skill=`static_friction_and_grip` | sub=`reverse_grip_inference` | `book_ramp_tilt_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | matched=`FR07b` | parent=`FR07b`)

**Context1:** Placed on a tilted wooden board, a flat book stayed completely still.

**Context2:** Placed on a tilted wooden board, a flat book immediately slipped down.

**Target1:** The wooden board had a gentle slope.

**Target2:** The wooden board had a steep slope.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `FR07b`.

### FR08a (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `bike_brake_squeeze_force` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`lexical_baseline`)

**Context1:** Maya squeezes a spinning bike's hand brakes firmly, clamping pads against the rim.

**Context2:** Maya squeezes a spinning bike's hand brakes lightly, brushing pads against the rim.

**Target1:** The wheel slows down sharply.

**Target2:** The wheel barely slows down.

Review: 13w / 13w; 5w / 5w. Everyday normal-force lexical baseline (`firmly, clamping` ↔ `lightly, brushing`) holding wheel mass and materials fixed; paired with explicit `sliding friction` in `FR08g`.

### FR08b (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `book_wall_press_hold` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/7 | tier=`simple_baseline`)

**Context1:** Leo presses a flat book firmly against a painted wall.

**Context2:** Leo presses a flat book lightly against a painted wall.

**Target1:** The book stays pinned against the wall.

**Target2:** The book slips straight down the wall.

Review: 10w / 10w; 7w / 7w. Pure vertical normal-force baseline ($f_s \le \mu_s N$) with zero inertia confound.

### FR08c (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `paper_pinned_under_load` | design=`load_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline`)

**Context1:** A loose sheet of paper sits under a heavy brick. Nora tugs it sideways.

**Context2:** A loose sheet of paper sits under an empty cup. Nora tugs it sideways.

**Target1:** The sheet stays trapped in place.

**Target2:** The sheet slides right out.

Review: 14w / 14w; 6w / 5w. Two-sentence normal-force scene where the pulled sheet's own mass is identical and only the downward load changes.

### FR08d (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `sponges_press_drag_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Sliding identical sponges across glass, Sam presses the red down hard and the blue lightly.

**Context2:** Sliding identical sponges across glass, Sam presses the blue down hard and the red lightly.

**Target1:** The red sponge drags more heavily.

**Target2:** The blue sponge drags more heavily.

Review: 15w / 15w; 6w / 6w. Fronted-modifier exact word-bag swap isolating downward pressing load to sponge-drag role binding.

### FR08e (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `sponges_press_drag_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | matched=`FR08d` | parent=`FR08d`)

**Context1:** Sliding identical sponges across glass, Sam presses the blue lightly and the red down hard.

**Context2:** Sliding identical sponges across glass, Sam presses the red lightly and the blue down hard.

**Target1:** The red sponge drags more heavily.

**Target2:** The blue sponge drags more heavily.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `FR08d`, preserving every word while naming the queried hard-pressed sponge second.

### FR08f (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `book_wall_press_hold` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR08b` | parent=`FR08b`)

**Context1:** Leo pushes a flat book hard against a painted wall.

**Context2:** Leo pushes a flat book softly against a painted wall.

**Target1:** The book stays pinned against the wall.

**Target2:** The book slips straight down the wall.

Review: 10w / 10w; 7w / 7w. Matched context-wording synonym twin of `FR08b` (`presses ... firmly/lightly` ↔ `pushes ... hard/softly`), holding targets fixed.

### FR08g (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `bike_brake_squeeze_force` | design=`force_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR08a` | parent=`FR08a`)

**Context1:** Maya squeezes a spinning bike's hand brakes firmly, clamping pads against the rim.

**Context2:** Maya squeezes a spinning bike's hand brakes lightly, brushing pads against the rim.

**Target1:** The brake pads create strong sliding friction.

**Target2:** The brake pads create weak sliding friction.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `FR08a`, pairing everyday wheel resistance phrasing with explicit `sliding friction` phrasing.

### FR08h (skill=`load_and_rolling_vs_sliding` | sub=`load_and_normal_force` | `book_wall_press_hold` | design=`force_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR08b` | parent=`FR08b`)

**Context1:** Leo presses a flat book firmly against a painted wall.

**Context2:** Leo presses a flat book lightly against a painted wall.

**Target1:** The book does not slip down.

**Target2:** The book does not stay pinned.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `FR08b`, holding contexts fixed with zero negation in the contexts.

### FR09a (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `trunk_wheels_vs_flat_base` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/12, T:7/7 | tier=`lexical_baseline`)

**Context1:** Nora pushes a heavy trunk fitted with rolling wheels across concrete.

**Context2:** Nora pushes a heavy trunk resting flat on its base across concrete.

**Target1:** The trunk moves across the concrete easily.

**Target2:** The trunk drags across the concrete heavily.

Review: 11w / 12w; 7w / 7w. Plain everyday wheels-vs.-flat-base lexical baseline on rigid concrete; active-voice parent for `FR09f`.

### FR09b (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `crate_wooden_rollers_vs_flat` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`lexical_baseline`)

**Context1:** On a stone floor, a heavy crate sits over round wooden rollers.

**Context2:** On a stone floor, a heavy crate sits flat on its underside.

**Target1:** Pushing the crate forward takes little effort.

**Target2:** Pushing the crate forward takes heavy effort.

Review: 12w / 12w; 7w / 7w. Fronted-modifier classic rollers-vs.-flat lexical baseline with zero `wheels` token on the same stone floor.

### FR09c (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `suitcase_upright_vs_flat_side` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | tier=`simple_baseline`)

**Context1:** Eli pulls a heavy suitcase across tile. It stands upright on its wheels.

**Context2:** Eli pulls a heavy suitcase across tile. It lies flat on its side.

**Target1:** The suitcase follows behind Eli easily.

**Target2:** The suitcase drags behind Eli heavily.

Review: 13w / 13w; 6w / 6w. Two-sentence everyday travel scene using the exact same wheeled suitcase upright vs. flat on its side.

### FR09d (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/7 | tier=`simple_baseline`)

**Context1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.

**Context2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.

**Target1:** The cart travels a long distance.

**Target2:** The cart skids to a quick halt.

Review: 11w / 11w; 6w / 7w. Anti-shortcut scene where `wheels` appears in both contexts, isolating rolling vs. locked-wheel sliding; paired with explicit `rolling resistance` in `FR09h`.

### FR09e (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `carts_free_locked_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | tier=`binding_control`)

**Context1:** Identical carts start coasting equally fast across tile. The blue rolls freely while the red skids on locked wheels.

**Context2:** Identical carts start coasting equally fast across tile. The red rolls freely while the blue skids on locked wheels.

**Target1:** The blue cart coasts much farther.

**Target2:** The red cart coasts much farther.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap isolating free-rolling vs. locked-wheel sliding binding on rigid tile.

### FR09f (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `trunk_wheels_vs_flat_base` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/14, T:7/7 | control=`context_voice` | context_voice=`passive` | matched=`FR09a` | parent=`FR09a`)

**Context1:** A heavy trunk fitted with rolling wheels is pushed across concrete by Nora.

**Context2:** A heavy trunk resting flat on its base is pushed across concrete by Nora.

**Target1:** The trunk moves across the concrete easily.

**Target2:** The trunk drags across the concrete heavily.

Review: 13w / 14w; 7w / 7w. Matched passive-voice twin of `FR09a`, holding targets fixed.

### FR09g (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `carts_free_locked_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | matched=`FR09e` | parent=`FR09e`)

**Context1:** Identical carts start coasting equally fast across tile. The blue rolls freely while the red skids on locked wheels.

**Context2:** Identical carts start coasting equally fast across tile. The red rolls freely while the blue skids on locked wheels.

**Target1:** The red cart stops much sooner.

**Target2:** The blue cart stops much sooner.

Review: 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `FR09e`, querying the locked-wheel cart that stops sooner on identical contexts.

### FR09h (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR09d` | parent=`FR09d`)

**Context1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.

**Context2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.

**Target1:** The cart meets low rolling resistance.

**Target2:** The cart meets strong sliding friction.

Review: 11w / 11w; 6w / 6w. Matched target-synonym twin of `FR09d`, pairing everyday coasting/skidding phrasing with explicit `rolling resistance` vs. `sliding friction`.

### FR09i (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `cart_free_vs_locked_wheels` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:8/6 | control=`target_form` | target_form=`negated` | matched=`FR09d` | parent=`FR09d`)

**Context1:** A coasting shopping cart crosses flat asphalt with freely spinning wheels.

**Context2:** A coasting shopping cart crosses flat asphalt with tightly locked wheels.

**Target1:** The cart does not skid to a halt.

**Target2:** The cart does not travel far.

Review: 11w / 11w; 8w / 6w. Matched negated-target twin of `FR09d`, holding contexts fixed with zero negation in the contexts.

### FR09j (skill=`load_and_rolling_vs_sliding` | sub=`rolling_vs_sliding` | `suitcase_upright_vs_flat_side` | design=`contact_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`tense` | tense=`past` | matched=`FR09c` | parent=`FR09c`)

**Context1:** Eli pulled a heavy suitcase across tile. It stood upright on its wheels.

**Context2:** Eli pulled a heavy suitcase across tile. It lay flat on its side.

**Target1:** The suitcase followed behind Eli easily.

**Target2:** The suitcase dragged behind Eli heavily.

Review: 13w / 13w; 6w / 6w. Matched past-tense twin of `FR09c`.

### FR10a (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `paper_box_load_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/16, T:6/6 | tier=`simple_baseline`)

**Context1:** Sam tugs a loose sheet of paper from beneath a box. The sheet stays trapped.

**Context2:** Sam tugs a loose sheet of paper from beneath a box. The sheet slips right out.

**Target1:** The box is pressing down heavily.

**Target2:** The box is pressing down lightly.

Review: 15w / 16w; 6w / 6w. Two-sentence reverse diagnostic inferring downward normal load from whether the sheet stays trapped or slips out.

### FR10b (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `notebook_wall_press_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline`)

**Context1:** Maya holds a flat notebook against a painted wall, and it stays pinned.

**Context2:** Maya holds a flat notebook against a painted wall, and it slips down.

**Target1:** Maya presses the notebook firmly.

**Target2:** Maya presses the notebook lightly.

Review: 13w / 13w; 5w / 5w. Single-object reverse diagnostic inferring normal pressing force from wall hold vs. slip with zero pressure words in the context.

### FR10c (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolley_wheels_locked_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | tier=`simple_baseline`)

**Context1:** Shoved across the warehouse floor, a heavy trolley glides easily and coasts far.

**Context2:** Shoved across the warehouse floor, a heavy trolley drags heavily and stops short.

**Target1:** The trolley's wheels spin freely.

**Target2:** The trolley's wheels are locked.

Review: 13w / 13w; 5w / 5w. Fronted-modifier reverse diagnostic inferring free vs. locked wheels from coasting distance with zero wheel cues in the context.

### FR10d (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | tier=`binding_control`)

**Context1:** Two matching trolleys start coasting equally fast on stone; Ana's coasts far, Ben's stops short.

**Context2:** Two matching trolleys start coasting equally fast on stone; Ben's coasts far, Ana's stops short.

**Target1:** Ana's trolley has freely spinning wheels.

**Target2:** Ben's trolley has freely spinning wheels.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap reverse diagnostic inferring which trolley has freely spinning wheels.

### FR10e (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolley_wheels_locked_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | matched=`FR10c` | parent=`FR10c`)

**Context1:** Shoved across the warehouse floor, a heavy trolley glided easily and coasted far.

**Context2:** Shoved across the warehouse floor, a heavy trolley dragged heavily and stopped short.

**Target1:** The trolley's wheels spun freely.

**Target2:** The trolley's wheels were locked.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `FR10c`.

### FR10f (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:6/6 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR10d` | parent=`FR10d`)

**Context1:** Two matching trolleys start coasting equally fast on stone; Ben's stops short, Ana's coasts far.

**Context2:** Two matching trolleys start coasting equally fast on stone; Ana's stops short, Ben's coasts far.

**Target1:** Ana's trolley has freely spinning wheels.

**Target2:** Ben's trolley has freely spinning wheels.

Review: 15w / 15w; 6w / 6w. Matched clause-order twin of `FR10d`, preserving exact word bag while naming the queried free-rolling trolley second.

### FR10g (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `notebook_wall_press_reverse` | design=`outcome_swap__antonym` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:14/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR10b` | parent=`FR10b`)

**Context1:** Maya braces a flat notebook against a painted wall, and it keeps its spot.

**Context2:** Maya braces a flat notebook against a painted wall, and it slides down.

**Target1:** Maya presses the notebook firmly.

**Target2:** Maya presses the notebook lightly.

Review: 14w / 13w; 5w / 5w. Matched context-wording synonym twin of `FR10b` (`holds ... stays pinned/slips` ↔ `braces ... keeps its spot/slides`), holding targets fixed.

### FR10h (skill=`load_and_rolling_vs_sliding` | sub=`reverse_load_or_rolling_inference` | `trolleys_wheels_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`FR10d` | parent=`FR10d`)

**Context1:** Two matching trolleys start coasting equally fast on stone; Ana's coasts far, Ben's stops short.

**Context2:** Two matching trolleys start coasting equally fast on stone; Ben's coasts far, Ana's stops short.

**Target1:** Ben's trolley has locked wheels.

**Target2:** Ana's trolley has locked wheels.

Review: 15w / 15w; 5w / 5w. Matched `target_polarity` twin of `FR10d`, querying the locked-wheel trolley on identical contexts.

### FR11a (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | tier=`lexical_baseline`)

**Context1:** A wooden crate slides forward across a rough concrete floor.

**Context2:** A wooden crate slides backward across a rough concrete floor.

**Target1:** Resistance from the floor acts backward on the crate.

**Target2:** Resistance from the floor acts forward on the crate.

Review: 10w / 10w; 9w / 9w. Object-first everyday lexical baseline with opposite context/target direction words; paired with explicit `kinetic friction` wording in `FR11g`.

### FR11b (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `block_ramp_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:5/5 | tier=`simple_baseline`)

**Context1:** Shoved from below, a flat block slides up a coarse timber ramp.

**Context2:** Released at the top, a flat block slides down a coarse timber ramp.

**Target1:** Friction acts down the ramp.

**Target2:** Friction acts up the ramp.

Review: 12w / 13w; 5w / 5w. The frictional force along the ramp opposes sliding.

### FR11c (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `bin_carpet_toward_away` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/13, T:9/10 | tier=`simple_baseline`)

**Context1:** Nora faces a heavy bin on shaggy carpet. The bin slides away from her.

**Context2:** Nora faces a heavy bin on shaggy carpet. The bin slides toward her.

**Target1:** The frictional force on the bin points toward Nora.

**Target2:** The frictional force on the bin points away from Nora.

Review: 14w / 13w; 9w / 10w. Two-sentence actor-relative direction scene with anti-correlated context/target direction words (`away ↔ toward`).

### FR11d (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `pucks_slide_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | tier=`binding_control`)

**Context1:** Two pucks cross coarse turf; the white slides forward while the black slides backward.

**Context2:** Two pucks cross coarse turf; the black slides forward while the white slides backward.

**Target1:** Friction acts backward on the white puck.

**Target2:** Friction acts backward on the black puck.

Review: 14w / 14w; 7w / 7w. Exact word-bag swap isolating the direction of friction on each puck.

### FR11e (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `pucks_slide_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:14/14, T:7/7 | control=`clause_order` | clause_order=`secondary_first` | matched=`FR11d` | parent=`FR11d`)

**Context1:** Two pucks cross coarse turf; while the black slides backward, the white slides forward.

**Context2:** Two pucks cross coarse turf; while the white slides backward, the black slides forward.

**Target1:** Friction acts backward on the white puck.

**Target2:** Friction acts backward on the black puck.

Review: 14w / 14w; 7w / 7w. Matched clause-order twin of `FR11d`, preserving exact word bag while fronting the secondary `while`-clause.

### FR11f (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:9/9 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR11a` | parent=`FR11a`)

**Context1:** A wooden crate skids forward over a coarse concrete floor.

**Context2:** A wooden crate skids backward over a coarse concrete floor.

**Target1:** Resistance from the floor acts backward on the crate.

**Target2:** Resistance from the floor acts forward on the crate.

Review: 10w / 10w; 9w / 9w. Matched context-wording synonym twin of `FR11a` (`slides across rough` ↔ `skids over coarse`), holding targets fixed.

### FR11g (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR11a` | parent=`FR11a`)

**Context1:** A wooden crate slides forward across a rough concrete floor.

**Context2:** A wooden crate slides backward across a rough concrete floor.

**Target1:** Kinetic friction acts backward on the crate.

**Target2:** Kinetic friction acts forward on the crate.

Review: 10w / 10w; 7w / 7w. Matched target-synonym twin of `FR11a`, pairing natural `feels resistance` phrasing with explicit `kinetic friction` wording.

### FR11h (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `crate_floor_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:10/10, T:11/11 | control=`target_form` | target_form=`negated` | matched=`FR11a` | parent=`FR11a`)

**Context1:** A wooden crate slides forward across a rough concrete floor.

**Context2:** A wooden crate slides backward across a rough concrete floor.

**Target1:** Resistance from the floor does not act forward on the crate.

**Target2:** Resistance from the floor does not act backward on the crate.

Review: 10w / 10w; 11w / 11w. Matched negated-target twin of `FR11a`, holding contexts fixed with zero negation in the contexts.

### FR11i (skill=`friction_direction_and_opposition` | sub=`opposing_sliding_motion` | `block_ramp_slide_direction` | design=`direction_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:12/13, T:5/5 | control=`tense` | tense=`past` | matched=`FR11b` | parent=`FR11b`)

**Context1:** Shoved from below, a flat block slid up a coarse timber ramp.

**Context2:** Released at the top, a flat block slid down a coarse timber ramp.

**Target1:** Friction acted down the ramp.

**Target2:** Friction acted up the ramp.

Review: 12w / 13w; 5w / 5w. Matched past-tense twin of `FR11b`.

### FR12a (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `crate_stuck_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:9/9 | tier=`lexical_baseline`)

**Context1:** Maya pushes a stuck heavy crate forward on rough concrete. It stays put.

**Context2:** Maya pulls a stuck heavy crate backward on rough concrete. It stays put.

**Target1:** Resistance from the concrete acts backward on the crate.

**Target2:** Resistance from the concrete acts forward on the crate.

Review: 13w / 13w; 9w / 9w. Object-first horizontal stuck-crate lexical baseline; active-voice parent for `FR12e` and paired with explicit `static friction` in `FR12f`.

### FR12b (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `drawer_stuck_inward_outward` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:9/9 | tier=`simple_baseline`)

**Context1:** Ben pushes a stuck wooden drawer inward but it stays put.

**Context2:** Ben pulls a stuck wooden drawer outward but it stays put.

**Target1:** Resistance from the rails acts outward on the drawer.

**Target2:** Resistance from the rails acts inward on the drawer.

Review: 11w / 11w; 9w / 9w. Everyday household stuck-drawer scene testing opposite resistance (`inward` ↔ `outward`) with zero gravity confound.

### FR12c (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `dresser_stuck_away_toward` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/16, T:9/10 | tier=`simple_baseline`)

**Context1:** Eli tries to push a heavy dresser away from him. It stays put on the thick rug.

**Context2:** Eli tries to pull a heavy dresser toward him. It stays put on the thick rug.

**Target1:** The frictional force from the rug points toward Eli.

**Target2:** The frictional force from the rug points away from Eli.

Review: 17w / 16w; 9w / 10w. The targets describe the direction of friction on the stationary dresser.

### FR12d (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `boxes_stuck_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | tier=`binding_control`)

**Context1:** Sam pushes the red box forward and pulls the blue box backward. Both stay put on rough concrete.

**Context2:** Sam pushes the blue box forward and pulls the red box backward. Both stay put on rough concrete.

**Target1:** Friction acts backward on the red box.

**Target2:** Friction acts backward on the blue box.

Review: 18w / 18w; 7w / 7w. Identify the box on which friction acts backward. See `FR12h` for the converse.

### FR12e (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `crate_stuck_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:15/15, T:9/9 | control=`context_voice` | context_voice=`passive` | matched=`FR12a` | parent=`FR12a`)

**Context1:** A stuck heavy crate is pushed forward on rough concrete by Maya. It stays put.

**Context2:** A stuck heavy crate is pulled backward on rough concrete by Maya. It stays put.

**Target1:** Resistance from the concrete acts backward on the crate.

**Target2:** Resistance from the concrete acts forward on the crate.

Review: 15w / 15w; 9w / 9w. Matched passive-voice twin of `FR12a`, holding targets fixed.

### FR12f (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `crate_stuck_push_pull` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR12a` | parent=`FR12a`)

**Context1:** Maya pushes a stuck heavy crate forward on rough concrete. It stays put.

**Context2:** Maya pulls a stuck heavy crate backward on rough concrete. It stays put.

**Target1:** Static friction acts backward on the crate.

**Target2:** Static friction acts forward on the crate.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `FR12a`, pairing `resistance from the concrete` phrasing with explicit `static friction` wording.

### FR12g (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `drawer_stuck_inward_outward` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:11/11, T:9/9 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR12b` | parent=`FR12b`)

**Context1:** Ben presses a jammed wooden drawer inward but it stays put.

**Context2:** Ben tugs a jammed wooden drawer outward but it stays put.

**Target1:** Resistance from the rails acts outward on the drawer.

**Target2:** Resistance from the rails acts inward on the drawer.

Review: 11w / 11w; 9w / 9w. Matched context-wording synonym twin of `FR12b` (`pushes/pulls ... stuck` ↔ `presses/tugs ... jammed`), holding targets fixed.

### FR12h (skill=`friction_direction_and_opposition` | sub=`opposing_attempted_slip` | `boxes_stuck_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | matched=`FR12d` | parent=`FR12d`)

**Context1:** Sam pushes the red box forward and pulls the blue box backward. Both stay put on rough concrete.

**Context2:** Sam pushes the blue box forward and pulls the red box backward. Both stay put on rough concrete.

**Target1:** Friction acts forward on the blue box.

**Target2:** Friction acts forward on the red box.

Review: 18w / 18w; 7w / 7w. Converse of `FR12d`. Identify the box on which friction acts forward.

### FR13a (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | tier=`lexical_baseline`)

**Context1:** Moving at steady speed, a car brakes hard on dry rough asphalt.

**Context2:** Moving at steady speed, a car brakes hard on smooth glare ice.

**Target1:** The car stops in a short stretch.

**Target2:** The car skids forward a long way.

Review: 12w / 12w; 7w / 7w. Fronted-modifier everyday road-braking lexical baseline contrasting dry asphalt vs. glare ice.

### FR13b (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `jogger_stop_dry_vs_soapy_gym` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/15, T:7/7 | tier=`simple_baseline`)

**Context1:** A jogger runs fast across a dry gym floor. She plants her feet to stop.

**Context2:** A jogger runs fast across a soapy gym floor. She plants her feet to stop.

**Target1:** Her shoes grip and halt her quickly.

**Target2:** Her shoes skid forward across the floor.

Review: 15w / 15w; 7w / 7w. Two-sentence athletic stopping scene contrasting dry vs. soapy floor traction when planting feet to brake.

### FR13c (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `truck_tires_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:8/7 | tier=`simple_baseline`)

**Context1:** Leo hits the gas in a stopped truck on dry rough asphalt.

**Context2:** Leo hits the gas in a stopped truck on smooth icy asphalt.

**Target1:** The tires grip and drive the truck forward.

**Target2:** The tires spin with little forward movement.

Review: 12w / 12w; 8w / 7w. Everyday vehicle-propulsion scene showing how tire traction converts wheel spin into forward acceleration.

### FR13d (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `runners_launch_traction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | tier=`binding_control`)

**Context1:** Two sprinters launch from rest: Maya on gritty track, Eli on slick ice.

**Context2:** Two sprinters launch from rest: Eli on gritty track, Maya on slick ice.

**Target1:** Maya surges forward cleanly.

**Target2:** Eli surges forward cleanly.

Review: 13w / 13w; 4w / 4w. Exact word-bag swap isolating surface-traction-to-runner propulsion binding.

### FR13e (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `runners_launch_traction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:4/4 | control=`mention_order` | mention_order=`secondary_first` | matched=`FR13d` | parent=`FR13d`)

**Context1:** Two sprinters launch from rest: Eli on slick ice, Maya on gritty track.

**Context2:** Two sprinters launch from rest: Maya on slick ice, Eli on gritty track.

**Target1:** Maya surges forward cleanly.

**Target2:** Eli surges forward cleanly.

Review: 13w / 13w; 4w / 4w. Strict mention-order twin of `FR13d`, preserving every word while naming the queried gritty-track sprinter second.

### FR13f (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | matched=`FR13a` | parent=`FR13a`)

**Context1:** Moving at steady speed, a car braked hard on dry rough asphalt.

**Context2:** Moving at steady speed, a car braked hard on smooth glare ice.

**Target1:** The car stopped in a short stretch.

**Target2:** The car skidded forward a long way.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `FR13a`.

### FR13g (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `runners_launch_traction_swap` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:5/5 | control=`target_polarity` | target_polarity=`converse` | matched=`FR13d` | parent=`FR13d`)

**Context1:** Two sprinters launch from rest: Maya on gritty track, Eli on slick ice.

**Context2:** Two sprinters launch from rest: Eli on gritty track, Maya on slick ice.

**Target1:** Eli slips backward in place.

**Target2:** Maya slips backward in place.

Review: 13w / 13w; 5w / 5w. Matched `target_polarity` twin of `FR13d`, querying the slipping ice-track sprinter on identical contexts.

### FR13h (skill=`friction_direction_and_opposition` | sub=`braking_and_propulsion_traction` | `car_braking_asphalt_vs_ice` | design=`surface_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:12/12, T:7/6 | control=`target_form` | target_form=`negated` | matched=`FR13a` | parent=`FR13a`)

**Context1:** Moving at steady speed, a car brakes hard on dry rough asphalt.

**Context2:** Moving at steady speed, a car brakes hard on smooth glare ice.

**Target1:** The car does not skid far forward.

**Target2:** The car does not stop quickly.

Review: 12w / 12w; 7w / 6w. Matched negated-target twin of `FR13a`, holding contexts fixed with zero negation in the contexts.

### FR17a (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`simple_baseline` | grid=`belt_direction_by_subject` | row_factor=`forward` | column_factor=`box`)

**Context1:** A box and the conveyor belt beneath it move forward. The box moves faster than the belt.

**Context2:** A box and the conveyor belt beneath it move forward. The box moves slower than the belt.

**Target1:** The belt tugs the box backward.

**Target2:** The belt tugs the box forward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17b (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`comparison_subject` | grid=`belt_direction_by_subject` | row_factor=`forward` | column_factor=`belt` | matched=`FR17a` | parent=`FR17a`)

**Context1:** A box and the conveyor belt beneath it move forward. The belt moves slower than the box.

**Context2:** A box and the conveyor belt beneath it move forward. The belt moves faster than the box.

**Target1:** The belt tugs the box backward.

**Target2:** The belt tugs the box forward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17c (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`travel_direction` | grid=`belt_direction_by_subject` | row_factor=`backward` | column_factor=`box` | matched=`FR17a` | parent=`FR17a`)

**Context1:** A box and the conveyor belt beneath it move backward. The box moves faster than the belt.

**Context2:** A box and the conveyor belt beneath it move backward. The box moves slower than the belt.

**Target1:** The belt tugs the box forward.

**Target2:** The belt tugs the box backward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR17d (skill=`friction_direction_and_opposition` | sub=`moving_surface_friction` | `box_conveyor_relative_speed` | design=`speed_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`grid_combination` | grid=`belt_direction_by_subject` | row_factor=`backward` | column_factor=`belt` | matched=`FR17a` | parent=`FR17a`)

**Context1:** A box and the conveyor belt beneath it move backward. The belt moves slower than the box.

**Context2:** A box and the conveyor belt beneath it move backward. The belt moves faster than the box.

**Target1:** The belt tugs the box forward.

**Target2:** The belt tugs the box backward.

Review: 17w / 17w. 6w / 6w. The tug opposes sliding relative to the belt. The faster object determines the direction.

### FR14a (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | cue_alignment=`aligned` | grid=`FR14` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FR14b`)

**Context1:** On equal ramps, flat blocks are released: light red on slick ice, heavy blue on rough wood.

**Context2:** On equal ramps, flat blocks are released: light blue on slick ice, heavy red on rough wood.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Aligned-cue baseline paired with `FR14b` on identical targets; forms 2×2 `cue_alignment × mention_order` grid with `FR14b`, `FR14e`, `FR14f`.

### FR14b (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | cue_alignment=`conflicting` | grid=`FR14` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FR14a`)

**Context1:** On equal ramps, flat blocks are released: heavy red on slick ice, light blue on rough wood.

**Context2:** On equal ramps, flat blocks are released: heavy blue on slick ice, light red on rough wood.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Conflicting-cue twin of `FR14a` on identical targets; heavy block on slick ice slips while light block on rough wood holds, defeating `heavy → stays put`.

### FR14c (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** A heavy flat crate sits on a tilted slick icy ramp.

**Context2:** A light flat crate sits on a tilted dry rough ramp.

**Target1:** The crate slips down the ramp.

**Target2:** The crate stays put on the ramp.

Review: 11w / 11w; 6w / 7w. Single-object conflicting dissociation contrasting heavy-on-slick vs. light-on-rough on a tilted ramp.

### FR14d (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `tray_heavy_oiled_vs_light_rough_board` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** Nora sets a loaded heavy tray on a tilted oiled board. She lets go.

**Context2:** Nora sets an empty light tray on a tilted rough board. She lets go.

**Target1:** The tray slides down the board.

**Target2:** The tray holds its spot.

Review: 14w / 14w; 6w / 5w. Two-sentence conflicting ramp dissociation using grounded loaded/empty and oiled/rough cues.

### FR14e (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`FR14` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FR14a, FR14f` | parent=`FR14a`)

**Context1:** On equal ramps, flat blocks are released: heavy blue on rough wood, light red on slick ice.

**Context2:** On equal ramps, flat blocks are released: heavy red on rough wood, light blue on slick ice.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `FR14a` (aligned, slipping block second); forms 2×2 grid with `FR14a`, `FR14b`, `FR14f`.

### FR14f (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`FR14` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FR14b, FR14e` | parent=`FR14b`)

**Context1:** On equal ramps, flat blocks are released: light blue on rough wood, heavy red on slick ice.

**Context2:** On equal ramps, flat blocks are released: light red on rough wood, heavy blue on slick ice.

**Target1:** The red block slips down.

**Target2:** The blue block slips down.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `FR14b` (conflicting, slipping block second); forms 2×2 grid with `FR14a`, `FR14b`, `FR14e`.

### FR14g (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `ramp_blocks_mass_grip_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | matched=`FR14b` | parent=`FR14b`)

**Context1:** On equal ramps, flat blocks are released: heavy red on slick ice, light blue on rough wood.

**Context2:** On equal ramps, flat blocks are released: heavy blue on slick ice, light red on rough wood.

**Target1:** The blue block stays put.

**Target2:** The red block stays put.

Review: 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `FR14b`, querying the light holding block on identical contexts.

### FR14h (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | matched=`FR14c` | parent=`FR14c`)

**Context1:** A heavy flat crate sits on a tilted slick icy ramp.

**Context2:** A light flat crate sits on a tilted dry rough ramp.

**Target1:** The crate does not stay put.

**Target2:** The crate does not slip down.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `FR14c`, holding contexts fixed with zero negation in the contexts.

### FR14i (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `crate_heavy_slick_vs_light_rough_ramp` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR14c` | parent=`FR14c`)

**Context1:** A heavy flat crate sits on a tilted slick icy ramp.

**Context2:** A light flat crate sits on a tilted dry rough ramp.

**Target1:** The crate slides down the ramp.

**Target2:** The crate remains still on the ramp.

Review: 11w / 11w; 6w / 7w. Matched target-synonym twin of `FR14c`, paraphrasing the motion outcome (`slips down`/`stays put` ↔ `slides down`/`remains still`) without leaking surface-grip cues into the target.

### FR14j (skill=`friction_dissociation` | sub=`slope_slip_mass_invariance` | `tray_heavy_oiled_vs_light_rough_board` | design=`surface_mass_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:14/14, T:6/5 | control=`tense` | tense=`past` | matched=`FR14d` | parent=`FR14d`)

**Context1:** Nora set a loaded heavy tray on a tilted oiled board. She let go.

**Context2:** Nora set an empty light tray on a tilted rough board. She let go.

**Target1:** The tray slid down the board.

**Target2:** The tray held its spot.

Review: 14w / 14w; 6w / 5w. Matched past-tense twin of `FR14d`.

### FR15a (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | cue_alignment=`aligned` | grid=`FR15` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FR15b`)

**Context1:** Two dry bricks cross concrete; the heavy tan slides wide-side down and the light gray narrow-side down.

**Context2:** Two dry bricks cross concrete; the heavy gray slides wide-side down and the light tan narrow-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Aligned-cue baseline paired with `FR15b` on identical targets where load and contact area point the same way.

### FR15b (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | cue_alignment=`conflicting` | grid=`FR15` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FR15a`)

**Context1:** Two dry bricks cross concrete; the heavy tan slides narrow-side down and the light gray wide-side down.

**Context2:** Two dry bricks cross concrete; the heavy gray slides narrow-side down and the light tan wide-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Conflicting-cue twin of `FR15a` on identical targets; heavier narrow-side brick is harder to slide than lighter wide-side brick on dry rigid concrete.

### FR15c (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** Maya pushes a heavy narrow-faced rigid block across dry flat concrete.

**Context2:** Maya pushes a light wide-faced rigid block across dry flat concrete.

**Target1:** The block meets strong sliding resistance.

**Target2:** The block meets weak sliding resistance.

Review: 11w / 11w; 6w / 6w. Single-object conflicting dissociation on dry rigid concrete; active-voice parent for `FR15e`.

### FR15d (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_narrow_press_vs_wide_light` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting`)

**Context1:** Sam turns a rigid wooden block onto its narrow side. He presses down hard while sliding it.

**Context2:** Sam turns a rigid wooden block onto its wide side. He presses down lightly while sliding it.

**Target1:** The block moves with heavy drag.

**Target2:** The block moves with light drag.

Review: 17w / 17w; 6w / 6w. Two-sentence same-block dissociation holding mass identical so normal pressing load cleanly overrides contact area.

### FR15e (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | matched=`FR15c` | parent=`FR15c`)

**Context1:** A heavy narrow-faced rigid block is pushed across dry flat concrete by Maya.

**Context2:** A light wide-faced rigid block is pushed across dry flat concrete by Maya.

**Target1:** The block meets strong sliding resistance.

**Target2:** The block meets weak sliding resistance.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `FR15c`, holding targets fixed.

### FR15f (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | matched=`FR15b` | parent=`FR15b`)

**Context1:** Two dry bricks cross concrete; the heavy tan slides narrow-side down and the light gray wide-side down.

**Context2:** Two dry bricks cross concrete; the heavy gray slides narrow-side down and the light tan wide-side down.

**Target1:** The gray brick is easier to slide.

**Target2:** The tan brick is easier to slide.

Review: 17w / 17w; 7w / 7w. Matched `target_polarity` twin of conflicting `FR15b`, querying the lighter wide-side brick on identical contexts.

### FR15g (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_heavy_narrow_vs_light_wide` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR15c` | parent=`FR15c`)

**Context1:** Maya shoves a hefty narrow-faced rigid block over dry flat concrete.

**Context2:** Maya shoves a lightweight wide-faced rigid block over dry flat concrete.

**Target1:** The block meets strong sliding resistance.

**Target2:** The block meets weak sliding resistance.

Review: 11w / 11w; 6w / 6w. Matched context-wording synonym twin of `FR15c` (`pushes ... heavy/light across` ↔ `shoves ... hefty/lightweight over`), holding targets fixed.

### FR15h (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `block_narrow_press_vs_wide_light` | design=`load_area_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:17/17, T:6/6 | control=`tense` | tense=`past` | matched=`FR15d` | parent=`FR15d`)

**Context1:** Sam turned a rigid wooden block onto its narrow side. He pressed down hard while sliding it.

**Context2:** Sam turned a rigid wooden block onto its wide side. He pressed down lightly while sliding it.

**Target1:** The block moved with heavy drag.

**Target2:** The block moved with light drag.

Review: 17w / 17w; 6w / 6w. Matched past-tense twin of `FR15d`.

### FR15i (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`FR15` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FR15a, FR15j` | parent=`FR15a`)

**Context1:** Two dry bricks cross concrete; the light gray slides narrow-side down and the heavy tan wide-side down.

**Context2:** Two dry bricks cross concrete; the light tan slides narrow-side down and the heavy gray wide-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Mention-order counterpart of `FR15a`. Both targets stay fixed.

### FR15j (skill=`friction_dissociation` | sub=`contact_area_vs_load` | `bricks_area_load_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`FR15` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FR15b, FR15i` | parent=`FR15b`)

**Context1:** Two dry bricks cross concrete; the light gray slides wide-side down and the heavy tan narrow-side down.

**Context2:** Two dry bricks cross concrete; the light tan slides wide-side down and the heavy gray narrow-side down.

**Target1:** The tan brick is harder to slide.

**Target2:** The gray brick is harder to slide.

Review: 17w / 17w; 7w / 7w. Mention-order counterpart of `FR15b`. Both targets stay fixed.

### FR16a (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_skid_surface_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:8/8 | cue_alignment=`aligned` | grid=`FR16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FR16b`)

**Context1:** Two identical cars start skidding equally fast with brakes locked, blue on smooth ice and red on rough asphalt.

**Context2:** Two identical cars start skidding equally fast with brakes locked, red on smooth ice and blue on rough asphalt.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 19w / 19w; 8w / 8w. Aligned-cue baseline paired with `FR16b` on identical targets where skidding on smooth ice keeps speed higher than rough asphalt.

### FR16b (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_launch_surface_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:8/8 | cue_alignment=`conflicting` | grid=`FR16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FR16a`)

**Context1:** Two identical cars launch from rest at full throttle, blue on rough asphalt and red on smooth ice.

**Context2:** Two identical cars launch from rest at full throttle, red on rough asphalt and blue on smooth ice.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 18w / 18w; 8w / 8w. Conflicting-cue twin of `FR16a` on identical targets; launching on rough asphalt moves faster than spinning on smooth ice, defeating `high friction → always slower`.

### FR16c (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:6/6 | tier=`simple_baseline`)

**Context1:** Maya glides freely on a sled across a flat outdoor lane.

**Context2:** Maya sprints from a standstill across a flat outdoor lane.

**Target1:** Smooth ice helps Maya cross faster.

**Target2:** Rough concrete helps Maya cross faster.

Review: 11w / 10w; 6w / 6w. Same actor and identical target predicate (`helps Maya cross faster`) so the model cannot cheat from `slows`/`speeds up` cues and must match coasting to low friction vs. sprinting to high friction.

### FR16d (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `ramp_winch_vs_hiker_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/15, T:7/7 | tier=`simple_baseline`)

**Context1:** A tilted ramp leads to a ledge. A winch drags a heavy sled straight up it.

**Context2:** A tilted ramp leads to a ledge. A hiker climbs straight up it on foot.

**Target1:** Smooth ice makes climbing the ramp easier.

**Target2:** Rough wood makes climbing the ramp easier.

Review: 16w / 15w; 7w / 7w. Two-sentence slope-climbing dissociation with identical target predicate (`makes climbing the ramp easier`); hauling a sled favors low friction while climbing on foot favors high friction; paired with explicit `surface friction` in `FR16f`.

### FR16e (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | matched=`FR16c` | parent=`FR16c`)

**Context1:** Maya coasts freely on a sled over a flat outdoor lane.

**Context2:** Maya dashes from a standstill over a flat outdoor lane.

**Target1:** Smooth ice helps Maya cross faster.

**Target2:** Rough concrete helps Maya cross faster.

Review: 11w / 10w; 6w / 6w. Matched context-wording synonym twin of `FR16c` (`glides/sprints across` ↔ `coasts/dashes over`), holding targets fixed.

### FR16f (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `ramp_winch_vs_hiker_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:16/15, T:8/8 | control=`target_synonym` | target_synonym=`synonym` | matched=`FR16d` | parent=`FR16d`)

**Context1:** A tilted ramp leads to a ledge. A winch drags a heavy sled straight up it.

**Context2:** A tilted ramp leads to a ledge. A hiker climbs straight up it on foot.

**Target1:** Low surface friction makes climbing the ramp easier.

**Target2:** High surface friction makes climbing the ramp easier.

Review: 16w / 15w; 8w / 8w. Matched target-synonym twin of `FR16d`, pairing `smooth ice`/`rough wood` phrasing with explicit `low`/`high surface friction`.

### FR16g (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `maya_sled_vs_sprint_surface` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:11/10, T:8/8 | control=`target_form` | target_form=`negated` | matched=`FR16c` | parent=`FR16c`)

**Context1:** Maya glides freely on a sled across a flat outdoor lane.

**Context2:** Maya sprints from a standstill across a flat outdoor lane.

**Target1:** Rough concrete does not help Maya cross faster.

**Target2:** Smooth ice does not help Maya cross faster.

Review: 11w / 10w; 8w / 8w. Matched negated-target twin of `FR16c`, holding contexts fixed with zero negation in the contexts.

### FR16h (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `winch_chest_vs_tug_of_war` | design=`action_swap__concept_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:15/14, T:8/8 | tier=`simple_baseline`)

**Context1:** Across a flat gym floor, a wall winch drags a heavy chest by a rope.

**Context2:** On a flat gym floor, a player plants both feet to pull in tug-of-war.

**Target1:** A slick waxed floor makes the task easier.

**Target2:** A rough rubber floor makes the task easier.

Review: 15w / 14w; 8w / 8w. Flat-floor dissociation with identical target predicate (`makes the task easier`); wall-mounted winch dragging a chest favors low floor friction while bracing feet in tug-of-war favors high floor friction.

### FR16i (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_skid_surface_aligned` | design=`role_swap__variable_swap` | dir=`forward` | grade=`A` | review=`pending_human_review` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | grid=`FR16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FR16a, FR16j` | parent=`FR16a`)

**Context1:** Two identical cars start skidding equally fast with brakes locked, red on rough asphalt and blue on smooth ice.

**Context2:** Two identical cars start skidding equally fast with brakes locked, blue on rough asphalt and red on smooth ice.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 19w / 19w; 8w / 8w. Mention-order counterpart of `FR16a`. Both targets stay fixed.

### FR16j (skill=`friction_dissociation` | sub=`traction_vs_drag_direction` | `cars_launch_surface_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | grade=`B` | review=`pending_human_review` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | grid=`FR16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FR16b, FR16i` | parent=`FR16b`)

**Context1:** Two identical cars launch from rest at full throttle, red on smooth ice and blue on rough asphalt.

**Context2:** Two identical cars launch from rest at full throttle, blue on smooth ice and red on rough asphalt.

**Target1:** A moment later, the blue car moves faster.

**Target2:** A moment later, the red car moves faster.

Review: 18w / 18w; 8w / 8w. Mention-order counterpart of `FR16b`. Both targets stay fixed.
