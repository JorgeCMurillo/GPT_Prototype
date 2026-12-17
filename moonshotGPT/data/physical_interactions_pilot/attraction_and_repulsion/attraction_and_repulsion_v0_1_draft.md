# Attraction and repulsion family draft — v0.3 (133 pairs: 64 core + 69 matched controls)

Source draft for `attraction_and_repulsion`, Family 5 of 5 families in the `physical_interactions_pilot` domain (`applied_forces`, `collisions_and_reciprocity`, `friction`, `thermal_interactions`, `attraction_and_repulsion`).

- **Weighting:** `domain (physical_interactions) → family (attraction_and_repulsion, 1/5) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Atomic, 1-step qualitative **non-contact pulling (attraction) and pushing (repulsion)** via **permanent magnets** and **static electricity** in everyday settings (ring magnets on pencils, disc/button/fridge magnets, magnetic toy trains, wand magnets, rubbed balloons, plastic combs, paper scraps, hanging strips).
- **Explicit boundary exclusions:**
  - **No electrical circuits, batteries, wires, voltages, or appliance trivia** — purely permanent magnets and static charge.
  - **No gravity/falling or mechanical contact pushes, collisions, or friction** → covered in `physical_relations_pilot` and Families 1–3.
  - **No subtle metal-alloy trivia** (`aluminum`/`copper`/`brass` vs. `steel`/`nickel`) → deferred to `material_properties`. Skill 4 sticks strictly to obvious everyday magnetic vs. non-magnetic contrasts (`iron nail`/`steel clip` vs. `wooden stick`/`plastic button`).
  - **No quantitative formulas, units, field-line jargon, or digits** — qualitative only.
  - **No compass/cardinal navigation directions (`east`/`west`/map bearings)** — orientation uses plain everyday wording (`opposite ends`, `matching ends`, color-coded ends on identical magnets) plus explicit magnetic pole labels (`north pole`/`south pole`) where helpful for clarity.
- **Scene minimalism & length caps:** Core baselines and `reverse_diagnostic`s stay uncluttered (`C <= 20` words, `|C1 - C2| <= 2`; `T <= 12` words, `|T1 - T2| <= 2`; zero digits; natural negative context phrasing allowed where idiomatic, never paired with `target_form=negated`; 1-step; see the pair-level review labels). Every item carries a `force_type=magnetic | electrostatic` tag to track balance across both interaction types.
- **Diagnostic ladder:** Pair plain everyday `lexical_baseline` and `simple_baseline` items with matched exact word-bag `variable_swap` binding controls, `reverse_diagnostic` pairs, and `cue_alignment` dissociation grids, pairing natural object-first targets (`pull together`, `push apart`) with explicit `attract`/`repel` and `magnetic poles` phrasing via `target_synonym`.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `magnetic_orientation_and_alignment` | `opposite_vs_matching_ends`, `magnet_flip_and_alignment`, `reverse_orientation_inference` | Drafted | `AR01a–AR03j` | 26 *(13 core + 13 ctrl)* |
| `electrostatic_charge_interactions` | `charging_by_rubbing`, `like_vs_opposite_charges`, `reverse_charge_inference` | Drafted | `AR04a–AR06j` | 26 *(13 core + 13 ctrl)* |
| `distance_and_barriers` | `distance_strength_falloff`, `action_through_thin_barriers`, `reverse_distance_or_barrier_inference` | Drafted | `AR07a–AR09j` | 26 *(13 core + 13 ctrl)* |
| `magnetic_response_and_reciprocity` | `magnetic_vs_nonmagnetic_objects`, `mutual_pull_push_reciprocity`, `reverse_response_or_reciprocity_inference` | Drafted | `AR10a–AR12j` | 26 *(13 core + 13 ctrl)* |
| `attraction_repulsion_dissociation` | `steel_vs_same_pole_magnet`, `single_vs_double_flip`, `neutral_attract_vs_like_repel` | Drafted | `AR13a–AR15i` | 29 *(12 core + 17 ctrl)* |
| **Total** | **15 sub-scenarios** | | | **133 *(64 core + 69 ctrl)*** |

The additional mention-order controls are `AR14i`, `AR14j`, `AR15h`, `AR15i`. They share their parent scenes’ weights.

## Base matched linguistic & wording control slices (65 pairs; exact symmetric 13-control grid per skill)

Each control shares its parent scene's weight so adding controls never distorts scene, sub-scenario, or skill weights.

- **`cue_alignment × mention_order` (2×2 grid on identical targets, `steel_vs_same_pole_magnet`):**
  - Aligned, pulling bar first: `AR13a` | Aligned, pulling bar second: `AR13e`
  - Conflicting, pulling bar first: `AR13b` | Conflicting, pulling bar second: `AR13f`
- **`cue_alignment` (`aligned` ↔ `conflicting` on identical targets):** `AR14a↔AR14b` (`single_vs_double_flip`), `AR15a↔AR15b` (`neutral_attract_vs_like_repel`)
- **`mention_order` / `clause_order` (10 matched pairs, 2 per skill):** `AR01d↔AR01e`, `AR03e↔AR03f`, `AR05d↔AR05e`, `AR06e↔AR06f`, `AR07d↔AR07e`, `AR09e↔AR09f`, `AR10d↔AR10e`, `AR12e↔AR12f`, `AR13a↔AR13e`, `AR13b↔AR13f`
- **`target_polarity` (`primary` ↔ `converse`, 10 matched pairs, 2 per skill):** `AR02d↔AR02f`, `AR03e↔AR03g`, `AR04d↔AR04e`, `AR06e↔AR06g`, `AR08d↔AR08f`, `AR09e↔AR09g`, `AR11d↔AR11f`, `AR12e↔AR12g`, `AR13b↔AR13g`, `AR14b↔AR14f`
- **`context_voice` (`active` ↔ `passive`, 5 matched pairs, 1 per skill):** `AR02a↔AR02e`, `AR04a↔AR04f`, `AR08a↔AR08e`, `AR10a↔AR10f`, `AR14c↔AR14e`
- **`synonym_predicate` (10 matched pairs, 2 per skill):** `AR01a↔AR01f`, `AR02b↔AR02g`, `AR04c↔AR04g`, `AR05a↔AR05f`, `AR07a↔AR07f`, `AR08b↔AR08g`, `AR10b↔AR10g`, `AR11a↔AR11e`, `AR14c↔AR14g`, `AR15c↔AR15e`
- **`target_synonym` (10 matched pairs, 2 per skill):** `AR01a↔AR01g`, `AR03a↔AR03h`, `AR05a↔AR05g`, `AR06b↔AR06h`, `AR07a↔AR07g`, `AR09b↔AR09h`, `AR11c↔AR11g`, `AR12a↔AR12h`, `AR13c↔AR13i`, `AR15d↔AR15f`
- **`target_form` (`affirmative` ↔ `negated`, 10 matched pairs, 2 per skill):** `AR01a↔AR01h`, `AR03c↔AR03i`, `AR05c↔AR05h`, `AR06a↔AR06i`, `AR07a↔AR07h`, `AR09a↔AR09i`, `AR10a↔AR10h`, `AR12b↔AR12i`, `AR13c↔AR13h`, `AR15d↔AR15g`
- **`tense` (`present` ↔ `past`, 10 matched pairs, 2 per skill):** `AR02c↔AR02h`, `AR03d↔AR03j`, `AR04b↔AR04h`, `AR06c↔AR06j`, `AR08c↔AR08h`, `AR09d↔AR09j`, `AR11c↔AR11h`, `AR12d↔AR12j`, `AR13d↔AR13j`, `AR14d↔AR14h`

---

## Skill 1: `magnetic_orientation_and_alignment` (`AR01a–AR03j`, 3 sub-scenarios, 26 pairs)

*Plain definition: Tests whether the model understands how magnetic orientation controls pulling vs. pushing—opposite ends pull magnets together, matching ends push them apart, turning one magnet around flips attraction into repulsion (and vice versa), and observed snapping vs. pushing apart reveals how the facing ends are oriented.*

### Sub-scenario 1.1: `opposite_vs_matching_ends` (8 pairs: 4 core + 4 ctrl)
*Plain goal: When two magnets face closely, opposite ends pull them together (or make stacked rings drop flat), while matching ends push them apart (or make a stacked ring hover).*

### AR01a (`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | `orientation_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=magnetic`)
- **C1:** Maya brings the opposite ends of two bar magnets close together.
- **C2:** Maya brings the matching ends of two bar magnets close together.
- **T1:** The magnets pull together.
- **T2:** The magnets push apart.
- **Notes:** 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word orientation contrast (`opposite` ↔ `matching`); parent for `AR01f`, `AR01g`, and `AR01h`.

### AR01b (`opposite_vs_matching_ends` | `wand_magnets_color_ends` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Eli releases two nearby identical wand magnets on a track, one red end facing the other's blue end.
- **C2:** Eli releases two nearby identical wand magnets on a track, one red end facing the other's red end.
- **T1:** The two magnets snap together.
- **T2:** The two magnets slide apart.
- **Notes:** 18w / 18w; 5w / 5w. Color-coded identical wand magnets testing opposite vs. matching ends without using the words `opposite` or `matching`.

### AR01c (`opposite_vs_matching_ends` | `ring_magnets_pencil_stack` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Stacked on a pencil, two ring magnets have opposite sides facing.
- **C2:** Stacked on a pencil, two ring magnets have matching sides facing.
- **T1:** The top ring drops onto the other.
- **T2:** The top ring floats above the other.
- **Notes:** 11w / 11w; 7w / 7w. Fronted-modifier stacked ring-magnet scene contrasting clicking down against floating above.

### AR01d (`opposite_vs_matching_ends` | `magnet_pairs_orientation_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=magnetic`)
- **C1:** Two magnet pairs sit apart; the green pair faces matching ends and the yellow pair faces opposite ends.
- **C2:** Two magnet pairs sit apart; the yellow pair faces matching ends and the green pair faces opposite ends.
- **T1:** The yellow pair pulls together.
- **T2:** The green pair pulls together.
- **Notes:** 18w / 18w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned magnet pair with opposite ends facing.

### AR01e (`opposite_vs_matching_ends` | `magnet_pairs_orientation_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=AR01d` | `force_type=magnetic`)
- **C1:** Two magnet pairs sit apart; the yellow pair faces opposite ends and the green pair faces matching ends.
- **C2:** Two magnet pairs sit apart; the green pair faces opposite ends and the yellow pair faces matching ends.
- **T1:** The yellow pair pulls together.
- **T2:** The green pair pulls together.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `AR01d`, preserving every word while naming the queried attracting pair first.

### AR01f (`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | `orientation_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR01a` | `force_type=magnetic`)
- **C1:** Maya moves the unlike ends of two bar magnets near each other.
- **C2:** Maya moves the identical ends of two bar magnets near each other.
- **T1:** The magnets pull together.
- **T2:** The magnets push apart.
- **Notes:** 12w / 12w; 4w / 4w. Matched context-wording synonym twin of `AR01a` (`brings ... opposite/matching ... close together` ↔ `moves ... unlike/identical ... near each other`), holding targets fixed.

### AR01g (`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | `orientation_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR01a` | `force_type=magnetic`)
- **C1:** Maya brings the opposite ends of two bar magnets close together.
- **C2:** Maya brings the matching ends of two bar magnets close together.
- **T1:** The two magnets attract each other.
- **T2:** The two magnets repel each other.
- **Notes:** 11w / 11w; 6w / 6w. Matched target-synonym twin of `AR01a`, pairing everyday `pull together`/`push apart` phrasing with explicit `attract`/`repel` phrasing.

### AR01h (`opposite_vs_matching_ends` | `bar_magnets_opposite_vs_matching` | `orientation_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AR01a` | `force_type=magnetic`)
- **C1:** Maya brings the opposite ends of two bar magnets close together.
- **C2:** Maya brings the matching ends of two bar magnets close together.
- **T1:** The magnets do not push apart.
- **T2:** The magnets do not pull together.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `AR01a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 1.2: `magnet_flip_and_alignment` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Turning one magnet around reverses attraction into repulsion (and repulsion into attraction), and a freely hanging magnet spins away from a matching end or swings straight toward an opposite end.*

### AR02a (`magnet_flip_and_alignment` | `disc_magnets_turn_around` | `outcome_flip__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=magnetic`)
- **C1:** Two disc magnets push each other apart. Nora turns one magnet around.
- **C2:** Two disc magnets pull each other together. Nora turns one magnet around.
- **T1:** The magnets now pull together.
- **T2:** The magnets now push apart.
- **Notes:** 12w / 12w; 5w / 5w. Two-sentence single-flip lexical baseline with inverted context-target verbs defeating lexical echo; active-voice parent for `AR02e`.

### AR02b (`magnet_flip_and_alignment` | `hanging_magnet_nearby_alignment` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** A hanging magnet faces a nearby magnet with matching ends.
- **C2:** A hanging magnet faces a nearby magnet with opposite ends.
- **T1:** The hanging magnet initially swings away from it.
- **T2:** The hanging magnet initially swings toward it.
- **Notes:** 10w / 10w; 8w / 7w. Compare the initial swing toward or away from the nearby magnet.

### AR02c (`magnet_flip_and_alignment` | `train_cars_flip_rear` | `outcome_flip__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Two magnetic train cars keep pushing away when lined up. Ana flips the rear car around and realigns them.
- **C2:** Two magnetic train cars snap cleanly together when lined up. Ana flips the rear car around and realigns them.
- **T1:** The train cars now click together.
- **T2:** The train cars now push apart.
- **Notes:** 19w / 19w; 6w / 6w. Two-sentence everyday magnetic toy-train flip scene; parent for past-tense `AR02h`.

### AR02d (`magnet_flip_and_alignment` | `disc_magnets_wall_flip_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=magnetic`)
- **C1:** Two disc magnets push away from a wall magnet; Sam flips the white and keeps the black steady.
- **C2:** Two disc magnets push away from a wall magnet; Sam flips the black and keeps the white steady.
- **T1:** The white magnet now sticks.
- **T2:** The black magnet now sticks.
- **Notes:** 18w / 18w; 5w / 5w. Semicolon exact word-bag swap isolating which repelling disc magnet was flipped to attract.

### AR02e (`magnet_flip_and_alignment` | `disc_magnets_turn_around` | `outcome_flip__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AR02a` | `force_type=magnetic`)
- **C1:** Two disc magnets push each other apart. One magnet is turned around by Nora.
- **C2:** Two disc magnets pull each other together. One magnet is turned around by Nora.
- **T1:** The magnets now pull together.
- **T2:** The magnets now push apart.
- **Notes:** 14w / 14w; 5w / 5w. Matched passive-voice twin of `AR02a`, holding targets fixed.

### AR02f (`magnet_flip_and_alignment` | `disc_magnets_wall_flip_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=AR02d` | `force_type=magnetic`)
- **C1:** Two disc magnets push away from a wall magnet; Sam flips the white and keeps the black steady.
- **C2:** Two disc magnets push away from a wall magnet; Sam flips the black and keeps the white steady.
- **T1:** The black magnet still pushes away.
- **T2:** The white magnet still pushes away.
- **Notes:** 18w / 18w; 6w / 6w. Matched `target_polarity` twin of `AR02d`, querying the unflipped magnet that keeps pushing away on identical contexts.

### AR02g (`magnet_flip_and_alignment` | `hanging_magnet_nearby_alignment` | `orientation_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR02b` | `force_type=magnetic`)
- **C1:** A suspended magnet faces a close magnet with identical ends.
- **C2:** A suspended magnet faces a close magnet with different ends.
- **T1:** The hanging magnet initially swings away from it.
- **T2:** The hanging magnet initially swings toward it.
- **Notes:** 10w / 10w; 8w / 7w. Matched context-wording synonym twin of `AR02b` (`hanging ... nearby ... matching/opposite` ↔ `suspended ... close ... identical/different`), holding targets fixed.

### AR02h (`magnet_flip_and_alignment` | `train_cars_flip_rear` | `outcome_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AR02c` | `force_type=magnetic`)
- **C1:** Two magnetic train cars kept pushing away when lined up. Ana flipped the rear car around and realigned them.
- **C2:** Two magnetic train cars snapped cleanly together when lined up. Ana flipped the rear car around and realigned them.
- **T1:** The train cars then clicked together.
- **T2:** The train cars then pushed apart.
- **Notes:** 19w / 19w; 6w / 6w. Matched past-tense twin of `AR02c`.

---

### Sub-scenario 1.3: `reverse_orientation_inference` (10 pairs: 5 core + 5 ctrl)
*Plain goal: Working backward—observing magnets snapping together, floating apart, or swinging in/away reveals whether their facing ends are opposite or matching, with zero orientation cues in the context.*

### AR03a (`reverse_orientation_inference` | `button_magnets_table_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Held close on a table, two loose button magnets snap tightly together.
- **C2:** Held close on a table, two loose button magnets shove straight apart.
- **T1:** The facing ends are opposite.
- **T2:** The facing ends are matching.
- **Notes:** 12w / 12w; 5w / 5w. Fronted-modifier reverse orientation diagnostic with zero orientation words in context; paired with explicit `magnetic poles` wording in `AR03h`.

### AR03b (`reverse_orientation_inference` | `train_color_end_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Ben slides a red-and-blue magnet's red end near a stationary toy train's identical front magnet. The train pulls closer.
- **C2:** Ben slides a red-and-blue magnet's red end near a stationary toy train's identical front magnet. The train rolls away.
- **T1:** The train's front end is blue.
- **T2:** The train's front end is red.
- **Notes:** 19w / 19w; 6w / 6w. Two-sentence reverse color-coded orientation diagnostic inferring the toy train's facing end from pulling closer vs. rolling away.

### AR03c (`reverse_orientation_inference` | `ring_magnets_pencil_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Stacked on a pencil, a ring magnet floats above another ring magnet.
- **C2:** Stacked on a pencil, a ring magnet drops onto another ring magnet.
- **T1:** The facing sides are matching.
- **T2:** The facing sides are opposite.
- **Notes:** 12w / 12w; 5w / 5w. Fronted-modifier reverse ring-magnet diagnostic inferring matching vs. opposite facing sides from hovering vs. dropping; parent for `AR03i`.

### AR03d (`reverse_orientation_inference` | `hanging_wand_shelf_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** A hanging magnetic wand initially swings toward a button magnet on the shelf.
- **C2:** A hanging magnetic wand initially swings away from a button magnet on the shelf.
- **T1:** Opposite ends face each other.
- **T2:** Matching ends face each other.
- **Notes:** 13w / 14w; 5w / 5w. Infer the facing poles from the initial direction of the swing.

### AR03e (`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `force_type=magnetic`)
- **C1:** Two magnetic blocks near a wall clasp: the tan snaps in, the gray pushes back.
- **C2:** Two magnetic blocks near a wall clasp: the gray snaps in, the tan pushes back.
- **T1:** The tan block faces an opposite end.
- **T2:** The gray block faces an opposite end.
- **Notes:** 15w / 15w; 7w / 7w. Exact word-bag colon swap reverse diagnostic inferring which block faces an opposite end from snapping in vs. pushing back.

### AR03f (`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=AR03e` | `force_type=magnetic`)
- **C1:** Two magnetic blocks near a wall clasp: the gray pushes back, the tan snaps in.
- **C2:** Two magnetic blocks near a wall clasp: the tan pushes back, the gray snaps in.
- **T1:** The tan block faces an opposite end.
- **T2:** The gray block faces an opposite end.
- **Notes:** 15w / 15w; 7w / 7w. Matched clause-order twin of `AR03e`, preserving exact word bag while naming the queried snapping block second.

### AR03g (`reverse_orientation_inference` | `blocks_clasp_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=AR03e` | `force_type=magnetic`)
- **C1:** Two magnetic blocks near a wall clasp: the tan snaps in, the gray pushes back.
- **C2:** Two magnetic blocks near a wall clasp: the gray snaps in, the tan pushes back.
- **T1:** The gray block faces a matching end.
- **T2:** The tan block faces a matching end.
- **Notes:** 15w / 15w; 7w / 7w. Matched `target_polarity` twin of `AR03e`, querying the repelled block facing a matching end on identical contexts.

### AR03h (`reverse_orientation_inference` | `button_magnets_table_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR03a` | `force_type=magnetic`)
- **C1:** Held close on a table, two loose button magnets snap tightly together.
- **C2:** Held close on a table, two loose button magnets shove straight apart.
- **T1:** Opposite magnetic poles face each other.
- **T2:** Like magnetic poles face each other.
- **Notes:** 12w / 12w; 6w / 6w. Matched target-synonym twin of `AR03a`, pairing everyday `facing ends` phrasing with explicit `magnetic poles` phrasing.

### AR03i (`reverse_orientation_inference` | `ring_magnets_pencil_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=AR03c` | `force_type=magnetic`)
- **C1:** Stacked on a pencil, a ring magnet floats above another ring magnet.
- **C2:** Stacked on a pencil, a ring magnet drops onto another ring magnet.
- **T1:** The facing sides are not opposite.
- **T2:** The facing sides are not matching.
- **Notes:** 12w / 12w; 6w / 6w. Matched negated-target twin of `AR03c`, holding contexts fixed with zero negation in the contexts.

### AR03j (`reverse_orientation_inference` | `hanging_wand_shelf_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AR03d` | `force_type=magnetic`)
- **C1:** A hanging magnetic wand initially swung toward a button magnet on the shelf.
- **C2:** A hanging magnetic wand initially swung away from a button magnet on the shelf.
- **T1:** Opposite ends faced each other.
- **T2:** Matching ends faced each other.
- **Notes:** 13w / 14w; 5w / 5w. Matched past-tense twin of `AR03d`.


---

## Skill 2: `electrostatic_charge_interactions` (`AR04a–AR06j`, 3 sub-scenarios, 26 pairs)

*Plain definition: Tests whether the model understands everyday static-electricity interactions—rubbing insulators like balloons, plastic combs, or spoons on wool or dry hair makes them cling or lift tiny light bits, oppositely charged objects pull together while identically charged objects push apart, and observed clinging, hair lifting, or flaring apart reveals static charge.*

### Sub-scenario 2.1: `charging_by_rubbing` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Rubbing everyday insulators (balloons, plastic combs, plastic spoons) on wool or dry hair builds a static charge that makes them cling to walls or lift tiny paper bits, whereas neutral ones do not.*

### AR04a (`charging_by_rubbing` | `balloon_wool_wall_cling` | `charge_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=electrostatic`)
- **C1:** After rubbing a balloon on wool, Maya presses it against a wall and lets go.
- **C2:** Holding a fresh neutral balloon, Maya presses it against a wall and lets go.
- **T1:** The balloon clings to the wall.
- **T2:** The balloon drops to the floor.
- **Notes:** 15w / 14w; 6w / 6w. Fronted-modifier static-cling lexical baseline contrasting wool-rubbed vs. neutral balloon; active-voice parent for `AR04f`.

### AR04b (`charging_by_rubbing` | `comb_hair_paper_scraps` | `charge_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Leo rubs a plastic comb through dry hair, then holds it over paper scraps.
- **C2:** Leo holds a plastic comb over paper scraps without rubbing it first.
- **T1:** The paper scraps jump up to the comb.
- **T2:** The paper scraps stay flat on the table.
- **Notes:** 14w / 12w; 8w / 8w. Everyday comb-and-paper static scene using natural negative phrasing (`without rubbing it first`); parent for past-tense `AR04h`.

### AR04c (`charging_by_rubbing` | `spoon_wool_paper_confetti` | `charge_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Nora rubs a plastic spoon on wool and holds it over paper confetti.
- **C2:** Nora takes a clean neutral spoon off the counter and holds it over paper confetti.
- **T1:** The confetti jumps onto the spoon.
- **T2:** The confetti stays still below.
- **Notes:** 13w / 15w; 6w / 5w. Everyday kitchen static scene contrasting a wool-rubbed spoon against a neutral spoon over paper confetti; parent for `AR04g`.

### AR04d (`charging_by_rubbing` | `balloons_rub_neutral_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=electrostatic`)
- **C1:** Two balloons sit near paper scraps; Ana rubs the red on wool and leaves the blue neutral.
- **C2:** Two balloons sit near paper scraps; Ana rubs the blue on wool and leaves the red neutral.
- **T1:** The red balloon lifts paper scraps.
- **T2:** The blue balloon lifts paper scraps.
- **Notes:** 17w / 17w; 6w / 6w. Semicolon exact word-bag swap isolating which balloon was charged by rubbing on wool.

### AR04e (`charging_by_rubbing` | `balloons_rub_neutral_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=AR04d` | `force_type=electrostatic`)
- **C1:** Two balloons sit near paper scraps; Ana rubs the red on wool and leaves the blue neutral.
- **C2:** Two balloons sit near paper scraps; Ana rubs the blue on wool and leaves the red neutral.
- **T1:** The blue balloon leaves paper scraps flat.
- **T2:** The red balloon leaves paper scraps flat.
- **Notes:** 17w / 17w; 7w / 7w. Matched `target_polarity` twin of `AR04d`, querying the neutral balloon that leaves paper scraps flat on identical contexts.

### AR04f (`charging_by_rubbing` | `balloon_wool_wall_cling` | `charge_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AR04a` | `force_type=electrostatic`)
- **C1:** After being rubbed on wool, a balloon is pressed against a wall and released by Maya.
- **C2:** While completely neutral, a fresh balloon is pressed against a wall and released by Maya.
- **T1:** The balloon clings to the wall.
- **T2:** The balloon drops to the floor.
- **Notes:** 16w / 15w; 6w / 6w. Matched passive-voice twin of `AR04a`, holding targets fixed.

### AR04g (`charging_by_rubbing` | `spoon_wool_paper_confetti` | `charge_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR04c` | `force_type=electrostatic`)
- **C1:** Nora wipes a plastic spoon briskly on fleece and holds it above paper confetti.
- **C2:** Nora picks a fresh neutral spoon off the table and holds it above paper confetti.
- **T1:** The confetti jumps onto the spoon.
- **T2:** The confetti stays still below.
- **Notes:** 14w / 15w; 6w / 5w. Matched context-wording synonym twin of `AR04c` (`rubs ... wool / takes ... clean ... counter ... over` ↔ `wipes ... briskly on fleece / picks ... fresh ... table ... above`), holding targets fixed.

### AR04h (`charging_by_rubbing` | `comb_hair_paper_scraps` | `charge_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AR04b` | `force_type=electrostatic`)
- **C1:** Leo rubbed a plastic comb through dry hair, then held it over paper scraps.
- **C2:** Leo held a plastic comb over paper scraps without rubbing it first.
- **T1:** The paper scraps jumped up to the comb.
- **T2:** The paper scraps stayed flat on the table.
- **Notes:** 14w / 12w; 8w / 8w. Matched past-tense twin of `AR04b`.

---

### Sub-scenario 2.2: `like_vs_opposite_charges` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Objects carrying opposite static charges pull together, while objects carrying the same static charge push apart.*

### AR05a (`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | `charge_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=electrostatic`)
- **C1:** Two hanging plastic strips carry opposite static charges close together.
- **C2:** Two hanging plastic strips carry matching static charges close together.
- **T1:** The strips swing toward each other.
- **T2:** The strips push away from each other.
- **Notes:** 10w / 10w; 6w / 7w. Electrostatic polarity lexical baseline with 1-word contrast (`opposite` ↔ `matching`); parent for `AR05f` and `AR05g`.

### AR05b (`like_vs_opposite_charges` | `balloons_positive_vs_negative` | `charge_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Hanging on strings, a positively charged balloon is released beside a negatively charged balloon.
- **C2:** Hanging on strings, a positively charged balloon is released beside another positively charged balloon.
- **T1:** The two balloons drift together.
- **T2:** The two balloons push apart.
- **Notes:** 14w / 14w; 5w / 5w. Fronted-modifier positive/negative charge-sign contrast on hanging balloons.

### AR05c (`like_vs_opposite_charges` | `socks_same_vs_opposite_charge` | `charge_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Two hanging socks carry the same static charge near each other.
- **C2:** Two hanging socks carry opposite static charges near each other.
- **T1:** The socks push away from each other.
- **T2:** The socks cling tightly together.
- **Notes:** 11w / 10w; 7w / 5w. Everyday laundry static-charge contrast testing repulsion for same charge vs. clinging for opposite charges; parent for `AR05h`.

### AR05d (`like_vs_opposite_charges` | `balloon_pairs_charge_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=electrostatic`)
- **C1:** Two balloon pairs hang apart; the green pair has matching charges and the yellow pair has opposite charges.
- **C2:** Two balloon pairs hang apart; the yellow pair has matching charges and the green pair has opposite charges.
- **T1:** The yellow pair pulls together.
- **T2:** The green pair pulls together.
- **Notes:** 18w / 18w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned balloon pair carrying opposite charges.

### AR05e (`like_vs_opposite_charges` | `balloon_pairs_charge_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=AR05d` | `force_type=electrostatic`)
- **C1:** Two balloon pairs hang apart; the yellow pair has opposite charges and the green pair has matching charges.
- **C2:** Two balloon pairs hang apart; the green pair has opposite charges and the yellow pair has matching charges.
- **T1:** The yellow pair pulls together.
- **T2:** The green pair pulls together.
- **Notes:** 18w / 18w; 5w / 5w. Strict mention-order twin of `AR05d`, preserving every word while naming the queried attracting pair first.

### AR05f (`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | `charge_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR05a` | `force_type=electrostatic`)
- **C1:** Two suspended plastic strips hold unlike static charges near each other.
- **C2:** Two suspended plastic strips hold identical static charges near each other.
- **T1:** The strips swing toward each other.
- **T2:** The strips push away from each other.
- **Notes:** 11w / 11w; 6w / 7w. Matched context-wording synonym twin of `AR05a` (`hanging ... carry opposite/matching ... close together` ↔ `suspended ... hold unlike/identical ... near each other`), holding targets fixed.

### AR05g (`like_vs_opposite_charges` | `strips_opposite_vs_matching_charge` | `charge_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR05a` | `force_type=electrostatic`)
- **C1:** Two hanging plastic strips carry opposite static charges close together.
- **C2:** Two hanging plastic strips carry matching static charges close together.
- **T1:** The plastic strips attract each other.
- **T2:** The plastic strips repel each other.
- **Notes:** 10w / 10w; 6w / 6w. Matched target-synonym twin of `AR05a`, pairing everyday `swing toward`/`push away` phrasing with explicit `attract`/`repel` phrasing.

### AR05h (`like_vs_opposite_charges` | `socks_same_vs_opposite_charge` | `charge_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AR05c` | `force_type=electrostatic`)
- **C1:** Two hanging socks carry the same static charge near each other.
- **C2:** Two hanging socks carry opposite static charges near each other.
- **T1:** The socks do not cling together.
- **T2:** The socks do not push apart.
- **Notes:** 11w / 10w; 6w / 6w. Matched negated-target twin of `AR05c`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 2.3: `reverse_charge_inference` (10 pairs: 5 core + 5 ctrl)
*Plain goal: Working backward—observing hair lifting, socks clinging, or hanging balloons swinging together vs. flaring apart reveals whether an object is statically charged vs. neutral or carries opposite vs. matching charges, with zero charge or rubbing cues in the context.*

### AR06a (`reverse_charge_inference` | `balloon_hair_lift_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Held right above dry hair, a rubber balloon makes strands lift straight up.
- **C2:** Held right above dry hair, a rubber balloon leaves every strand lying flat.
- **T1:** The balloon is charged.
- **T2:** The balloon is neutral.
- **Notes:** 13w / 13w; 4w / 4w. Fronted-modifier reverse static-charge diagnostic inferring charged vs. neutral balloon directly from hair lifting; parent for `AR06i`.

### AR06b (`reverse_charge_inference` | `balloons_swing_flare_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Two charged balloons released side by side on strings swing closely together.
- **C2:** Two charged balloons released side by side on strings flare wide apart.
- **T1:** The balloons hold opposite charges.
- **T2:** The balloons hold matching charges.
- **Notes:** 12w / 12w; 5w / 5w. Both balloons carry charge. Infer whether their charges match from the direction of motion.

### AR06c (`reverse_charge_inference` | `laundry_sock_shirt_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** A wool sock comes out of a laundry basket. It clings tightly to a dry shirt.
- **C2:** A wool sock comes out of a laundry basket. It slides right off a dry shirt.
- **T1:** The clothes carry static charge.
- **T2:** The clothes are electrically neutral.
- **Notes:** 16w / 16w; 5w / 5w. Two-sentence everyday laundry static-cling reverse diagnostic; parent for past-tense `AR06j`.

### AR06d (`reverse_charge_inference` | `brushed_hair_fanning_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Eli brushes his hair on a dry day. The strands fan out and push apart.
- **C2:** Eli brushes his hair on a dry day. The strands lie flat and stay together.
- **T1:** The hair strands hold matching charges.
- **T2:** The hair strands are electrically neutral.
- **Notes:** 15w / 15w; 6w / 6w. Two-sentence everyday dry-hair repulsion diagnostic inferring matching static charges from strands fanning apart.

### AR06e (`reverse_charge_inference` | `balloons_wall_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `force_type=electrostatic`)
- **C1:** Two balloons press against a wall: the white sticks fast, the black falls down.
- **C2:** Two balloons press against a wall: the black sticks fast, the white falls down.
- **T1:** The white balloon carries a static charge.
- **T2:** The black balloon carries a static charge.
- **Notes:** 14w / 14w; 7w / 7w. Exact word-bag colon swap reverse diagnostic inferring which balloon is statically charged from clinging to the wall.

### AR06f (`reverse_charge_inference` | `balloons_wall_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=AR06e` | `force_type=electrostatic`)
- **C1:** Two balloons press against a wall: the black falls down, the white sticks fast.
- **C2:** Two balloons press against a wall: the white falls down, the black sticks fast.
- **T1:** The white balloon carries a static charge.
- **T2:** The black balloon carries a static charge.
- **Notes:** 14w / 14w; 7w / 7w. Matched clause-order twin of `AR06e`, preserving exact word bag while naming the queried clinging balloon second.

### AR06g (`reverse_charge_inference` | `balloons_wall_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=AR06e` | `force_type=electrostatic`)
- **C1:** Two balloons press against a wall: the white sticks fast, the black falls down.
- **C2:** Two balloons press against a wall: the black sticks fast, the white falls down.
- **T1:** The black balloon is electrically neutral.
- **T2:** The white balloon is electrically neutral.
- **Notes:** 14w / 14w; 6w / 6w. Matched `target_polarity` twin of `AR06e`, querying the falling neutral balloon on identical contexts.

### AR06h (`reverse_charge_inference` | `balloons_swing_flare_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR06b` | `force_type=electrostatic`)
- **C1:** Two charged balloons released side by side on strings swing closely together.
- **C2:** Two charged balloons released side by side on strings flare wide apart.
- **T1:** Unlike electrical charges sit on the balloons.
- **T2:** Like electrical charges sit on the balloons.
- **Notes:** 12w / 12w; 7w / 7w. Matched target-synonym twin of `AR06b`, pairing everyday `opposite`/`matching charges` phrasing with explicit `unlike`/`like electrical charges` phrasing.

### AR06i (`reverse_charge_inference` | `balloon_hair_lift_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=AR06a` | `force_type=electrostatic`)
- **C1:** Held right above dry hair, a rubber balloon makes strands lift straight up.
- **C2:** Held right above dry hair, a rubber balloon leaves every strand lying flat.
- **T1:** The balloon is not neutral.
- **T2:** The balloon is not charged.
- **Notes:** 13w / 13w; 5w / 5w. Matched negated-target twin of `AR06a`, holding contexts fixed with zero negation in the contexts.

### AR06j (`reverse_charge_inference` | `laundry_sock_shirt_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AR06c` | `force_type=electrostatic`)
- **C1:** A wool sock came out of a laundry basket. It clung tightly to a dry shirt.
- **C2:** A wool sock came out of a laundry basket. It slid right off a dry shirt.
- **T1:** The clothes carried static charge.
- **T2:** The clothes were electrically neutral.
- **Notes:** 16w / 16w; 5w / 5w. Matched past-tense twin of `AR06c`.


---

## Skill 3: `distance_and_barriers` (`AR07a–AR09j`, 3 sub-scenarios, 26 pairs)

*Plain definition: Tests whether the model understands how distance and everyday non-magnetic barriers govern non-contact magnetic and electrostatic forces—pulls and pushes weaken sharply with distance, act right through thin non-magnetic barriers like paper, plastic, or glass yet fail across thick barriers, and observed movement vs. stillness reveals proximity or barrier thickness.*

### Sub-scenario 3.1: `distance_strength_falloff` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Magnetic and electrostatic pulls and pushes act strongly at short range and weaken rapidly as distance increases, leaving far-away objects unmoved.*

### AR07a (`distance_strength_falloff` | `magnet_clip_close_vs_far` | `distance_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=magnetic`)
- **C1:** Maya sets a bar magnet close to a loose steel paper clip.
- **C2:** Maya sets a bar magnet far from a loose steel paper clip.
- **T1:** The paper clip snaps over.
- **T2:** The paper clip stays still.
- **Notes:** 12w / 12w; 5w / 5w. Plain everyday lexical baseline with 2-word distance swap (`close to` ↔ `far from`) and minimal object-first targets; parent for `AR07f`, `AR07g`, and `AR07h`.

### AR07b (`distance_strength_falloff` | `comb_hair_paper_scraps_distance` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** After rubbing a plastic comb through dry hair, Leo keeps it close to tiny paper scraps.
- **C2:** After rubbing a plastic comb through dry hair, Leo keeps it far from tiny paper scraps.
- **T1:** The paper scraps jump up.
- **T2:** The paper scraps stay flat.
- **Notes:** 16w / 16w; 5w / 5w. Fronted-modifier electrostatic distance-falloff baseline with classic comb-and-paper-scraps scene and minimal 5-word targets.

### AR07c (`distance_strength_falloff` | `repelling_magnets_distance` | `distance_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Facing with matching ends on a table, two bar magnets sit close together.
- **C2:** Facing with matching ends on a table, two bar magnets sit far apart.
- **T1:** The magnets shove apart.
- **T2:** The magnets stay still.
- **Notes:** 13w / 13w; 4w / 4w. Fronted-modifier repulsion distance-falloff scene contrasting strong pushing at short range against stillness when far apart.

### AR07d (`distance_strength_falloff` | `balloons_scraps_distance_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=electrostatic`)
- **C1:** Two equally charged balloons hang over paper scraps; the green hangs far away and the yellow hangs close by.
- **C2:** Two equally charged balloons hang over paper scraps; the yellow hangs far away and the green hangs close by.
- **T1:** The yellow balloon lifts paper scraps.
- **T2:** The green balloon lifts paper scraps.
- **Notes:** 19w / 19w; 6w / 6w. Semicolon exact word-bag swap querying the second-mentioned charged balloon hanging close to paper scraps.

### AR07e (`distance_strength_falloff` | `balloons_scraps_distance_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=AR07d` | `force_type=electrostatic`)
- **C1:** Two equally charged balloons hang over paper scraps; the yellow hangs close by and the green hangs far away.
- **C2:** Two equally charged balloons hang over paper scraps; the green hangs close by and the yellow hangs far away.
- **T1:** The yellow balloon lifts paper scraps.
- **T2:** The green balloon lifts paper scraps.
- **Notes:** 19w / 19w; 6w / 6w. Strict mention-order twin of `AR07d`, preserving every word while naming the queried close balloon first.

### AR07f (`distance_strength_falloff` | `magnet_clip_close_vs_far` | `distance_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR07a` | `force_type=magnetic`)
- **C1:** Maya places a bar magnet right beside a loose steel paper clip.
- **C2:** Maya places a bar magnet well away from a loose steel paper clip.
- **T1:** The paper clip snaps over.
- **T2:** The paper clip stays still.
- **Notes:** 12w / 13w; 5w / 5w. Matched context-wording synonym twin of `AR07a` (`sets ... close to/far from` ↔ `places ... right beside/well away from`), holding targets fixed.

### AR07g (`distance_strength_falloff` | `magnet_clip_close_vs_far` | `distance_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR07a` | `force_type=magnetic`)
- **C1:** Maya sets a bar magnet close to a loose steel paper clip.
- **C2:** Maya sets a bar magnet far from a loose steel paper clip.
- **T1:** The magnetic attraction on the clip is strong.
- **T2:** The magnetic attraction on the clip is weak.
- **Notes:** 12w / 12w; 8w / 8w. Matched target-synonym twin of `AR07a`, pairing everyday `snaps over`/`stays still` phrasing with explicit `magnetic attraction` strength phrasing.

### AR07h (`distance_strength_falloff` | `magnet_clip_close_vs_far` | `distance_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AR07a` | `force_type=magnetic`)
- **C1:** Maya sets a bar magnet close to a loose steel paper clip.
- **C2:** Maya sets a bar magnet far from a loose steel paper clip.
- **T1:** The paper clip does not stay still.
- **T2:** The paper clip does not snap over.
- **Notes:** 12w / 12w; 7w / 7w. Matched negated-target twin of `AR07a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 3.2: `action_through_thin_barriers` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Non-contact forces act right through thin everyday non-magnetic barriers (paper, plastic, glass) without direct contact, whereas thick barriers separate the objects too far for the pull to move them.*

### AR08a (`action_through_thin_barriers` | `clip_paper_vs_thick_books` | `barrier_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=magnetic`)
- **C1:** A steel clip rests on a thin sheet of paper. Nora begins sliding a magnet underneath.
- **C2:** A steel clip rests on a thick stack of books. Nora begins sliding a magnet underneath.
- **T1:** The steel clip slides along.
- **T2:** The steel clip stays still.
- **Notes:** 16w / 16w; 5w / 5w. Two-sentence thin-paper vs. thick-books barrier baseline with active `begins sliding` phrasing and minimal targets; active-voice parent for `AR08e`.

### AR08b (`action_through_thin_barriers` | `nail_glass_pane_vs_wood_block` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** A hanging steel nail faces a magnet across a thin glass pane.
- **C2:** A hanging steel nail faces a magnet across a thick wooden block.
- **T1:** The nail swings closer.
- **T2:** The nail hangs still.
- **Notes:** 12w / 12w; 4w / 4w. Minimal thin-glass vs. thick-wood barrier contrast avoiding weight and surface-friction confounds; parent for `AR08g`.

### AR08c (`action_through_thin_barriers` | `balloon_plastic_cup_vs_wood_box` | `barrier_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Without touching the paper scraps inside, Ana presses a charged balloon to a thin plastic cup.
- **C2:** Without touching the paper scraps inside, Ana presses a charged balloon to a thick wooden box.
- **T1:** The paper scraps jump inside.
- **T2:** The paper scraps stay still.
- **Notes:** 16w / 16w; 5w / 5w. Electrostatic thin-insulator vs. thick-box barrier scene using symmetric negative phrasing (`Without touching`); parent for past-tense `AR08h`.

### AR08d (`action_through_thin_barriers` | `boards_clips_thickness_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=magnetic`)
- **C1:** Identical magnets sweep under two boards topped with steel clips; the white is thin and the black is thick.
- **C2:** Identical magnets sweep under two boards topped with steel clips; the black is thin and the white is thick.
- **T1:** The white board's clip slides.
- **T2:** The black board's clip slides.
- **Notes:** 19w / 19w; 5w / 5w. Semicolon exact word-bag swap isolating which board is thin enough for the magnet underneath to slide its steel clip; parent for `AR08f`.

### AR08e (`action_through_thin_barriers` | `clip_paper_vs_thick_books` | `barrier_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AR08a` | `force_type=magnetic`)
- **C1:** A steel clip rests on a thin sheet of paper. A magnet is slid underneath by Nora.
- **C2:** A steel clip rests on a thick stack of books. A magnet is slid underneath by Nora.
- **T1:** The steel clip slides along.
- **T2:** The steel clip stays still.
- **Notes:** 17w / 17w; 5w / 5w. Matched passive-voice twin of `AR08a`, holding targets fixed.

### AR08f (`action_through_thin_barriers` | `boards_clips_thickness_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=AR08d` | `force_type=magnetic`)
- **C1:** Identical magnets sweep under two boards topped with steel clips; the white is thin and the black is thick.
- **C2:** Identical magnets sweep under two boards topped with steel clips; the black is thin and the white is thick.
- **T1:** The black board's clip stays still.
- **T2:** The white board's clip stays still.
- **Notes:** 19w / 19w; 6w / 6w. Matched `target_polarity` twin of `AR08d`, querying the thick-board clip that stays still on identical contexts.

### AR08g (`action_through_thin_barriers` | `nail_glass_pane_vs_wood_block` | `barrier_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR08b` | `force_type=magnetic`)
- **C1:** A suspended steel nail sits opposite a magnet across a slim glass sheet.
- **C2:** A suspended steel nail sits opposite a magnet across a bulky wooden slab.
- **T1:** The nail swings closer.
- **T2:** The nail hangs still.
- **Notes:** 13w / 13w; 4w / 4w. Matched context-wording synonym twin of `AR08b` (`hanging ... faces ... thin glass pane/thick wooden block` ↔ `suspended ... sits opposite ... slim glass sheet/bulky wooden slab`), holding targets fixed.

### AR08h (`action_through_thin_barriers` | `balloon_plastic_cup_vs_wood_box` | `barrier_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AR08c` | `force_type=electrostatic`)
- **C1:** Without touching the paper scraps inside, Ana pressed a charged balloon to a thin plastic cup.
- **C2:** Without touching the paper scraps inside, Ana pressed a charged balloon to a thick wooden box.
- **T1:** The paper scraps jumped inside.
- **T2:** The paper scraps stayed still.
- **Notes:** 16w / 16w; 5w / 5w. Matched past-tense twin of `AR08c`.

---

### Sub-scenario 3.3: `reverse_distance_or_barrier_inference` (10 pairs: 5 core + 5 ctrl)
*Plain goal: Working backward—observing whether a magnet or charged object moves a nearby object vs. leaves it completely still reveals whether the separating barrier is thin vs. thick or whether the source is close vs. far away, with zero distance or thickness cues in the context.*

### AR09a (`reverse_distance_or_barrier_inference` | `clip_board_thickness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** As Sam slides a magnet under a wooden board, a steel clip on top glides along.
- **C2:** As Sam slides a magnet under a wooden board, a steel clip on top stays still.
- **T1:** The wooden board is thin.
- **T2:** The wooden board is thick.
- **Notes:** 16w / 16w; 5w / 5w. Single-sentence comma-clause reverse barrier-thickness diagnostic holding material fixed with zero thickness or distance cues in the context; parent for `AR09i`.

### AR09b (`reverse_distance_or_barrier_inference` | `balloon_hair_distance_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=electrostatic`)
- **C1:** Ben lifts a freshly charged balloon above dry hair, and the strands rise up.
- **C2:** Ben lifts a freshly charged balloon above dry hair, and the strands stay flat.
- **T1:** The balloon is close to the hair.
- **T2:** The balloon is far from the hair.
- **Notes:** 14w / 14w; 7w / 7w. Reverse electrostatic proximity diagnostic using `lifts`; specifying `freshly charged` isolates distance rather than charge state, with zero distance cues in the context; paired with explicit `electrostatic range` wording in `AR09h`.

### AR09c (`reverse_distance_or_barrier_inference` | `bar_magnets_distance_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Set on a table with opposite ends facing, two bar magnets snap straight together.
- **C2:** Set on a table with opposite ends facing, two bar magnets stay completely still.
- **T1:** The magnets started close by.
- **T2:** The magnets started far apart.
- **Notes:** 14w / 14w; 5w / 5w. Fronted-modifier reverse magnetic-proximity diagnostic; fixing `opposite ends facing` isolates distance rather than orientation, with zero distance cues or `together` echo.

### AR09d (`reverse_distance_or_barrier_inference` | `divider_nail_thickness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Maya presses a magnet against a plastic divider, and a hanging steel nail behind it swings over.
- **C2:** Maya presses a magnet against a plastic divider, and a hanging steel nail behind it hangs still.
- **T1:** The plastic divider is thin.
- **T2:** The plastic divider is thick.
- **Notes:** 17w / 17w; 5w / 5w. Reverse plastic-divider thickness diagnostic using a comma clause and zero thickness cues in context; parent for past-tense `AR09j`.

### AR09e (`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `force_type=electrostatic`)
- **C1:** Two equally charged combs over paper scraps: the tan lifts scraps up, the gray leaves scraps flat.
- **C2:** Two equally charged combs over paper scraps: the gray lifts scraps up, the tan leaves scraps flat.
- **T1:** The tan comb is closer.
- **T2:** The gray comb is closer.
- **Notes:** 17w / 17w; 5w / 5w. Exact word-bag colon swap reverse diagnostic inferring which charged comb is closer to the paper scraps; parent for `AR09f` and `AR09g`.

### AR09f (`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=AR09e` | `force_type=electrostatic`)
- **C1:** Two equally charged combs over paper scraps: the gray leaves scraps flat, the tan lifts scraps up.
- **C2:** Two equally charged combs over paper scraps: the tan leaves scraps flat, the gray lifts scraps up.
- **T1:** The tan comb is closer.
- **T2:** The gray comb is closer.
- **Notes:** 17w / 17w; 5w / 5w. Matched clause-order twin of `AR09e`, preserving exact word bag while naming the queried closer comb second.

### AR09g (`reverse_distance_or_barrier_inference` | `combs_scraps_distance_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=AR09e` | `force_type=electrostatic`)
- **C1:** Two equally charged combs over paper scraps: the tan lifts scraps up, the gray leaves scraps flat.
- **C2:** Two equally charged combs over paper scraps: the gray lifts scraps up, the tan leaves scraps flat.
- **T1:** The gray comb is farther.
- **T2:** The tan comb is farther.
- **Notes:** 17w / 17w; 5w / 5w. Matched `target_polarity` twin of `AR09e`, querying the farther comb that leaves scraps flat on identical contexts.

### AR09h (`reverse_distance_or_barrier_inference` | `balloon_hair_distance_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR09b` | `force_type=electrostatic`)
- **C1:** Ben lifts a freshly charged balloon above dry hair, and the strands rise up.
- **C2:** Ben lifts a freshly charged balloon above dry hair, and the strands stay flat.
- **T1:** The balloon sits within electrostatic range.
- **T2:** The balloon sits outside electrostatic range.
- **Notes:** 14w / 14w; 6w / 6w. Matched target-synonym twin of `AR09b`, pairing everyday `close to`/`far from` phrasing with explicit `electrostatic range` phrasing.

### AR09i (`reverse_distance_or_barrier_inference` | `clip_board_thickness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=AR09a` | `force_type=magnetic`)
- **C1:** As Sam slides a magnet under a wooden board, a steel clip on top glides along.
- **C2:** As Sam slides a magnet under a wooden board, a steel clip on top stays still.
- **T1:** The wooden board is not thick.
- **T2:** The wooden board is not thin.
- **Notes:** 16w / 16w; 6w / 6w. Matched negated-target twin of `AR09a`, holding contexts fixed with zero negation in the contexts.

### AR09j (`reverse_distance_or_barrier_inference` | `divider_nail_thickness_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AR09d` | `force_type=magnetic`)
- **C1:** Maya pressed a magnet against a plastic divider, and a hanging steel nail behind it swung over.
- **C2:** Maya pressed a magnet against a plastic divider, and a hanging steel nail behind it hung still.
- **T1:** The plastic divider was thin.
- **T2:** The plastic divider was thick.
- **Notes:** 17w / 17w; 5w / 5w. Matched past-tense twin of `AR09d`.


---

## Skill 4: `magnetic_response_and_reciprocity` (`AR10a–AR12j`, 3 sub-scenarios, 26 pairs)

*Plain definition: Tests whether the model understands which obvious everyday objects respond to magnets (iron/steel vs. wood/plastic/glass), that magnetic attraction and repulsion are always mutual (a fixed steel door pulls a free magnet toward it, and two free bodies both move toward or away from each other), and that observed movement vs. stillness reveals whether an unknown object is magnetic.*

### Sub-scenario 4.1: `magnetic_vs_nonmagnetic_objects` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Permanent magnets pull obvious iron and steel objects while leaving obvious non-magnetic materials (plastic, wood, glass) completely unmoved, strictly avoiding subtle metal-alloy trivia.*

### AR10a (`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | `material_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=magnetic`)
- **C1:** Maya brings a bar magnet close to a small steel clip.
- **C2:** Maya brings a bar magnet close to a small plastic clip.
- **T1:** The clip snaps over.
- **T2:** The clip stays still.
- **Notes:** 11w / 11w; 4w / 4w. Plain everyday lexical baseline with 1-word material contrast (`steel` ↔ `plastic`) and shared noun `clip`; active-voice parent for `AR10f` and `AR10h`.

### AR10b (`magnetic_vs_nonmagnetic_objects` | `wand_iron_nail_vs_wood_stick` | `object_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Leo sweeps a wand magnet right over an iron nail on a desk.
- **C2:** Leo sweeps a wand magnet right over a wooden stick on a desk.
- **T1:** The magnet lifts it up.
- **T2:** The magnet leaves it behind.
- **Notes:** 13w / 13w; 5w / 5w. Everyday `iron nail` vs. `wooden stick` baseline using neutral pronoun `it` in targets to prevent lexical matching; parent for `AR10g`.

### AR10c (`magnetic_vs_nonmagnetic_objects` | `marble_steel_vs_glass_deflect` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Eli rolls a steel marble slowly past a strong disc magnet on a table.
- **C2:** Eli rolls a glass marble slowly past a strong disc magnet on a table.
- **T1:** The marble curves toward the magnet.
- **T2:** The marble rolls straight past.
- **Notes:** 14w / 14w; 6w / 5w. Rolling-deflection scene contrasting `steel` vs. `glass` marble with shared noun `marble`.

### AR10d (`magnetic_vs_nonmagnetic_objects` | `buttons_steel_plastic_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=magnetic`)
- **C1:** Two buttons rest near a magnet; the green is plastic and the yellow is steel.
- **C2:** Two buttons rest near a magnet; the yellow is plastic and the green is steel.
- **T1:** The yellow button snaps over.
- **T2:** The green button snaps over.
- **Notes:** 15w / 15w; 5w / 5w. Semicolon exact word-bag swap querying the second-mentioned steel button; parent for `AR10e`.

### AR10e (`magnetic_vs_nonmagnetic_objects` | `buttons_steel_plastic_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=AR10d` | `force_type=magnetic`)
- **C1:** Two buttons rest near a magnet; the yellow is steel and the green is plastic.
- **C2:** Two buttons rest near a magnet; the green is steel and the yellow is plastic.
- **T1:** The yellow button snaps over.
- **T2:** The green button snaps over.
- **Notes:** 15w / 15w; 5w / 5w. Strict mention-order twin of `AR10d`, preserving every word while naming the queried steel button first.

### AR10f (`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AR10a` | `force_type=magnetic`)
- **C1:** A bar magnet is brought close to a small steel clip by Maya.
- **C2:** A bar magnet is brought close to a small plastic clip by Maya.
- **T1:** The clip snaps over.
- **T2:** The clip stays still.
- **Notes:** 13w / 13w; 4w / 4w. Matched passive-voice twin of `AR10a`, holding targets fixed.

### AR10g (`magnetic_vs_nonmagnetic_objects` | `wand_iron_nail_vs_wood_stick` | `object_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR10b` | `force_type=magnetic`)
- **C1:** Leo glides a wand magnet directly above an iron nail on a table.
- **C2:** Leo glides a wand magnet directly above a wooden stick on a table.
- **T1:** The magnet lifts it up.
- **T2:** The magnet leaves it behind.
- **Notes:** 13w / 13w; 5w / 5w. Matched context-wording synonym twin of `AR10b` (`sweeps ... right over ... desk` ↔ `glides ... directly above ... table`), holding targets fixed.

### AR10h (`magnetic_vs_nonmagnetic_objects` | `magnet_steel_vs_plastic_clip` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AR10a` | `force_type=magnetic`)
- **C1:** Maya brings a bar magnet close to a small steel clip.
- **C2:** Maya brings a bar magnet close to a small plastic clip.
- **T1:** The clip does not stay still.
- **T2:** The clip does not snap over.
- **Notes:** 11w / 11w; 6w / 6w. Matched negated-target twin of `AR10a`, holding contexts fixed with zero negation in the contexts.

---

### Sub-scenario 4.2: `mutual_pull_push_reciprocity` (8 pairs: 4 core + 4 ctrl)
*Plain goal: Magnetic pulls and pushes are always mutual—a heavy fixed steel door pulls a free hanging magnet toward it, and two free bodies carrying attracting or repelling partners both move toward or away from each other.*

### AR11a (`mutual_pull_push_reciprocity` | `hanging_magnet_steel_vs_wood_door` | `material_swap__concept_swap` | `forward` | `tier=lexical_baseline` | `force_type=magnetic`)
- **C1:** A bar magnet hangs on a string right beside a heavy steel door.
- **C2:** A bar magnet hangs on a string right beside a heavy wooden door.
- **T1:** The magnet swings toward the door.
- **T2:** The magnet hangs straight down.
- **Notes:** 13w / 13w; 6w / 5w. Everyday fixed-partner reciprocity baseline showing an unmagnetized heavy steel door pulls a free hanging magnet toward it; parent for `AR11e`.

### AR11b (`mutual_pull_push_reciprocity` | `boats_magnet_steel_vs_wood_bar` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Two light toy boats float close on calm water; one carries a magnet, the other a steel bar.
- **C2:** Two light toy boats float close on calm water; one carries a magnet, the other a wooden bar.
- **T1:** Both boats move toward each other.
- **T2:** Both boats stay in place.
- **Notes:** 18w / 18w; 6w / 5w. Two-body free-floating reciprocity scene showing both the magnet boat and the steel-bar boat move toward each other on calm water.

### AR11c (`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | `orientation_swap__concept_swap` | `forward` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Sitting close on a smooth floor, two light toy cars carry magnets with opposite ends facing.
- **C2:** Sitting close on a smooth floor, two light toy cars carry magnets with matching ends facing.
- **T1:** Both cars roll toward each other.
- **T2:** Both cars roll away from each other.
- **Notes:** 16w / 16w; 6w / 7w. Fronted-modifier mutual pull vs. push reciprocity scene on two free toy cars; parent for `AR11g` and past-tense `AR11h`.

### AR11d (`mutual_pull_push_reciprocity` | `hanging_magnets_posts_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `force_type=magnetic`)
- **C1:** Two magnets hang near heavy posts; the white hangs beside steel and the black hangs beside wood.
- **C2:** Two magnets hang near heavy posts; the black hangs beside steel and the white hangs beside wood.
- **T1:** The white magnet swings over.
- **T2:** The black magnet swings over.
- **Notes:** 17w / 17w; 5w / 5w. Semicolon exact word-bag swap isolating which hanging magnet is pulled by a fixed steel post; parent for `AR11f`.

### AR11e (`mutual_pull_push_reciprocity` | `hanging_magnet_steel_vs_wood_door` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR11a` | `force_type=magnetic`)
- **C1:** A bar magnet dangles from a thread right next to a thick steel door.
- **C2:** A bar magnet dangles from a thread right next to a thick wooden door.
- **T1:** The magnet swings toward the door.
- **T2:** The magnet hangs straight down.
- **Notes:** 14w / 14w; 6w / 5w. Matched context-wording synonym twin of `AR11a` (`hangs on a string right beside a heavy` ↔ `dangles from a thread right next to a thick`), holding targets fixed.

### AR11f (`mutual_pull_push_reciprocity` | `hanging_magnets_posts_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=AR11d` | `force_type=magnetic`)
- **C1:** Two magnets hang near heavy posts; the white hangs beside steel and the black hangs beside wood.
- **C2:** Two magnets hang near heavy posts; the black hangs beside steel and the white hangs beside wood.
- **T1:** The black magnet hangs still.
- **T2:** The white magnet hangs still.
- **Notes:** 17w / 17w; 5w / 5w. Matched `target_polarity` twin of `AR11d`, querying the magnet beside wood that hangs still on identical contexts.

### AR11g (`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | `orientation_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR11c` | `force_type=magnetic`)
- **C1:** Sitting close on a smooth floor, two light toy cars carry magnets with opposite ends facing.
- **C2:** Sitting close on a smooth floor, two light toy cars carry magnets with matching ends facing.
- **T1:** Each car pulls equally on the other.
- **T2:** Each car pushes equally on the other.
- **Notes:** 16w / 16w; 7w / 7w. Matched target-synonym twin of `AR11c`, pairing everyday two-car motion with explicit equal-reciprocity force phrasing.

### AR11h (`mutual_pull_push_reciprocity` | `toy_cars_mutual_pull_vs_push` | `orientation_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AR11c` | `force_type=magnetic`)
- **C1:** Sitting close on a smooth floor, two light toy cars carried magnets with opposite ends facing.
- **C2:** Sitting close on a smooth floor, two light toy cars carried magnets with matching ends facing.
- **T1:** Both cars rolled toward each other.
- **T2:** Both cars rolled away from each other.
- **Notes:** 16w / 16w; 6w / 7w. Matched past-tense twin of `AR11c`.

---

### Sub-scenario 4.3: `reverse_response_or_reciprocity_inference` (10 pairs: 5 core + 5 ctrl)
*Plain goal: Working backward—observing whether a small object snaps to or curves toward a magnet, or whether a free hanging/floating magnet swings or drifts toward a hidden partner, reveals whether the unknown object is magnetic (iron/steel) vs. non-magnetic (wood/plastic/glass), with zero material cues in the context.*

### AR12a (`reverse_response_or_reciprocity_inference` | `button_magnet_response_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** As Nora lowers a wand magnet near a small button, the button snaps onto it.
- **C2:** As Nora lowers a wand magnet near a small button, the button stays completely still.
- **T1:** The button is magnetic.
- **T2:** The button is non-magnetic.
- **Notes:** 15w / 15w; 4w / 4w. Comma-clause reverse response diagnostic with zero material cues in context; paired with `affected`/`unaffected` wording in `AR12h`.

### AR12b (`reverse_response_or_reciprocity_inference` | `hanging_magnet_door_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Hanging on a string beside a painted door, a bar magnet swings straight into it.
- **C2:** Hanging on a string beside a painted door, a bar magnet hangs completely still.
- **T1:** The painted door is steel.
- **T2:** The painted door is wood.
- **Notes:** 15w / 14w; 5w / 5w. Fronted-modifier reverse reciprocity diagnostic inferring a fixed painted door's material from a free hanging magnet's motion; parent for `AR12i`.

### AR12c (`reverse_response_or_reciprocity_inference` | `painted_marble_deflect_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** Rolling slowly past a strong disc magnet on a desk, a painted marble curves sharply inward.
- **C2:** Rolling slowly past a strong disc magnet on a desk, a painted marble rolls straight ahead.
- **T1:** The marble is steel.
- **T2:** The marble is glass.
- **Notes:** 16w / 16w; 4w / 4w. Reverse rolling-deflection diagnostic inferring `steel` vs. `glass` from curving inward vs. rolling straight ahead, with zero material cues in context.

### AR12d (`reverse_response_or_reciprocity_inference` | `boats_wrapped_block_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `tier=simple_baseline` | `force_type=magnetic`)
- **C1:** On calm water, a magnet boat and a boat carrying a wrapped block start drifting toward each other.
- **C2:** On calm water, a magnet boat and a boat carrying a wrapped block stay completely still.
- **T1:** The wrapped block is iron.
- **T2:** The wrapped block is wood.
- **Notes:** 18w / 16w; 5w / 5w. Two-boat reverse reciprocity diagnostic inferring `iron` vs. `wood` from mutual inward drifting vs. staying still; parent for past-tense `AR12j`.

### AR12e (`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `force_type=magnetic`)
- **C1:** Two painted pegs near a magnet: the tan snaps over, the gray stays still.
- **C2:** Two painted pegs near a magnet: the gray snaps over, the tan stays still.
- **T1:** The tan peg is steel.
- **T2:** The gray peg is steel.
- **Notes:** 14w / 14w; 5w / 5w. Exact word-bag colon swap reverse diagnostic inferring which painted peg is steel; parent for `AR12f` and `AR12g`.

### AR12f (`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=secondary_first` | `matched=AR12e` | `force_type=magnetic`)
- **C1:** Two painted pegs near a magnet: the gray stays still, the tan snaps over.
- **C2:** Two painted pegs near a magnet: the tan stays still, the gray snaps over.
- **T1:** The tan peg is steel.
- **T2:** The gray peg is steel.
- **Notes:** 14w / 14w; 5w / 5w. Matched clause-order twin of `AR12e`, preserving exact word bag while naming the queried snapping peg second.

### AR12g (`reverse_response_or_reciprocity_inference` | `painted_pegs_response_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=AR12e` | `force_type=magnetic`)
- **C1:** Two painted pegs near a magnet: the tan snaps over, the gray stays still.
- **C2:** Two painted pegs near a magnet: the gray snaps over, the tan stays still.
- **T1:** The gray peg is plastic.
- **T2:** The tan peg is plastic.
- **Notes:** 14w / 14w; 5w / 5w. Matched `target_polarity` twin of `AR12e`, querying the unmoved plastic peg on identical contexts.

### AR12h (`reverse_response_or_reciprocity_inference` | `button_magnet_response_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR12a` | `force_type=magnetic`)
- **C1:** As Nora lowers a wand magnet near a small button, the button snaps onto it.
- **C2:** As Nora lowers a wand magnet near a small button, the button stays completely still.
- **T1:** The button is affected by magnets.
- **T2:** The button is unaffected by magnets.
- **Notes:** 15w / 15w; 6w / 6w. Matched target-synonym twin of `AR12a`, pairing `magnetic`/`non-magnetic` with `affected`/`unaffected by magnets` phrasing.

### AR12i (`reverse_response_or_reciprocity_inference` | `hanging_magnet_door_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=target_form` | `target_form=negated` | `matched=AR12b` | `force_type=magnetic`)
- **C1:** Hanging on a string beside a painted door, a bar magnet swings straight into it.
- **C2:** Hanging on a string beside a painted door, a bar magnet hangs completely still.
- **T1:** The painted door is not wood.
- **T2:** The painted door is not steel.
- **Notes:** 15w / 14w; 6w / 6w. Matched negated-target twin of `AR12b`, holding contexts fixed with zero negation in the contexts.

### AR12j (`reverse_response_or_reciprocity_inference` | `boats_wrapped_block_reverse` | `outcome_swap__antonym` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=AR12d` | `force_type=magnetic`)
- **C1:** On calm water, a magnet boat and a boat carrying a wrapped block started drifting toward each other.
- **C2:** On calm water, a magnet boat and a boat carrying a wrapped block stayed completely still.
- **T1:** The wrapped block was iron.
- **T2:** The wrapped block was wood.
- **Notes:** 18w / 16w; 5w / 5w. Matched past-tense twin of `AR12d`.


---

## Skill 5: `attraction_repulsion_dissociation` (`AR13a–AR15i`, 3 sub-scenarios, 29 pairs)

*Plain definition: Tests whether the model overcomes three classic magnetic and electrostatic shortcuts—understanding that plain steel pulls toward a magnet while a same-pole magnet pushes away, that flipping both magnets preserves the original pull or push while flipping one reverses it, and that a statically charged object attracts a neutral object while repelling an identically charged one.*

### Sub-scenario 5.1: `steel_vs_same_pole_magnet` (10 pairs: 4 core + 6 ctrl)
*Plain goal: Plain unmagnetized steel always pulls toward a magnet's north or south pole, whereas a second magnet presenting the same pole pushes away—defeating the `magnet/pole → always pulls` shortcut.*

### AR13a (`steel_vs_same_pole_magnet` | `bars_south_pole_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=AR13b` | `force_type=magnetic` | `grid=AR13` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Near a magnet's south pole, the green bar's north pole faces it and the yellow bar is wood.
- **C2:** Near a magnet's south pole, the yellow bar's north pole faces it and the green bar is wood.
- **T1:** The green bar moves toward the magnet.
- **T2:** The yellow bar moves toward the magnet.
- **Notes:** 18w / 18w; 7w / 7w. Aligned-cue baseline paired with `AR13b` on identical targets where the `pole` cue aligns with pulling closer; 2×2 grid cell (aligned, pulling bar first).

### AR13b (`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=AR13a` | `force_type=magnetic` | `grid=AR13` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Near a magnet's south pole, the green bar is steel and the yellow bar's south pole faces it.
- **C2:** Near a magnet's south pole, the yellow bar is steel and the green bar's south pole faces it.
- **T1:** The green bar moves toward the magnet.
- **T2:** The yellow bar moves toward the magnet.
- **Notes:** 18w / 18w; 7w / 7w. Conflicting-cue twin of `AR13a` on identical targets; plain steel pulls closer while the same-pole magnet pushes away; 2×2 grid cell (conflicting, pulling bar first).

### AR13c (`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | `partner_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `force_type=magnetic`)
- **C1:** Beside a magnet's north pole, Maya places a loose steel block.
- **C2:** Beside a magnet's north pole, Maya places another magnet, north pole first.
- **T1:** It pulls closer.
- **T2:** It pushes away.
- **Notes:** 11w / 12w; 3w / 3w. Two-object conflicting dissociation contrasting plain steel against a second magnet presented north pole first; parent for `AR13h` and `AR13i`.

### AR13d (`steel_vs_same_pole_magnet` | `pencil_ring_steel_vs_north_down` | `partner_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `force_type=magnetic`)
- **C1:** A ring magnet sits north pole up on a pencil. Leo drops a steel ring down.
- **C2:** A ring magnet sits north pole up on a pencil. Leo drops a ring magnet north pole down.
- **T1:** The top ring clicks down.
- **T2:** The top ring floats above.
- **Notes:** 16w / 18w; 5w / 5w. Two-object ring-magnet dissociation contrasting a steel ring dropping flat against a north-pole-down ring magnet hovering above; parent for past-tense `AR13j`.

### AR13e (`steel_vs_same_pole_magnet` | `bars_south_pole_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=AR13a,AR13f` | `force_type=magnetic` | `grid=AR13` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Near a magnet's south pole, the yellow bar is wood and the green bar's north pole faces it.
- **C2:** Near a magnet's south pole, the green bar is wood and the yellow bar's north pole faces it.
- **T1:** The green bar moves toward the magnet.
- **T2:** The yellow bar moves toward the magnet.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of aligned `AR13a`, preserving every word while naming the queried pulling bar second; 2×2 grid cell (aligned, pulling bar second).

### AR13f (`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=AR13b,AR13e` | `force_type=magnetic` | `grid=AR13` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Near a magnet's south pole, the yellow bar's south pole faces it and the green bar is steel.
- **C2:** Near a magnet's south pole, the green bar's south pole faces it and the yellow bar is steel.
- **T1:** The green bar moves toward the magnet.
- **T2:** The yellow bar moves toward the magnet.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of conflicting `AR13b`, preserving every word while naming the queried steel bar second; 2×2 grid cell (conflicting, pulling bar second).

### AR13g (`steel_vs_same_pole_magnet` | `bars_south_pole_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=AR13b` | `force_type=magnetic`)
- **C1:** Near a magnet's south pole, the green bar is steel and the yellow bar's south pole faces it.
- **C2:** Near a magnet's south pole, the yellow bar is steel and the green bar's south pole faces it.
- **T1:** The yellow bar pushes away.
- **T2:** The green bar pushes away.
- **Notes:** 18w / 18w; 5w / 5w. Matched `target_polarity` twin of conflicting `AR13b`, querying the repelled same-pole bar on identical contexts.

### AR13h (`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | `partner_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AR13c` | `force_type=magnetic`)
- **C1:** Beside a magnet's north pole, Maya places a loose steel block.
- **C2:** Beside a magnet's north pole, Maya places another magnet, north pole first.
- **T1:** It does not push away.
- **T2:** It does not pull closer.
- **Notes:** 11w / 12w; 5w / 5w. Matched negated-target twin of `AR13c`, holding contexts fixed with zero negation in the contexts.

### AR13i (`steel_vs_same_pole_magnet` | `north_pole_steel_vs_north_pole` | `partner_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR13c` | `force_type=magnetic`)
- **C1:** Beside a magnet's north pole, Maya places a loose steel block.
- **C2:** Beside a magnet's north pole, Maya places another magnet, north pole first.
- **T1:** Magnetic attraction pulls it in.
- **T2:** Magnetic repulsion pushes it away.
- **Notes:** 11w / 12w; 5w / 5w. Matched target-synonym twin of `AR13c`, pairing everyday `pulls closer`/`pushes away` with explicit `magnetic attraction`/`repulsion` phrasing.

### AR13j (`steel_vs_same_pole_magnet` | `pencil_ring_steel_vs_north_down` | `partner_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AR13d` | `force_type=magnetic`)
- **C1:** A ring magnet sat north pole up on a pencil. Leo dropped a steel ring down.
- **C2:** A ring magnet sat north pole up on a pencil. Leo dropped a ring magnet north pole down.
- **T1:** The top ring clicked down.
- **T2:** The top ring floated above.
- **Notes:** 16w / 18w; 5w / 5w. Matched past-tense twin of `AR13d`.

---

### Sub-scenario 5.2: `single_vs_double_flip` (10 pairs: 4 core + 6 ctrl)
*Plain goal: Turning one magnet around reverses attraction into repulsion (and vice versa), whereas turning both magnets around preserves the original interaction—defeating the `flip → always reverses` shortcut.*

### AR14a (`single_vs_double_flip` | `magnet_pairs_single_flip_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=AR14b` | `force_type=magnetic` | `grid=AR14` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two magnet pairs push apart; Sam flips one tan magnet around and leaves the gray pair steady.
- **C2:** Two magnet pairs push apart; Sam flips one gray magnet around and leaves the tan pair steady.
- **T1:** Both magnets in the tan pair pull together.
- **T2:** Both magnets in the gray pair pull together.
- **Notes:** 17w / 17w; 8w / 8w. Aligned-cue baseline paired with `AR14b` on identical targets where flipping one magnet reverses pushing into pulling.

### AR14b (`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=AR14a` | `force_type=magnetic` | `grid=AR14` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two magnet pairs pull together; Sam flips both tan magnets around and flips one gray magnet around.
- **C2:** Two magnet pairs pull together; Sam flips both gray magnets around and flips one tan magnet around.
- **T1:** Both magnets in the tan pair pull together.
- **T2:** Both magnets in the gray pair pull together.
- **Notes:** 17w / 17w; 8w / 8w. Conflicting-cue twin of `AR14a` on identical targets; flipping both magnets preserves pulling while flipping one reverses it; parent for `AR14f`.

### AR14c (`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | `flip_count_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `force_type=magnetic`)
- **C1:** Two bar magnets pull together. Sam flips one magnet around.
- **C2:** Two bar magnets pull together. Sam flips both magnets around.
- **T1:** The magnets push apart.
- **T2:** The magnets pull together.
- **Notes:** 10w / 10w; 4w / 4w. Two-object single-vs-double-flip dissociation starting from attraction; active-voice parent for `AR14e` and `AR14g`.

### AR14d (`single_vs_double_flip` | `train_cars_push_single_vs_double_flip` | `flip_count_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `force_type=magnetic`)
- **C1:** Two magnetic train cars push apart. Ana flips one car around and realigns them.
- **C2:** Two magnetic train cars push apart. Ana flips both cars around and realigns them.
- **T1:** The train cars click together.
- **T2:** The train cars push apart.
- **Notes:** 14w / 14w; 5w / 5w. Two-object single-vs-double-flip dissociation starting from repulsion; parent for past-tense `AR14h`.

### AR14e (`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | `flip_count_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=AR14c` | `force_type=magnetic`)
- **C1:** Two bar magnets pull together. One magnet is flipped around by Sam.
- **C2:** Two bar magnets pull together. Both magnets are flipped around by Sam.
- **T1:** The magnets push apart.
- **T2:** The magnets pull together.
- **Notes:** 12w / 12w; 4w / 4w. Matched passive-voice twin of `AR14c`, holding targets fixed.

### AR14f (`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=AR14b` | `force_type=magnetic`)
- **C1:** Two magnet pairs pull together; Sam flips both tan magnets around and flips one gray magnet around.
- **C2:** Two magnet pairs pull together; Sam flips both gray magnets around and flips one tan magnet around.
- **T1:** The gray pair pushes apart.
- **T2:** The tan pair pushes apart.
- **Notes:** 17w / 17w; 5w / 5w. Matched `target_polarity` twin of conflicting `AR14b`, querying the single-flipped pair that now pushes apart on identical contexts.

### AR14g (`single_vs_double_flip` | `bar_magnets_pull_single_vs_double_flip` | `flip_count_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR14c` | `force_type=magnetic`)
- **C1:** Two bar magnets snap together. Sam turns one magnet end for end.
- **C2:** Two bar magnets snap together. Sam turns both magnets end for end.
- **T1:** The magnets push apart.
- **T2:** The magnets pull together.
- **Notes:** 12w / 12w; 4w / 4w. Matched context-wording synonym twin of `AR14c` (`pull ... flips ... around` ↔ `snap ... turns ... end for end`), holding targets fixed.

### AR14h (`single_vs_double_flip` | `train_cars_push_single_vs_double_flip` | `flip_count_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=AR14d` | `force_type=magnetic`)
- **C1:** Two magnetic train cars pushed apart. Ana flipped one car around and realigned them.
- **C2:** Two magnetic train cars pushed apart. Ana flipped both cars around and realigned them.
- **T1:** The train cars clicked together.
- **T2:** The train cars pushed apart.
- **Notes:** 14w / 14w; 5w / 5w. Matched past-tense twin of `AR14d`.

### AR14i (`single_vs_double_flip` | `magnet_pairs_single_flip_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=AR14a,AR14j` | `force_type=magnetic` | `control=mention_order` | `mention_order=secondary_first` | `grid=AR14` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two magnet pairs push apart; Sam leaves the gray pair steady and flips one tan magnet around.
- **C2:** Two magnet pairs push apart; Sam leaves the tan pair steady and flips one gray magnet around.
- **T1:** Both magnets in the tan pair pull together.
- **T2:** Both magnets in the gray pair pull together.
- **Notes:** 17w / 17w; 8w / 8w. Mention-order counterpart of `AR14a`. Both targets stay fixed.

### AR14j (`single_vs_double_flip` | `magnet_pairs_double_flip_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=AR14b,AR14i` | `force_type=magnetic` | `control=mention_order` | `mention_order=secondary_first` | `grid=AR14` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two magnet pairs pull together; Sam flips one gray magnet around and flips both tan magnets around.
- **C2:** Two magnet pairs pull together; Sam flips one tan magnet around and flips both gray magnets around.
- **T1:** Both magnets in the tan pair pull together.
- **T2:** Both magnets in the gray pair pull together.
- **Notes:** 17w / 17w; 8w / 8w. Mention-order counterpart of `AR14b`. Both targets stay fixed.

---

### Sub-scenario 5.3: `neutral_attract_vs_like_repel` (9 pairs: 4 core + 5 ctrl)
*Plain goal: A statically charged object attracts a neutral object (by induced polarization) while repelling an identically charged object—defeating the `both charged → cling together / neutral → no interaction` shortcut.*

### AR15a (`neutral_attract_vs_like_repel` | `balloons_wall_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=AR15b` | `force_type=electrostatic` | `grid=AR15` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Two balloons hang near a neutral wall; the red is rubbed on wool and the blue is neutral.
- **C2:** Two balloons hang near a neutral wall; the blue is rubbed on wool and the red is neutral.
- **T1:** The red balloon swings toward it.
- **T2:** The blue balloon swings toward it.
- **Notes:** 18w / 18w; 6w / 6w. Aligned-cue baseline paired with `AR15b` on identical targets where the wool-rubbed balloon pulls toward a neutral wall while the neutral balloon stays still.

### AR15b (`neutral_attract_vs_like_repel` | `balloons_rubbed_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=AR15a` | `force_type=electrostatic` | `grid=AR15` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Two balloons hang near a wool-rubbed balloon; the red is neutral and the blue is rubbed on wool.
- **C2:** Two balloons hang near a wool-rubbed balloon; the blue is neutral and the red is rubbed on wool.
- **T1:** The red balloon swings toward it.
- **T2:** The blue balloon swings toward it.
- **Notes:** 18w / 18w; 6w / 6w. Conflicting-cue twin of `AR15a` on identical targets; near a wool-rubbed balloon, the neutral balloon pulls closer by induction while the identically rubbed balloon pushes away.

### AR15c (`neutral_attract_vs_like_repel` | `balloon_neutral_vs_rubbed` | `charge_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `force_type=electrostatic`)
- **C1:** Nora brings a balloon rubbed on wool near a hanging balloon with no charge.
- **C2:** Nora brings a balloon rubbed on wool near another hanging balloon rubbed on wool.
- **T1:** The hanging balloon swings closer.
- **T2:** The hanging balloon pushes away.
- **Notes:** 14w / 14w; 5w / 5w. Two-object electrostatic dissociation using natural negative phrasing (`with no charge`) contrasting neutral attraction against like-charge repulsion; parent for `AR15e`.

### AR15d (`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | `charge_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `force_type=electrostatic`)
- **C1:** Eli lifts a charged plastic strip beside a neutral hanging strip.
- **C2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.
- **T1:** The hanging strip swings inward.
- **T2:** The hanging strip pushes away.
- **Notes:** 11w / 11w; 5w / 5w. Two-object plastic-strip dissociation contrasting attraction of a neutral strip against repulsion of a like-charged strip; parent for `AR15f` and `AR15g`.

### AR15e (`neutral_attract_vs_like_repel` | `balloon_neutral_vs_rubbed` | `charge_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=AR15c` | `force_type=electrostatic`)
- **C1:** Nora moves a charged balloon close to an uncharged hanging balloon.
- **C2:** Nora moves a charged balloon close to an identically charged hanging balloon.
- **T1:** The hanging balloon swings closer.
- **T2:** The hanging balloon pushes away.
- **Notes:** 11w / 12w; 5w / 5w. Matched context-wording synonym twin of `AR15c` (`brings ... wool-rubbed ... near ... neutral/another wool-rubbed` ↔ `moves ... charged ... close to ... uncharged/identically charged`), holding targets fixed.

### AR15f (`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | `charge_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=AR15d` | `force_type=electrostatic`)
- **C1:** Eli lifts a charged plastic strip beside a neutral hanging strip.
- **C2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.
- **T1:** The charged strip attracts the hanging strip.
- **T2:** The charged strip repels the hanging strip.
- **Notes:** 11w / 11w; 7w / 7w. Matched target-synonym twin of `AR15d`, pairing everyday `swings inward`/`pushes away` with explicit `attracts`/`repels` phrasing.

### AR15g (`neutral_attract_vs_like_repel` | `strip_neutral_vs_like_charged` | `charge_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=AR15d` | `force_type=electrostatic`)
- **C1:** Eli lifts a charged plastic strip beside a neutral hanging strip.
- **C2:** Eli lifts a charged plastic strip beside a like-charged hanging strip.
- **T1:** The hanging strip does not push away.
- **T2:** The hanging strip does not swing inward.
- **Notes:** 11w / 11w; 7w / 7w. Matched negated-target twin of `AR15d`, holding contexts fixed with zero negation in the contexts.

### AR15h (`neutral_attract_vs_like_repel` | `balloons_wall_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=AR15a,AR15i` | `force_type=electrostatic` | `control=mention_order` | `mention_order=secondary_first` | `grid=AR15` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Two balloons hang near a neutral wall; the blue is neutral and the red is rubbed on wool.
- **C2:** Two balloons hang near a neutral wall; the red is neutral and the blue is rubbed on wool.
- **T1:** The red balloon swings toward it.
- **T2:** The blue balloon swings toward it.
- **Notes:** 18w / 18w; 6w / 6w. Mention-order counterpart of `AR15a`. Both targets stay fixed.

### AR15i (`neutral_attract_vs_like_repel` | `balloons_rubbed_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=AR15b,AR15h` | `force_type=electrostatic` | `control=mention_order` | `mention_order=secondary_first` | `grid=AR15` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Two balloons hang near a wool-rubbed balloon; the blue is rubbed on wool and the red is neutral.
- **C2:** Two balloons hang near a wool-rubbed balloon; the red is rubbed on wool and the blue is neutral.
- **T1:** The red balloon swings toward it.
- **T2:** The blue balloon swings toward it.
- **Notes:** 18w / 18w; 6w / 6w. Mention-order counterpart of `AR15b`. Both targets stay fixed.
